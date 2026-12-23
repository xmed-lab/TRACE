"""
Trains full TRACE networks
(requires a pre-trained stage 1 alignment checkpoint)

Usage:
    (refer to scripts/train_recon.sh)
"""

import os
import argparse
import json
import time
import random
from datetime import datetime
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from module.dataset import EEGPreImageDataset
from module.dataset_recon import EEGImageReconDataset, collate_recon_batch
from module.eeg_encoder.factory import EEG_ENCODER_TYPES, create_eeg_encoder, stage1_encoder_settings
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP
from module.model_recon import EEGVARReconstruction
from module.eeg_augmentation import (
    RandomTimeShift, RandomGaussianNoise, RandomChannelDropout, RandomSmooth
)

# Import available experiment modes
from module.var.var_eeg import VALID_VAR_EEG_EXPERIMENT_MODES

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int = None) -> int:
    if seed is None:
        seed = int(time.time()) % (2 ** 32 - 1)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[seed_everything] All seeds set to: {seed}")
    return seed


def get_var_config(depth: int) -> dict:
    """Return VAR configuration dict for the given transformer depth."""
    drop_path_rate = 0.1 * depth / 24  # depth-adaptive stochastic depth
    return {
        'depth': depth,
        'embed_dim': 1024,
        'num_heads': 16,
        'mlp_ratio': 4.0,
        'drop_rate': 0.0,
        'attn_drop_rate': 0.0,
        'drop_path_rate': drop_path_rate,
        'norm_eps': 1e-6,
        'shared_aln': False,
        'cond_drop_rate': 0.1,
        'attn_l2_norm': False,
        'patch_nums': (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        'flash_if_available': True,
        'fused_if_available': True,
        'vocab_size': 4096,
        'z_channels': 32,
        'ch': 160,
    }


def create_projector(projector_type: str, encoder_dim: int, output_dim: int) -> nn.Module:
    """Instantiate the projector matching train.py."""
    if projector_type == 'direct':
        return ProjectorDirect()
    elif projector_type == 'linear':
        return ProjectorLinear(encoder_dim, output_dim)
    elif projector_type == 'mlp':
        return ProjectorMLP(encoder_dim, output_dim)
    else:
        raise ValueError(f'Unknown projector type: {projector_type}')


def create_optimizer(model: EEGVARReconstruction, args) -> torch.optim.Optimizer:
    """
    AdamW optimizer with weight-decay exclusions and optional differential LR.
    """
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias', 'norm.weight', 'norm.bias']

    var_params_wd = [p for n, p in model.var.named_parameters() if not any(nd in n for nd in no_decay)]
    var_params_no_wd = [p for n, p in model.var.named_parameters() if any(nd in n for nd in no_decay)]
    high_proj_params = list(model.high_to_var_proj.parameters())
    low_proj_params = list(model.low_to_var_proj.parameters())

    if args.freeze_high_encoder and args.freeze_low_encoder:
        groups = [
            {'params': var_params_wd,    'weight_decay': args.weight_decay},
            {'params': var_params_no_wd, 'weight_decay': 0.0},
            {'params': high_proj_params, 'weight_decay': args.weight_decay},
            {'params': low_proj_params,  'weight_decay': args.weight_decay},
        ]
    else:
        # Optimize both VAR and EEG encoder/projector with differential LR
        eeg_lr = args.lr * args.eeg_encoder_lr_scale
        print(f"VAR LR: {args.lr:.2e}, EEG encoder LR: {eeg_lr:.2e} "
              f"(scale: {args.eeg_encoder_lr_scale})")
        eeg_params_wd, eeg_params_no_wd = [], []
        for enc, proj in [(model.high_encoder, model.high_projector), (model.low_encoder, model.low_projector)]:
            for n, p in list(enc.named_parameters()) + list(proj.named_parameters()):
                (eeg_params_no_wd if any(nd in n for nd in no_decay) else eeg_params_wd).append(p)
        groups = [
            {'params': var_params_wd,    'lr': args.lr,    'weight_decay': args.weight_decay},
            {'params': var_params_no_wd, 'lr': args.lr,    'weight_decay': 0.0},
            {'params': high_proj_params, 'lr': args.lr,    'weight_decay': args.weight_decay},
            {'params': low_proj_params,  'lr': args.lr,    'weight_decay': args.weight_decay},
            {'params': eeg_params_wd,    'lr': eeg_lr,     'weight_decay': args.weight_decay},
            {'params': eeg_params_no_wd, 'lr': eeg_lr,     'weight_decay': 0.0},
        ]

    return torch.optim.AdamW(groups, lr = args.lr, betas = (0.9, 0.95))


def create_scheduler(optimizer, num_training_steps: int, warmup_steps: int):
    """Cosine LR scheduler with linear warmup."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
        return float(max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _parse_json_array(arg_value: Optional[str], arg_name: str) -> Optional[list[Any]]:
    if arg_value is None:
        return None
    try:
        parsed = json.loads(arg_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f'{arg_name} must be a valid JSON array.') from exc
    if not isinstance(parsed, list):
        raise ValueError(f'{arg_name} must be a JSON array.')
    return parsed




# ---------------------------------------------------------------------------
# Training & Validation
# ---------------------------------------------------------------------------

def train_epoch(model, train_loader, optimizer, scheduler, epoch, args, writer, global_step):
    """Train for one epoch."""
    model.var.train()
    model.vae.eval()   # VQVAE always frozen

    if args.freeze_high_encoder:
        model.high_encoder.eval()
        model.high_projector.eval()
    else:
        if args.unfrozen_eeg_mode == 'eval':
            model.high_encoder.eval()
            model.high_projector.eval()
        else:
            model.high_encoder.train()
            model.high_projector.train()

    if args.freeze_low_encoder:
        model.low_encoder.eval()
        model.low_projector.eval()
    else:
        if args.unfrozen_eeg_mode == 'eval':
            model.low_encoder.eval()
            model.low_projector.eval()
        else:
            model.low_encoder.train()
            model.low_projector.train()

    total_loss = 0.0
    start_time = time.time()

    # `identity` is the per-sample trial-identity tuple list (subject_id,
    # object_index, image_index, repetition_index, split) gathered by
    # collate_recon_batch
    for batch_idx, (eeg, images, subject_id, identity) in enumerate(train_loader):
        eeg = eeg.to(args.device)
        images = images.to(args.device)
        subject_id = subject_id.to(args.device)

        # subject_id forwarded only for ATM encoder; model.forward handles the branching
        sid = subject_id if args.eeg_encoder_type == 'ATM' else None
        logits_BLV, gt_idx_Bl = model(eeg, images, subject_id = sid, identity = identity)
        loss = model.compute_loss(logits_BLV, gt_idx_Bl,
                                  label_smoothing = args.label_smoothing)

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (only clip VAR parameters)
        torch.nn.utils.clip_grad_norm_(model.var.parameters(), args.grad_clip)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        global_step += 1

        if batch_idx % args.log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.time() - start_time

            per_scale_losses, per_scale_accs = model.compute_per_scale_metrics(
                logits_BLV, gt_idx_Bl, label_smoothing = args.label_smoothing)
            top5_acc = model.compute_topk_accuracy(logits_BLV, gt_idx_Bl, k = 5)
            # Global token accuracy
            gt_BL = torch.cat(gt_idx_Bl, dim = 1)
            pred_BL = torch.argmax(logits_BLV, dim = -1)
            pred_BL_tokens = pred_BL[:, -gt_BL.shape[1]:]
            global_acc = (pred_BL_tokens == gt_BL).float().mean().item()

            scale_mean_acc = sum(per_scale_accs) / len(per_scale_accs)

            print(f'Epoch {epoch} [{batch_idx}/{len(train_loader)}] '
                  f'Loss: {loss.item():.4f} (avg: {avg_loss:.4f}) '
                  f'Acc: {global_acc:.3f} '
                  f'LR: {lr:.6f} '
                  f'Time: {elapsed:.2f}s')

            writer.add_scalar('Train/Loss_Total', loss.item(), global_step)
            writer.add_scalar('Train/LR', lr, global_step)
            writer.add_scalar('Train/Accuracy_Global_Token', global_acc, global_step)
            writer.add_scalar('Train/Accuracy_Scale_Mean', scale_mean_acc, global_step)
            writer.add_scalar('Train/Accuracy_Top5', top5_acc, global_step)

            patch_nums = model.var.patch_nums
            for scale_idx, (pn, sl, sa) in enumerate(
                    zip(patch_nums, per_scale_losses, per_scale_accs)):
                writer.add_scalar(f'Train/Loss_Scale{scale_idx}_{pn}x{pn}', sl, global_step)
                writer.add_scalar(f'Train/Acc_Scale{scale_idx}_{pn}x{pn}', sa, global_step)

    avg_loss = total_loss / len(train_loader)
    return avg_loss, global_step


def validate(model, val_loader, args, writer = None, epoch = None):
    """Validate the model."""
    model.eval()
    model.var.eval()
    model.vae.eval()
    model.high_encoder.eval()
    model.high_projector.eval()
    model.low_encoder.eval()
    model.low_projector.eval()

    patch_nums = model.var.patch_nums
    num_scales = len(patch_nums)
    total_loss = 0.0
    acc_scale_losses = [0.0] * num_scales
    acc_scale_accs   = [0.0] * num_scales
    total_correct = 0
    total_tokens = 0
    total_top5 = 0.0
    total_perplexity = 0.0
    num_batches = 0

    with torch.no_grad():
        for eeg, images, subject_id, identity in val_loader:
            eeg = eeg.to(args.device)
            images = images.to(args.device)
            subject_id = subject_id.to(args.device)

            sid = subject_id if args.eeg_encoder_type == 'ATM' else None
            logits_BLV, gt_idx_Bl = model(eeg, images, subject_id = sid, identity = identity)
            loss = model.compute_loss(logits_BLV, gt_idx_Bl, label_smoothing = 0.0)
            total_loss += loss.item()

            per_scale_losses, per_scale_accs = model.compute_per_scale_metrics(logits_BLV, gt_idx_Bl)
            for i in range(num_scales):
                acc_scale_losses[i] += per_scale_losses[i]
                acc_scale_accs[i]   += per_scale_accs[i]

            gt_BL = torch.cat(gt_idx_Bl, dim = 1)
            pred_BL = torch.argmax(logits_BLV, dim = -1)
            pred_BL_tokens = pred_BL[:, -gt_BL.shape[1]:]
            total_correct += (pred_BL_tokens == gt_BL).sum().item()
            total_tokens  += gt_BL.shape[0] * gt_BL.shape[1]

            total_top5    += model.compute_topk_accuracy(logits_BLV, gt_idx_Bl, k = 5)
            total_perplexity += model.compute_perplexity(logits_BLV, gt_idx_Bl)
            num_batches += 1

    avg_loss = total_loss / num_batches
    avg_scale_losses = [sl / num_batches for sl in acc_scale_losses]
    avg_scale_accs   = [sa / num_batches for sa in acc_scale_accs]
    global_token_acc = total_correct / total_tokens
    scale_mean_acc   = sum(avg_scale_accs) / len(avg_scale_accs)
    avg_top5         = total_top5 / num_batches
    avg_perplexity   = total_perplexity / num_batches

    if writer is not None and epoch is not None:
        writer.add_scalar('Val/Loss_Total', avg_loss, epoch)
        writer.add_scalar('Val/Accuracy_Global_Token', global_token_acc, epoch)
        writer.add_scalar('Val/Accuracy_Scale_Mean', scale_mean_acc, epoch)
        writer.add_scalar('Val/Accuracy_Top5', avg_top5, epoch)
        writer.add_scalar('Val/Perplexity', avg_perplexity, epoch)

        for scale_idx, (pn, sl, sa) in enumerate(
                zip(patch_nums, avg_scale_losses, avg_scale_accs)):
            writer.add_scalar(f'Val/Loss_Scale{scale_idx}_{pn}x{pn}', sl, epoch)
            writer.add_scalar(f'Val/Acc_Scale{scale_idx}_{pn}x{pn}', sa, epoch)

    print(f'[Val] Loss: {avg_loss:.4f}  Global Acc: {global_token_acc:.4f}  '
          f'Scale-Mean Acc: {scale_mean_acc:.4f}  Top5: {avg_top5:.4f}  '
          f'Perplexity: {avg_perplexity:.2f}')

    return avg_loss, global_token_acc


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description = 'Stage 2: Train VAR-based EEG-to-image reconstruction')

    # Stage-1 checkpoint
    parser.add_argument('--alignment_checkpoint', type = str, required = True,
                        help = 'Path to alignment (Stage 1) checkpoint (.pth)')

    # EEG encoder / projector config (must match alignment checkpoint)
    parser.add_argument('--eeg_encoder_type', type = str,
                        choices = EEG_ENCODER_TYPES,
                        default = 'EEGProject')
    parser.add_argument('--projector', type = str,
                        choices = ['direct', 'linear', 'mlp'], default = 'linear')
    parser.add_argument('--feature_dim', type = int, default = 512,
                        help = 'Projector output dim in Stage 1 (must match checkpoint)')

    # Freeze / fine-tune EEG encoders
    parser.add_argument('--freeze_high_encoder',
                        type = lambda x: x.lower() == 'true', default = True)
    parser.add_argument('--freeze_low_encoder',
                        type = lambda x: x.lower() == 'true', default = True)
    parser.add_argument('--eeg_encoder_lr_scale', type = float, default = 0.1)
    parser.add_argument('--unfrozen_eeg_mode', type = str, default = 'eval',
                        choices = ['eval', 'train'])

    # Normalisation
    parser.add_argument('--normalize_emb',
                        type = lambda x: x.lower() == 'true', default = True,
                        help = 'L2-normalise both high_emb and low_emb after the to_var_proj steps (default: True)')

    # EEG data
    parser.add_argument('--eeg_data_dir', type = str, default = './data/things_eeg/preprocessed_eeg')
    parser.add_argument('--selected_channels', default = [], nargs = '*', type = str)
    parser.add_argument('--time_window', type = int, default = [0, 250], nargs = 2)
    parser.add_argument('--train_subject_ids', default = [8], nargs = '+', type = int)
    parser.add_argument('--test_subject_ids', default = [8], nargs = '+', type = int)
    parser.add_argument('--data_average', action = 'store_true')

    # EEG augmentation
    parser.add_argument('--eeg_aug', action = 'store_true')
    parser.add_argument('--eeg_aug_type', type = str,
                        choices = ['noise', 'time_shift', 'channel_dropout', 'smooth'], default = 'noise')

    # Image set
    parser.add_argument('--image_set_dir', type = str, required = True)
    parser.add_argument('--image_size', type = int, default = 256)

    # Pretrained weights
    parser.add_argument('--vae_ckpt', type = str, default = './data/pretrain_weights/vae_ch160v4096z32.pth')
    parser.add_argument('--var_ckpt', type = str, default = None)
    parser.add_argument('--var_depth', type = int, default = 16)

    # Experiment / cross-attn config
    parser.add_argument('--experiment_mode', type = str,
                        default = VALID_VAR_EEG_EXPERIMENT_MODES[0])
    parser.add_argument('--cross_attn_num_heads', type = int, default = 4)
    parser.add_argument('--low_dropout', type = float, default = 0.0)
    parser.add_argument('--high_dropout', type = float, default = 0.0)
    parser.add_argument('--cross_attn_drop', type = float, default = 0.0)
    parser.add_argument('--use_cross_guidance_per_scale', type = str, default = None,
                        help = 'Optional JSON boolean array, one entry per VAR scale')

    # Training hyperparameters
    parser.add_argument('--epochs', type = int, default = 100)
    parser.add_argument('--batch_size', type = int, default = 64)
    parser.add_argument('--lr', type = float, default = 2e-4)
    parser.add_argument('--warmup_epochs', type = int, default = 10)
    parser.add_argument('--weight_decay', type = float, default = 0.05)
    parser.add_argument('--label_smoothing', type = float, default = 0.1)
    parser.add_argument('--grad_clip', type = float, default = 1.0)

    # DataLoader
    parser.add_argument('--num_workers', type = int, default = 4)

    # Logging / checkpointing
    parser.add_argument('--log_interval', type = int, default = 10)
    parser.add_argument('--val_interval', type = int, default = 1)
    parser.add_argument('--save_interval', type = int, default = 50)
    parser.add_argument('--output_dir', type = str, default = './results/things_eeg/recon')
    parser.add_argument('--run_dir', type = str, default = None,
                        help = 'explicit new run directory (must not exist); bypasses timestamp naming under --output_dir')

    # Misc
    parser.add_argument('--device', type = str, default = 'cuda')
    parser.add_argument('--seed', type = int, default = 42)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    seed_everything(args.seed)

    # Default VAR checkpoint path
    if args.var_ckpt is None:
        args.var_ckpt = f'./data/pretrain_weights/var_d{args.var_depth}.pth'

    # Create output directory
    if args.run_dir is not None:
        output_dir = os.path.abspath(args.run_dir)
        # Never reuse or overwrite another run.
        os.makedirs(output_dir, exist_ok = False)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        sub_label = 'sub' + '-'.join(str(sid) for sid in args.train_subject_ids)
        exp_name = f'recon_{args.eeg_encoder_type}_{args.projector}_{sub_label}_d{args.var_depth}_{timestamp}'
        output_dir = os.path.join(args.output_dir, exp_name)
        os.makedirs(output_dir, exist_ok = True)
    os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok = True)

    # Save args
    with open(os.path.join(output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent = 2)

    writer = SummaryWriter(os.path.join(output_dir, 'logs'))
    print(f'Output directory: {output_dir}')

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # EEG augmentation
    if args.eeg_aug:
        aug_map = {
            'noise':           RandomGaussianNoise(std = 0.001),
            'time_shift':      RandomTimeShift(max_shift = 5),
            'channel_dropout': RandomChannelDropout(drop_prob = 0.1),
            'smooth':          RandomSmooth(kernel_size = 5, smooth_prob = 0.3),
        }
        eeg_transform = aug_map[args.eeg_aug_type]
    else:
        eeg_transform = None

    # Datasets
    print('\n>>> Loading Train Data <<<')
    train_dataset = EEGImageReconDataset(
        subject_ids = args.train_subject_ids,
        eeg_data_dir = args.eeg_data_dir,
        selected_channels = args.selected_channels,
        time_window = args.time_window,
        image_set_dir = args.image_set_dir,
        average = args.data_average,
        train = True,
        eeg_transform = eeg_transform,
        image_size = args.image_size,
    )

    print('\n>>> Loading Val Data <<<')
    val_dataset = EEGImageReconDataset(
        subject_ids = args.test_subject_ids,
        eeg_data_dir = args.eeg_data_dir,
        selected_channels = args.selected_channels,
        time_window = args.time_window,
        image_set_dir = args.image_set_dir,
        average = True,
        train = False,
        eeg_transform = None,
        image_size = args.image_size,
    )
    print(f'Train: {len(train_dataset)},  Val: {len(val_dataset)}')
    eeg_sample_points = train_dataset.num_sample_points
    channels_num = train_dataset.num_channels
    print(f'EEG channels: {channels_num},  sample points: {eeg_sample_points}')

    train_loader = DataLoader(train_dataset, batch_size = args.batch_size, shuffle = True,
                              num_workers = args.num_workers, pin_memory = True, drop_last = True,
                              collate_fn = collate_recon_batch)
    val_loader   = DataLoader(val_dataset,   batch_size = args.batch_size, shuffle = False,
                              num_workers = args.num_workers, pin_memory = True,
                              collate_fn = collate_recon_batch)

    # Infer Stage-1 feature dims from alignment checkpoint's attached train_config.json
    print('\n>>> Loading Stage-1 config <<<')
    stage1_cfg_path = os.path.join(os.path.dirname(args.alignment_checkpoint), 'train_config.json')
    # Get the train_config.json for necessary arguments
    with open(stage1_cfg_path, 'r') as f:
        stage1_train_config: dict = json.load(f)
    # check keys and prompt if missing
    required_keys = ['high_level_image_feature_dir', 'low_level_image_feature_dir']
    for key in required_keys:
        if key not in stage1_train_config:
            raise KeyError(f"Key '{key}' missing from train_config.json. Please use the latest stage-1 training code.")
    del required_keys
    # create this dummy dataset for dimension inference
    stage1_ref_dataset = EEGPreImageDataset(
        subject_ids = args.train_subject_ids,
        eeg_data_dir = args.eeg_data_dir,
        selected_channels = args.selected_channels,
        time_window = args.time_window,
        high_level_image_feature_dir = stage1_train_config['high_level_image_feature_dir'],
        low_level_image_feature_dir  = stage1_train_config['low_level_image_feature_dir'],
        text_feature_dir = None,
        image_aug = False,
        high_level_aug_image_feature_dirs = [],
        low_level_aug_image_feature_dirs  = [],
        average = True,
        _random = False,
        eeg_transform = None,
        train = True,
        image_test_aug = False,
        eeg_test_aug = False,
        frozen_eeg_prior = False,
    )
    high_feature_dim = stage1_ref_dataset.high_level_image_feature_dim
    low_feature_dim  = stage1_ref_dataset.low_level_image_feature_dim
    encoder_settings = stage1_encoder_settings(
        stage1_train_config, args.eeg_encoder_type, args.selected_channels,
        train_dataset.all_channels, high_feature_dim, low_feature_dim)
    # EEG encoder output widths (equal to the image feature dims unless Stage 1 overrode them)
    high_eeg_dim = encoder_settings['high_dim']
    low_eeg_dim  = encoder_settings['low_dim']
    encoder_kwargs = encoder_settings['encoder_kwargs']
    del stage1_ref_dataset, stage1_train_config
    torch.cuda.empty_cache()
    print(f'Stage-1 feature dims — high: {high_feature_dim},  low: {low_feature_dim}')
    print(f'Stage-1 EEG encoder widths — high: {high_eeg_dim},  low: {low_eeg_dim}')

    # Projector output dim
    if args.projector == 'direct':
        high_proj_out = high_eeg_dim
        low_proj_out  = low_eeg_dim
    else:
        high_proj_out = args.feature_dim
        low_proj_out  = args.feature_dim

    # Build Stage-1 encoders and projectors
    print('\n>>> Building Stage-1 EEG encoders and projectors <<<')
    high_encoder = create_eeg_encoder(args.eeg_encoder_type, high_eeg_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    low_encoder  = create_eeg_encoder(args.eeg_encoder_type, low_eeg_dim,  eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    high_projector = create_projector(args.projector, high_eeg_dim, args.feature_dim).to(device)
    low_projector  = create_projector(args.projector, low_eeg_dim,  args.feature_dim).to(device)

    # Load Stage-1 checkpoint
    print(f'\n>>> Loading alignment checkpoint: {args.alignment_checkpoint} <<<')
    ckpt = torch.load(args.alignment_checkpoint, map_location = device)
    high_encoder.load_state_dict(ckpt['model_high_level_state_dict'])
    low_encoder.load_state_dict(ckpt['model_low_level_state_dict'])
    high_projector.load_state_dict(ckpt['high_level_eeg_projector_state_dict'])
    low_projector.load_state_dict(ckpt['low_level_eeg_projector_state_dict'])
    print(f"Stage-1 checkpoint loaded (epoch {ckpt.get('epoch', '?')})")

    # Parse optional per-scale cross-guidance flag
    use_cross_guidance_per_scale = _parse_json_array(args.use_cross_guidance_per_scale, '--use_cross_guidance_per_scale')
    if use_cross_guidance_per_scale is not None:
        use_cross_guidance_per_scale = [bool(v) for v in use_cross_guidance_per_scale]

    # VAR config (experiment-mode params passed separately to model constructor)
    var_config = get_var_config(args.var_depth)

    # Build reconstruction model (both EEG branches live inside the model now)
    print('\n>>> Building EEGVARReconstruction model <<<')
    model = EEGVARReconstruction(
        high_encoder = high_encoder,
        high_projector = high_projector,
        high_proj_out_dim = high_proj_out,
        low_encoder = low_encoder,
        low_projector = low_projector,
        low_proj_out_dim = low_proj_out,
        vae_ckpt_path = args.vae_ckpt,
        var_ckpt_path = args.var_ckpt,
        var_config = var_config,
        experiment_mode = args.experiment_mode,
        cross_attn_num_heads = args.cross_attn_num_heads,
        low_dropout = args.low_dropout,
        high_dropout = args.high_dropout,
        cross_attn_drop = args.cross_attn_drop,
        use_cross_guidance_per_scale = use_cross_guidance_per_scale,
        freeze_high_encoder = args.freeze_high_encoder,
        freeze_low_encoder = args.freeze_low_encoder,
        normalize_emb = args.normalize_emb,
        device = str(device),
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters:     {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')

    # Optimizer & Scheduler
    optimizer = create_optimizer(model, args)
    num_training_steps = len(train_loader) * args.epochs
    warmup_steps       = len(train_loader) * args.warmup_epochs
    scheduler = create_scheduler(optimizer, num_training_steps, warmup_steps)

    # Save training config for inference reproducibility
    train_config = {
        'eeg_encoder_type':     args.eeg_encoder_type,
        'high_eeg_dim':         high_eeg_dim,
        'low_eeg_dim':          low_eeg_dim,
        'mlp_hidden_dim':       encoder_kwargs['mlp_hidden_dim'],
        'labram_model_size':    encoder_kwargs['labram_model_size'],
        'projector':            args.projector,
        'feature_dim':          args.feature_dim,
        'high_proj_out_dim':    high_proj_out,
        'low_proj_out_dim':     low_proj_out,
        'var_depth':            args.var_depth,
        'experiment_mode':      args.experiment_mode,
        'cross_attn_num_heads': args.cross_attn_num_heads,
        'low_dropout':          args.low_dropout,
        'high_dropout':         args.high_dropout,
        'cross_attn_drop':      args.cross_attn_drop,
        'use_cross_guidance_per_scale': use_cross_guidance_per_scale,
        'normalize_emb':        args.normalize_emb,
        'image_size':           args.image_size,
    }
    with open(os.path.join(output_dir, 'train_config.json'), 'w') as f:
        json.dump(train_config, f, indent = 2)

    # Training loop
    best_val_loss = float('inf')
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*80}")
        
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler, epoch, args,
            writer, global_step
        )
        print(f'Epoch {epoch} train loss: {train_loss:.4f}')
        writer.add_scalar('epoch/train_loss', train_loss, epoch)

        if epoch % args.val_interval == 0:
            val_loss, val_acc = validate(model, val_loader, args, writer = writer, epoch = epoch)
            writer.add_scalar('epoch/val_loss', val_loss, epoch)

            # This LOSS-SAVE is determined useless,
            # we manually turned it off.
            if False: # if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = {
                    'epoch':                  epoch,
                    'var_state_dict':         model.var.state_dict(),
                    'high_to_var_proj_state_dict': model.high_to_var_proj.state_dict(),
                    'low_to_var_proj_state_dict':  model.low_to_var_proj.state_dict(),
                    'optimizer_state_dict':   optimizer.state_dict(),
                    'scheduler_state_dict':   scheduler.state_dict(),
                    'val_loss':               val_loss,
                    'args':                   vars(args),
                    'train_config':           train_config,
                }
                if not args.freeze_high_encoder:
                    checkpoint['high_encoder_state_dict']    = model.high_encoder.state_dict()
                    checkpoint['high_projector_state_dict']  = model.high_projector.state_dict()
                if not args.freeze_low_encoder:
                    checkpoint['low_encoder_state_dict']     = model.low_encoder.state_dict()
                    checkpoint['low_projector_state_dict']   = model.low_projector.state_dict()

                ckpt_path = os.path.join(output_dir, 'checkpoints', f'best_model_epoch_{epoch}.pth')
                torch.save(checkpoint, ckpt_path)
                print(f'Saved best model at epoch {epoch} (val_loss: {val_loss:.4f}) → {ckpt_path}')

        if epoch % args.save_interval == 0:
            checkpoint = {
                'epoch':                  epoch,
                'var_state_dict':         model.var.state_dict(),
                'high_to_var_proj_state_dict': model.high_to_var_proj.state_dict(),
                'low_to_var_proj_state_dict':  model.low_to_var_proj.state_dict(),
                'optimizer_state_dict':   optimizer.state_dict(),
                'scheduler_state_dict':   scheduler.state_dict(),
                'args':                   vars(args),
                'train_config':           train_config,
            }
            if not args.freeze_high_encoder:
                checkpoint['high_encoder_state_dict']   = model.high_encoder.state_dict()
                checkpoint['high_projector_state_dict'] = model.high_projector.state_dict()
            if not args.freeze_low_encoder:
                checkpoint['low_encoder_state_dict']    = model.low_encoder.state_dict()
                checkpoint['low_projector_state_dict']  = model.low_projector.state_dict()
            ckpt_path = os.path.join(output_dir, 'checkpoints', f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, ckpt_path)
            print(f'Saved periodic checkpoint at epoch {epoch} → {ckpt_path}')

    # best_val_loss update is commented
    # print(f'\nTraining completed!  Best val loss: {best_val_loss:.4f}')
    print('\nTraining completed!')

    print(f'Output directory: {output_dir}')
    writer.close()


if __name__ == '__main__':
    main()
