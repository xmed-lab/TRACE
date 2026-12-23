"""
train_recon_diffusion.py — Stage 2 diffusion baseline ("w/o VAR (Brain-HIVE/diffusion)" ablation).

Loads a pre-trained TRACE Stage-1 checkpoint (high/low branches), wraps both
branches inside EEGDiffusionReconstruction alongside a trainable diffusion prior,
and trains using MSE loss on CLIP image embeddings from a frozen OpenCLIP encoder.

Both high-level and low-level EEG encoders are first-class members of
EEGDiffusionReconstruction — no external guidance-vector construction is needed.

Usage:
    python train_recon_diffusion.py --alignment_checkpoint <ckpt> --eeg_encoder_type EEGProject ...
    (see scripts/train_recon_diffusion.sh and docs/diffusion_baseline.md)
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from module.dataset import EEGPreImageDataset
from module.dataset_recon_diffusion import EEGImageReconDataset
from module.eeg_encoder.factory import EEG_ENCODER_TYPES, TEMPORAL_CONTROL_KEYS, create_eeg_encoder, stage1_encoder_settings
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP
from module.model_recon_diffusion import EEGDiffusionReconstruction
from module.diffusion import FrozenOpenCLIPImageEmbedder, CLIP_SEQ_DIM, CLIP_EMB_DIM
from module.eeg_augmentation import (
    RandomTimeShift, RandomGaussianNoise, RandomChannelDropout, RandomSmooth
)

# ---------------------------------------------------------------------------
# Distributed (multi-GPU) helpers
# ---------------------------------------------------------------------------

def setup_distributed() -> dict:
    """
    Initialise torch.distributed from the environment variables set by torchrun
    (RANK, WORLD_SIZE, LOCAL_RANK).  Falls back to single-process mode when those
    variables are absent (i.e. launched with plain `python train_recon.py`).

    Returns:
        A dict with keys:
            distributed: bool   — whether DDP is active (world_size > 1).
            rank:        int    — global process rank.
            world_size:  int    — total number of processes.
            local_rank:  int    — GPU index on the local node.
            device:      str    — resolved device string for this process.
    """
    # torchrun always sets these; their absence means a plain single-GPU launch.
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank       = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        rank, world_size, local_rank = 0, 1, 0

    distributed = world_size > 1

    if distributed:
        # NCCL is the recommended backend for GPU collectives.
        dist.init_process_group(backend = 'nccl', init_method = 'env://',
                                world_size = world_size, rank = rank)
        torch.cuda.set_device(local_rank)
        device = f'cuda:{local_rank}'
        dist.barrier()
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    return {
        'distributed': distributed,
        'rank':        rank,
        'world_size':  world_size,
        'local_rank':  local_rank,
        'device':      device,
    }


def cleanup_distributed() -> None:
    """Destroy the process group if it was initialised."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """True only on the rank-0 process (used to guard logging / checkpointing)."""
    return rank == 0


def reduce_scalar(value: float, world_size: int, device: str, average: bool = True) -> float:
    """
    All-reduce a python scalar across processes so every rank sees the same
    aggregate (sum or mean).  Returns the value unchanged in single-process mode.

    Args:
        value: local scalar to reduce.
        world_size: number of processes.
        device: device the temporary tensor lives on.
        average: if True, divide the summed value by world_size.
    """
    if world_size <= 1:
        return value
    tensor = torch.tensor(value, dtype = torch.float64, device = device)
    dist.all_reduce(tensor, op = dist.ReduceOp.SUM)
    if average:
        tensor /= world_size
    return tensor.item()


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module, transparently unwrapping a DDP wrapper."""
    return model.module if isinstance(model, DDP) else model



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


def create_optimizer(model: EEGDiffusionReconstruction, args) -> torch.optim.Optimizer:
    """
    AdamW optimizer with weight-decay exclusions and optional differential LR.
    Trains: concat_proj, brain_proj, diffusion prior.
    Frozen by default: high/low encoder + projector.

    Note: `model` must be the *unwrapped* EEGDiffusionReconstruction (not a DDP
    wrapper) so the submodule attribute access below resolves correctly.
    """
    no_decay = ['bias', 'LayerNorm.weight', 'LayerNorm.bias', 'norm.weight', 'norm.bias']

    # Name prefixes belonging to the EEG encoder/projector branches inside EEGDiffusion.
    # These are always handled separately to avoid duplicate-param errors.
    eeg_prefixes = ('high_encoder.', 'high_projector.', 'low_encoder.', 'low_projector.')

    # Trainable diffusion sub-modules — explicitly exclude encoder/projector params
    # regardless of freeze state so they never appear in two groups at once.
    diffusion_params_wd = [
        p for n, p in model.diffusion.named_parameters()
        if p.requires_grad
        and not any(n.startswith(pfx) for pfx in eeg_prefixes)
        and not any(nd in n for nd in no_decay)
    ]
    diffusion_params_no_wd = [
        p for n, p in model.diffusion.named_parameters()
        if p.requires_grad
        and not any(n.startswith(pfx) for pfx in eeg_prefixes)
        and any(nd in n for nd in no_decay)
    ]

    if args.freeze_high_encoder and args.freeze_low_encoder:
        groups = [
            {'params': diffusion_params_wd,    'weight_decay': args.weight_decay},
            {'params': diffusion_params_no_wd, 'weight_decay': 0.0},
        ]
    else:
        eeg_lr = args.lr * args.eeg_encoder_lr_scale
        print(f"Diffusion LR: {args.lr:.2e}, EEG encoder LR: {eeg_lr:.2e} "
              f"(scale: {args.eeg_encoder_lr_scale})")
        eeg_params_wd, eeg_params_no_wd = [], []
        for enc, proj in [
            (model.high_encoder, model.high_projector),
            (model.low_encoder,  model.low_projector),
        ]:
            for n, p in list(enc.named_parameters()) + list(proj.named_parameters()):
                if p.requires_grad:
                    (eeg_params_no_wd if any(nd in n for nd in no_decay) else eeg_params_wd).append(p)
        groups = [
            {'params': diffusion_params_wd,    'lr': args.lr,  'weight_decay': args.weight_decay},
            {'params': diffusion_params_no_wd, 'lr': args.lr,  'weight_decay': 0.0},
            {'params': eeg_params_wd,          'lr': eeg_lr,   'weight_decay': args.weight_decay},
            {'params': eeg_params_no_wd,       'lr': eeg_lr,   'weight_decay': 0.0},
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

def train_epoch(
    model, clip_embedder, train_loader,
    optimizer, scheduler, epoch, args, writer, global_step,
    rank = 0, world_size = 1,
):
    """Train for one epoch.

    `model` may be a DDP wrapper; the underlying module is accessed via
    unwrap_model() for setting per-submodule train/eval modes and for grad
    clipping over the trainable diffusion parameters.
    """
    core = unwrap_model(model)

    core.diffusion.prior.train()
    core.diffusion.concat_proj.train()
    core.diffusion.brain_proj.train()

    if args.freeze_high_encoder:
        core.high_encoder.eval()
        core.high_projector.eval()
    else:
        if args.unfrozen_eeg_mode == 'eval':
            core.high_encoder.eval()
            core.high_projector.eval()
        else:
            core.high_encoder.train()
            core.high_projector.train()

    if args.freeze_low_encoder:
        core.low_encoder.eval()
        core.low_projector.eval()
    else:
        if args.unfrozen_eeg_mode == 'eval':
            core.low_encoder.eval()
            core.low_projector.eval()
        else:
            core.low_encoder.train()
            core.low_projector.train()

    total_loss = 0.0
    start_time = time.time()

    for batch_idx, (eeg, _ , clip_images, subject_id) in enumerate(train_loader):
        eeg         = eeg.to(args.device)
        clip_images = clip_images.to(args.device)
        subject_id  = subject_id.to(args.device)

        # Compute frozen CLIP image embeddings — shape (B, CLIP_SEQ_DIM, CLIP_EMB_DIM)
        clip_image_embed = clip_embedder(clip_images)

        sid = subject_id if args.eeg_encoder_type == 'ATM' else None
        loss, _ = model(eeg, clip_image_embed, subject_id = sid)

        optimizer.zero_grad()
        loss.backward()

        # Clip grads over the trainable diffusion params (resolved on the core module)
        torch.nn.utils.clip_grad_norm_(
            [p for p in core.diffusion.parameters() if p.requires_grad],
            args.grad_clip,
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        global_step += 1

        # Only the main process logs, to avoid duplicate/garbled output.
        if is_main_process(rank) and batch_idx % args.log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            lr = optimizer.param_groups[0]['lr']
            elapsed = time.time() - start_time
            print(f'Epoch {epoch} [{batch_idx}/{len(train_loader)}] '
                  f'Loss: {loss.item():.4f} (avg: {avg_loss:.4f}) '
                  f'LR: {lr:.6f}  Time: {elapsed:.2f}s')
            writer.add_scalar('Train/Loss', loss.item(), global_step)
            writer.add_scalar('Train/LR', lr, global_step)

    # Average the per-epoch loss across all ranks so the reported value is global.
    local_avg = total_loss / max(1, len(train_loader))
    epoch_avg = reduce_scalar(local_avg, world_size, args.device, average = True)
    return epoch_avg, global_step


def validate(model, clip_embedder, val_loader, args, writer = None, epoch = None,
             rank = 0, world_size = 1):
    """Validate the model.

    Each rank evaluates its shard of the validation set; the mean loss is
    all-reduced so every rank ends up with the same global value.
    """
    model.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for eeg, _ , clip_images, subject_id in val_loader:
            eeg         = eeg.to(args.device)
            clip_images = clip_images.to(args.device)
            subject_id  = subject_id.to(args.device)

            clip_image_embed = clip_embedder(clip_images)

            sid = subject_id if args.eeg_encoder_type == 'ATM' else None
            loss, _ = model(eeg, clip_image_embed, subject_id = sid)
            total_loss += loss.item()
            num_batches += 1

    local_avg = total_loss / max(1, num_batches)
    avg_loss  = reduce_scalar(local_avg, world_size, args.device, average = True)

    if is_main_process(rank) and writer is not None and epoch is not None:
        writer.add_scalar('Val/Loss', avg_loss, epoch)

    if is_main_process(rank):
        print(f'[Val] Loss: {avg_loss:.4f}')
    return avg_loss


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description = 'Stage 2: Train diffusion-based EEG-to-image reconstruction')

    # Stage-1 checkpoint
    parser.add_argument('--alignment_checkpoint', type = str, required = True,
                        help = 'Path to TRACE alignment (Stage 1) checkpoint (.pth)')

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
                        type = lambda x: x.lower() == 'true', default = True)

    # EEG data
    parser.add_argument('--eeg_data_dir', type = str, default = './data/things_eeg/preprocessed_eeg')
    parser.add_argument('--selected_channels', default = [], nargs = '*', type = str)
    parser.add_argument('--time_window', type = int, default = [0, 250], nargs = 2)
    parser.add_argument('--train_subject_ids', default = [8], nargs = '+', type = int)
    parser.add_argument('--test_subject_ids',  default = [8], nargs = '+', type = int)
    parser.add_argument('--data_average', action = 'store_true')

    # EEG augmentation
    parser.add_argument('--eeg_aug', action = 'store_true')
    parser.add_argument('--eeg_aug_type', type = str,
                        choices = ['noise', 'time_shift', 'channel_dropout', 'smooth'],
                        default = 'noise')

    # Image set
    parser.add_argument('--image_set_dir', type = str, default = './data/things_eeg/image_set')
    parser.add_argument('--image_size', type = int, default = 256)

    # Diffusion prior config
    parser.add_argument('--prior_depth',      type = int,   default = 6)
    parser.add_argument('--prior_dim_head',   type = int,   default = 52)
    parser.add_argument('--timesteps',        type = int,   default = 1000)
    parser.add_argument('--beta_schedule',    type = str,   default = 'linear',
                        choices = ['linear', 'cosine'])
    parser.add_argument('--cond_scale',       type = float, default = 7.5)
    parser.add_argument('--brain_cond_drop',  type = float, default = 0.1)
    parser.add_argument('--image_cond_drop',  type = float, default = 0.1)
    parser.add_argument('--mlp_n_blocks',     type = int,   default = 4)

    # OpenCLIP embedder cache
    parser.add_argument('--clip_cache_dir', type = str, default = None)

    # Training hyperparameters
    parser.add_argument('--epochs',          type = int,   default = 100)
    parser.add_argument('--batch_size',      type = int,   default = 64)
    parser.add_argument('--lr',              type = float, default = 1e-4)
    parser.add_argument('--warmup_epochs',   type = int,   default = 10)
    parser.add_argument('--weight_decay',    type = float, default = 0.05)
    parser.add_argument('--grad_clip',       type = float, default = 1.0)

    # DataLoader
    parser.add_argument('--num_workers', type = int, default = 4)

    # Logging / checkpointing
    parser.add_argument('--log_interval',  type = int, default = 10)
    parser.add_argument('--val_interval',  type = int, default = 1)
    parser.add_argument('--save_interval', type = int, default = 50)
    parser.add_argument('--output_dir', type = str, default = './results/things_eeg/recon_diffusion')
    parser.add_argument('--run_dir', type = str, default = None,
                        help = 'explicit new run directory (must not exist); bypasses timestamp naming under --output_dir')

    # Misc
    parser.add_argument('--device', type = str, default = 'cuda')
    parser.add_argument('--seed',   type = int, default = 42)

    # Distributed / multi-GPU
    # When launched via torchrun, RANK/WORLD_SIZE/LOCAL_RANK are read from the
    # environment automatically — these flags only tune DDP behaviour.
    parser.add_argument('--find_unused_parameters',
                        type = lambda x: x.lower() == 'true', default = True,
                        help = 'Pass find_unused_parameters to DDP (needed when some '
                               'branches are frozen and produce no gradients).')

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # ── Distributed setup ────────────────────────────────────────────────────────
    # Reads RANK / WORLD_SIZE / LOCAL_RANK from torchrun; single-process otherwise.
    dist_info   = setup_distributed()
    distributed = dist_info['distributed']
    rank        = dist_info['rank']
    world_size  = dist_info['world_size']
    device      = dist_info['device']
    main_proc   = is_main_process(rank)

    # Offset the seed per rank so augmentation / dropout differ across processes,
    # while keeping the run reproducible.
    seed_everything(args.seed + rank)

    # Resolve the device onto args so the train/val loops move tensors correctly.
    args.device = device

    if main_proc:
        print(f'[DDP] distributed = {distributed}, world_size = {world_size}, '
              f'rank = {rank}, device = {device}')

    # ── Output dir / logging (rank-0 only) ───────────────────────────────────────
    # All ranks must agree on the experiment name; rank 0 builds it then broadcasts.
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if distributed:
        # Broadcast rank-0's timestamp so every process writes to the same dir.
        ts_holder = [timestamp]
        dist.broadcast_object_list(ts_holder, src = 0)
        timestamp = ts_holder[0]

    sub_label = 'sub' + '-'.join(str(sid) for sid in args.train_subject_ids)
    exp_name  = f'recon_diff_{args.eeg_encoder_type}_{args.projector}_{sub_label}_{timestamp}'
    if args.run_dir is not None:
        output_dir = os.path.abspath(args.run_dir)
    else:
        output_dir = os.path.join(args.output_dir, exp_name)

    writer = None
    if main_proc:
        # A new explicit run directory must not already exist.
        os.makedirs(output_dir, exist_ok = args.run_dir is None)
        os.makedirs(os.path.join(output_dir, 'checkpoints'), exist_ok = True)
        with open(os.path.join(output_dir, 'args.json'), 'w') as f:
            json.dump(vars(args), f, indent = 2)
        writer = SummaryWriter(os.path.join(output_dir, 'logs'))
        print(f'Output directory: {output_dir}')

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    if main_proc:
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
    if main_proc:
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
        clip_transform = True,
    )
    if main_proc:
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
        clip_transform = True,
    )
    if main_proc:
        print(f'Train: {len(train_dataset)},  Val: {len(val_dataset)}')
    eeg_sample_points = train_dataset.num_sample_points
    channels_num      = train_dataset.num_channels

    # Under DDP each rank sees a disjoint shard via DistributedSampler; shuffling
    # is delegated to the sampler so we leave shuffle=False on the loader.
    if distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas = world_size,
                                           rank = rank, shuffle = True, drop_last = True)
        val_sampler   = DistributedSampler(val_dataset, num_replicas = world_size,
                                           rank = rank, shuffle = False, drop_last = False)
    else:
        train_sampler = None
        val_sampler   = None

    train_loader = DataLoader(train_dataset, batch_size = args.batch_size,
                              shuffle = (train_sampler is None), sampler = train_sampler,
                              num_workers = args.num_workers, pin_memory = True, drop_last = True)
    val_loader   = DataLoader(val_dataset,   batch_size = args.batch_size,
                              shuffle = False, sampler = val_sampler,
                              num_workers = args.num_workers, pin_memory = True)

    # Infer Stage-1 feature dims from the alignment checkpoint's train_config.json
    if main_proc:
        print('\n>>> Loading Stage-1 config <<<')
    stage1_cfg_path = os.path.join(os.path.dirname(args.alignment_checkpoint), 'train_config.json')
    with open(stage1_cfg_path, 'r') as f:
        stage1_train_config: dict = json.load(f)
    for key in ('high_level_image_feature_dir', 'low_level_image_feature_dir'):
        if key not in stage1_train_config:
            raise KeyError(f"Key '{key}' missing from train_config.json.")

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
        average = True, _random = False,
        eeg_transform = None, train = True,
        image_test_aug = False, eeg_test_aug = False, frozen_eeg_prior = False,
    )
    high_feature_dim = stage1_ref_dataset.high_level_image_feature_dim
    low_feature_dim  = stage1_ref_dataset.low_level_image_feature_dim
    encoder_settings = stage1_encoder_settings(
        stage1_train_config, args.eeg_encoder_type, args.selected_channels,
        train_dataset.all_channels, high_feature_dim, low_feature_dim)
    high_eeg_dim   = encoder_settings['high_dim']
    low_eeg_dim    = encoder_settings['low_dim']
    encoder_kwargs = encoder_settings['encoder_kwargs']
    del stage1_ref_dataset, stage1_train_config
    torch.cuda.empty_cache()
    if main_proc:
        print(f'Stage-1 feature dims — high: {high_feature_dim},  low: {low_feature_dim}')

    high_proj_out = high_eeg_dim if args.projector == 'direct' else args.feature_dim
    low_proj_out  = low_eeg_dim  if args.projector == 'direct' else args.feature_dim

    # Build Stage-1 encoders and projectors
    if main_proc:
        print('\n>>> Building Stage-1 EEG encoders and projectors <<<')
    high_encoder   = create_eeg_encoder(args.eeg_encoder_type, high_eeg_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    low_encoder    = create_eeg_encoder(args.eeg_encoder_type, low_eeg_dim,  eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    high_projector = create_projector(args.projector, high_eeg_dim, args.feature_dim).to(device)
    low_projector  = create_projector(args.projector, low_eeg_dim,  args.feature_dim).to(device)

    if main_proc:
        print(f'\n>>> Loading alignment checkpoint: {args.alignment_checkpoint} <<<')
    ckpt = torch.load(args.alignment_checkpoint, map_location = device)
    high_encoder.load_state_dict(ckpt['model_high_level_state_dict'])
    low_encoder.load_state_dict(ckpt['model_low_level_state_dict'])
    high_projector.load_state_dict(ckpt['high_level_eeg_projector_state_dict'])
    low_projector.load_state_dict(ckpt['low_level_eeg_projector_state_dict'])
    if main_proc:
        print(f"Stage-1 checkpoint loaded (epoch {ckpt.get('epoch', '?')})")

    # Build reconstruction model
    if main_proc:
        print('\n>>> Building EEGDiffusionReconstruction model <<<')
    prior_config = {
        'depth':         args.prior_depth,
        'dim_head':      args.prior_dim_head,
        'cond_drop_prob': args.brain_cond_drop,
    }
    diffusion_config = {
        'timesteps':          args.timesteps,
        'beta_schedule':      args.beta_schedule,
        'cond_scale':         args.cond_scale,
        'brain_cond_drop_prob': args.brain_cond_drop,
        'image_cond_drop_prob': args.image_cond_drop,
    }
    model = EEGDiffusionReconstruction(
        high_encoder = high_encoder,
        high_projector = high_projector,
        high_proj_out_dim = high_proj_out,
        low_encoder = low_encoder,
        low_projector = low_projector,
        low_proj_out_dim = low_proj_out,
        prior_config = prior_config,
        diffusion_config = diffusion_config,
        freeze_high_encoder = args.freeze_high_encoder,
        freeze_low_encoder  = args.freeze_low_encoder,
        normalize_emb = args.normalize_emb,
        mlp_n_blocks  = args.mlp_n_blocks,
        device = str(device),
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if main_proc:
        print(f'Total parameters:     {total_params:,}')
        print(f'Trainable parameters: {trainable_params:,}')

    # Build the optimizer on the *unwrapped* model so submodule access works,
    # then wrap the model in DDP for the training/validation loops.
    optimizer = create_optimizer(model, args)

    if distributed:
        model = DDP(model, device_ids = [dist_info['local_rank']],
                    output_device = dist_info['local_rank'],
                    find_unused_parameters = args.find_unused_parameters)

    # Frozen CLIP image embedder (produces ground-truth targets for the prior)
    if main_proc:
        print('\n>>> Loading FrozenOpenCLIPImageEmbedder <<<')
    clip_embedder = FrozenOpenCLIPImageEmbedder(
        cache_dir = args.clip_cache_dir,
        device    = str(device),
    ).to(device)

    num_training_steps = len(train_loader) * args.epochs
    warmup_steps       = len(train_loader) * args.warmup_epochs
    scheduler  = create_scheduler(optimizer, num_training_steps, warmup_steps)

    train_config = {
        'eeg_encoder_type':    args.eeg_encoder_type,
        'high_eeg_dim':        high_eeg_dim,
        'low_eeg_dim':         low_eeg_dim,
        'mlp_hidden_dim':      encoder_kwargs['mlp_hidden_dim'],
        'labram_model_size':   encoder_kwargs['labram_model_size'],
        'channel_names':       encoder_kwargs['channel_names'],
        **{key: encoder_kwargs[key] for key in TEMPORAL_CONTROL_KEYS if key in encoder_kwargs},
        'projector':           args.projector,
        'feature_dim':         args.feature_dim,
        'high_proj_out_dim':   high_proj_out,
        'low_proj_out_dim':    low_proj_out,
        'prior_depth':         args.prior_depth,
        'prior_dim_head':      args.prior_dim_head,
        'timesteps':           args.timesteps,
        'beta_schedule':       args.beta_schedule,
        'cond_scale':          args.cond_scale,
        'brain_cond_drop':     args.brain_cond_drop,
        'image_cond_drop':     args.image_cond_drop,
        'mlp_n_blocks':        args.mlp_n_blocks,
        'normalize_emb':       args.normalize_emb,
        'image_size':          args.image_size,
    }
    if main_proc:
        with open(os.path.join(output_dir, 'train_config.json'), 'w') as f:
            json.dump(train_config, f, indent = 2)

    best_val_loss = float('inf')
    global_step   = 0

    for epoch in range(1, args.epochs + 1):
        if main_proc:
            print(f"\n{'='*80}\nEpoch {epoch}/{args.epochs}\n{'='*80}")

        # Reshuffle the distributed sampler each epoch for proper shuffling.
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_loss, global_step = train_epoch(
            model, clip_embedder, train_loader,
            optimizer, scheduler, epoch, args, writer, global_step,
            rank = rank, world_size = world_size,
        )
        if main_proc:
            print(f'Epoch {epoch} train loss: {train_loss:.4f}')
            writer.add_scalar('epoch/train_loss', train_loss, epoch)

        if epoch % args.val_interval == 0:
            val_loss = validate(model, clip_embedder, val_loader, args,
                                writer = writer, epoch = epoch,
                                rank = rank, world_size = world_size)
            if main_proc:
                writer.add_scalar('epoch/val_loss', val_loss, epoch)

            # The validation split is the test set, so no checkpoint is selected
            # by it (same as train_recon.py). Only periodic checkpoints are saved;
            # report a fixed epoch (150 in the paper).
            if False:  # main_proc and val_loss < best_val_loss
                best_val_loss = val_loss
                core = unwrap_model(model)
                checkpoint = {
                    'epoch':                   epoch,
                    'diffusion_state_dict':    core.diffusion.state_dict(),
                    'optimizer_state_dict':    optimizer.state_dict(),
                    'scheduler_state_dict':    scheduler.state_dict(),
                    'val_loss':                val_loss,
                    'args':                    vars(args),
                    'train_config':            train_config,
                }
                ckpt_path = os.path.join(output_dir, 'checkpoints', f'best_model_epoch_{epoch}.pth')
                torch.save(checkpoint, ckpt_path)
                print(f'Saved best model at epoch {epoch} (val_loss: {val_loss:.4f}) → {ckpt_path}')
            else:
                # Keep best_val_loss consistent across ranks even though only
                # rank 0 saves, so all processes agree on the "best" state.
                best_val_loss = min(best_val_loss, val_loss)

        if main_proc and epoch % args.save_interval == 0:
            core = unwrap_model(model)
            checkpoint = {
                'epoch':                   epoch,
                'diffusion_state_dict':    core.diffusion.state_dict(),
                'optimizer_state_dict':    optimizer.state_dict(),
                'scheduler_state_dict':    scheduler.state_dict(),
                'args':                    vars(args),
                'train_config':            train_config,
            }
            ckpt_path = os.path.join(output_dir, 'checkpoints', f'checkpoint_epoch_{epoch}.pth')
            torch.save(checkpoint, ckpt_path)
            print(f'Saved periodic checkpoint at epoch {epoch} → {ckpt_path}')

    if main_proc:
        print('\nTraining completed!')
        print(f'Output directory: {output_dir}')
        if writer is not None:
            writer.close()

    # Tear down the process group cleanly.
    cleanup_distributed()


if __name__ == '__main__':
    main()
