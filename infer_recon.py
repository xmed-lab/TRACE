"""
Performs inference on full TRACE network

Usage:
    (refer to scripts/infer_recon.sh)
"""

import os
import argparse
import json
import random
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from module.dataset import EEGPreImageDataset
from module.dataset_recon import EEGImageReconDataset, collate_recon_batch
from module.eeg_encoder.factory import EEG_ENCODER_TYPES, create_eeg_encoder, stage1_encoder_settings
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP
from module.model_recon import EEGVARReconstruction

# Import available experiment modes
from module.var.var_eeg import VALID_VAR_EEG_EXPERIMENT_MODES

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_var_config(depth: int) -> dict:
    """Return VAR configuration dict (same defaults as train_recon.py)."""
    return {
        'depth': depth,
        'embed_dim': 1024,
        'num_heads': 16,
        'mlp_ratio': 4.0,
        'drop_rate': 0.0,
        'attn_drop_rate': 0.0,
        'drop_path_rate': 0.0,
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


def create_projector(projector_type: str, encoder_dim: int, output_dim: int):
    if projector_type == 'direct':
        return ProjectorDirect()
    elif projector_type == 'linear':
        return ProjectorLinear(encoder_dim, output_dim)
    elif projector_type == 'mlp':
        return ProjectorMLP(encoder_dim, output_dim)
    else:
        raise ValueError(f'Unknown projector type: {projector_type}')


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


def save_image_tensor(tensor: torch.Tensor, path: str) -> None:
    """Save a (3, H, W) float tensor in [0, 1] as PNG."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description = 'Stage 2: EEG-to-image reconstruction inference')

    # Checkpoints
    parser.add_argument('--recon_checkpoint', type = str, required = True,
                        help = 'Path to trained reconstruction model checkpoint (.pth)')
    parser.add_argument('--alignment_checkpoint', type = str, required = True,
                        help = 'Path to alignment (Stage 1) checkpoint (.pth)')

    # EEG encoder / projector (must match alignment checkpoint)
    parser.add_argument('--eeg_encoder_type', type = str,
                        choices = EEG_ENCODER_TYPES,
                        default = 'EEGProject')
    parser.add_argument('--projector', type = str,
                        choices = ['direct', 'linear', 'mlp'], default = 'linear')
    parser.add_argument('--feature_dim', type = int, default = 512)

    # Normalisation
    parser.add_argument('--normalize_emb',
                        type = lambda x: x.lower() == 'true', default = True,
                        help = 'L2-normalise both high_emb and low_emb after the to_var_proj steps (default: True)')

    # EEG data
    parser.add_argument('--eeg_data_dir', type = str, default = './data/things_eeg/preprocessed_eeg')
    parser.add_argument('--selected_channels', default = [], nargs = '*', type = str)
    parser.add_argument('--time_window', type = int, default = [0, 250], nargs = 2)
    parser.add_argument('--test_subject_ids', default = [8], nargs = '+', type = int)

    # Image set
    parser.add_argument('--image_set_dir', type = str, required = True)
    parser.add_argument('--image_size', type = int, default = 256)

    # Pretrained weights
    parser.add_argument('--vae_ckpt', type = str, default = './data/pretrain_weights/vae_ch160v4096z32.pth')
    parser.add_argument('--var_ckpt', type = str, default = None)
    parser.add_argument('--var_depth', type = int, default = 16)

    # Inference
    parser.add_argument('--batch_size', type = int, default = 16)
    parser.add_argument('--cfg_scale', type = float, default = 1.5)
    parser.add_argument('--top_k', type = int, default = 900)
    parser.add_argument('--top_p', type = float, default = 0.95)
    parser.add_argument('--seed', type = int, default = 42)
    parser.add_argument('--max_samples', type = int, default = None)

    # Experiment / cross-attn config (must match training config)
    parser.add_argument('--experiment_mode', type = str,
                        default = VALID_VAR_EEG_EXPERIMENT_MODES[0])
    parser.add_argument('--cross_attn_num_heads', type = int, default = 4)
    parser.add_argument('--use_cross_guidance_per_scale', type = str, default = None,
                        help = 'Optional JSON boolean array, one entry per VAR scale')

    # Evaluation
    parser.add_argument('--skip_eval', type = lambda x: x.lower() == 'true', default = False)

    # Output
    parser.add_argument('--output_dir', type = str, required = True)
    parser.add_argument('--num_workers', type = int, default = 4)
    parser.add_argument('--device', type = str, default = 'cuda')

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Default VAR checkpoint path
    if args.var_ckpt is None:
        args.var_ckpt = f'./data/pretrain_weights/var_d{args.var_depth}.pth'

    # Create output directories
    os.makedirs(args.output_dir, exist_ok = True)
    images_dir = os.path.join(args.output_dir, 'images')
    os.makedirs(images_dir, exist_ok = True)

    print(f"Output directory: {args.output_dir}")
    print(f"Arguments: {json.dumps(vars(args), indent = 2)}")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Build test dataset
    print('\n>>> Loading Test Data <<<')
    test_dataset = EEGImageReconDataset(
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

    # Optionally limit samples
    total_samples = len(test_dataset)
    if args.max_samples is not None:
        total_samples = min(total_samples, args.max_samples)
        print(f"Limited to {total_samples} samples")

    print(f"Test samples: {total_samples}")
    print(f"EEG channels: {test_dataset.num_channels}, "
          f"EEG sample points: {test_dataset.num_sample_points}")

    test_loader = DataLoader(
        test_dataset, batch_size = args.batch_size, shuffle = False,
        num_workers = args.num_workers, pin_memory = True,
        collate_fn = collate_recon_batch,
    )

    eeg_sample_points = test_dataset.num_sample_points
    channels_num = test_dataset.num_channels

    # Build Stage-1 branches from alignment training config.
    print('\n>>> Building Stage-1 EEG encoders and projectors <<<')
    stage1_cfg_path = os.path.join(os.path.dirname(args.alignment_checkpoint), 'train_config.json')
    with open(stage1_cfg_path, 'r') as f:
        stage1_train_config: dict = json.load(f)
    for key in ('high_level_image_feature_dir', 'low_level_image_feature_dir'):
        if key not in stage1_train_config:
            raise KeyError(f"Key '{key}' missing from train_config.json — use the latest stage-1 training code.")

    stage1_ref_dataset = EEGPreImageDataset(
        subject_ids = args.test_subject_ids,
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
        eeg_transform = None, train = False,
        image_test_aug = False, eeg_test_aug = False, frozen_eeg_prior = False,
    )
    high_feature_dim = stage1_ref_dataset.high_level_image_feature_dim
    low_feature_dim  = stage1_ref_dataset.low_level_image_feature_dim
    encoder_settings = stage1_encoder_settings(
        stage1_train_config, args.eeg_encoder_type, args.selected_channels,
        test_dataset.all_channels, high_feature_dim, low_feature_dim)
    high_eeg_dim = encoder_settings['high_dim']
    low_eeg_dim  = encoder_settings['low_dim']
    encoder_kwargs = encoder_settings['encoder_kwargs']
    del stage1_ref_dataset, stage1_train_config

    if args.projector == 'direct':
        high_proj_out = high_eeg_dim
        low_proj_out  = low_eeg_dim
    else:
        high_proj_out = args.feature_dim
        low_proj_out  = args.feature_dim

    high_encoder   = create_eeg_encoder(args.eeg_encoder_type, high_eeg_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    low_encoder    = create_eeg_encoder(args.eeg_encoder_type, low_eeg_dim,  eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    high_projector = create_projector(args.projector, high_eeg_dim, args.feature_dim).to(device)
    low_projector  = create_projector(args.projector, low_eeg_dim,  args.feature_dim).to(device)

    # Load alignment checkpoint (Stage 1)
    print(f'\n>>> Loading alignment checkpoint: {args.alignment_checkpoint} <<<')
    align_ckpt = torch.load(args.alignment_checkpoint, map_location = device)
    high_encoder.load_state_dict(align_ckpt['model_high_level_state_dict'])
    low_encoder.load_state_dict(align_ckpt['model_low_level_state_dict'])
    high_projector.load_state_dict(align_ckpt['high_level_eeg_projector_state_dict'])
    low_projector.load_state_dict(align_ckpt['low_level_eeg_projector_state_dict'])
    print(f"Alignment checkpoint loaded (epoch {align_ckpt.get('epoch', '?')})")

    # Parse optional per-scale cross-guidance flags
    use_cross_guidance_per_scale = _parse_json_array(args.use_cross_guidance_per_scale, '--use_cross_guidance_per_scale')
    if use_cross_guidance_per_scale is not None:
        use_cross_guidance_per_scale = [bool(v) for v in use_cross_guidance_per_scale]

    var_config = get_var_config(args.var_depth)

    # Build reconstruction model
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
        use_cross_guidance_per_scale = use_cross_guidance_per_scale,
        freeze_high_encoder = True,   # always frozen during inference
        freeze_low_encoder = True,
        normalize_emb = args.normalize_emb,
        device = str(device),
    ).to(device)

    # Load reconstruction checkpoint
    print(f'\n>>> Loading recon checkpoint: {args.recon_checkpoint} <<<')
    recon_ckpt = torch.load(args.recon_checkpoint, map_location = device, weights_only = False)
    # Load VAREEG and eeg-to-VAR projector weights
    incompatible = model.var.load_state_dict(recon_ckpt['var_state_dict'], strict = False)
    model.high_to_var_proj.load_state_dict(recon_ckpt['high_to_var_proj_state_dict'])
    model.low_to_var_proj.load_state_dict(recon_ckpt['low_to_var_proj_state_dict'])

    # Override with fine-tuned encoder weights if present in checkpoint
    if 'high_encoder_state_dict' in recon_ckpt:
        model.high_encoder.load_state_dict(recon_ckpt['high_encoder_state_dict'])
        model.high_projector.load_state_dict(recon_ckpt['high_projector_state_dict'])
        print('Loaded fine-tuned high-level encoder/projector from recon checkpoint.')
    if 'low_encoder_state_dict' in recon_ckpt:
        model.low_encoder.load_state_dict(recon_ckpt['low_encoder_state_dict'])
        model.low_projector.load_state_dict(recon_ckpt['low_projector_state_dict'])
        print('Loaded fine-tuned low-level encoder/projector from recon checkpoint.')

    if incompatible.unexpected_keys:
        print(f'WARNING: {len(incompatible.unexpected_keys)} unexpected VAR keys.')
    if incompatible.missing_keys:
        print(f'WARNING: {len(incompatible.missing_keys)} missing VAR keys.')
    # print summary
    print(f"Recon checkpoint loaded (epoch {recon_ckpt.get('epoch', '?')}, "
          f"val_loss: {recon_ckpt.get('val_loss', '?')})")

    model = model.to(device)
    model.eval()

    # Generate images
    print('\n>>> Generating images <<<')
    sample_idx = 0
    samples_remaining = total_samples

    with torch.no_grad():
        # `identity` is the per-sample trial-identity tuple list (subject_id,
        # object_index, image_index, repetition_index, split) from
        # collate_recon_batch
        for batch_idx, (eeg, gt_images, subject_id, identity) in enumerate(tqdm(test_loader)):
            if samples_remaining <= 0:
                break

            eeg = eeg.to(device)
            gt_images = gt_images.to(device)
            subject_id = subject_id.to(device)

            # Trim batch to remaining samples if needed.
            cur_batch_size = min(eeg.shape[0], samples_remaining)
            eeg = eeg[:cur_batch_size]
            gt_images = gt_images[:cur_batch_size]
            subject_id = subject_id[:cur_batch_size]
            identity = identity[:cur_batch_size]

            sid = subject_id if args.eeg_encoder_type == 'ATM' else None
            gen_images = model.generate(
                eeg = eeg,
                subject_id = sid,
                cfg_scale = args.cfg_scale,
                top_k = args.top_k,
                top_p = args.top_p,
                g_seed = args.seed + batch_idx,
                identity = identity,
            )   # (B, 3, H, W) in [0, 1]

            for i in range(gen_images.shape[0]):
                save_image_tensor(gen_images[i],
                                  os.path.join(images_dir, f'sample_{sample_idx:05d}_recon.png'))
                gt_img = (gt_images[i] + 1) / 2
                save_image_tensor(gt_img,
                                  os.path.join(images_dir, f'sample_{sample_idx:05d}_orig.png'))
                sample_idx += 1

            samples_remaining -= cur_batch_size

    print(f'\nGeneration completed! Generated {sample_idx} image pairs.')
    print(f'Images saved to: {images_dir}')

    # Save generation config
    gen_config = {
        'recon_checkpoint':       args.recon_checkpoint,
        'alignment_checkpoint':   args.alignment_checkpoint,
        'cfg_scale':              args.cfg_scale,
        'top_k':                  args.top_k,
        'top_p':                  args.top_p,
        'seed':                   args.seed,
        'num_samples':            sample_idx,
        'eeg_encoder_type':       args.eeg_encoder_type,
        'projector':              args.projector,
        'var_depth':              args.var_depth,
        'experiment_mode':        args.experiment_mode,
        'normalize_emb':          args.normalize_emb,
    }
    results = {'generation_config': gen_config}

    # Optionally compute evaluation metrics
    if not args.skip_eval:
        print('\n' + '=' * 60)
        print('Computing evaluation metrics...')
        print('=' * 60)
        try:
            from eval.evaluate_reconstruction import (
                compute_pixcorr, compute_ssim, compute_alexnet_metrics,
                compute_inception_metric, compute_clip_metric,
                compute_effnet_metric, compute_swav_metric,
            )

            to_tensor = transforms.Compose([
                transforms.Resize((256, 256),
                                  interpolation = transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ])
            all_orig, all_recon = [], []
            for idx in tqdm(range(sample_idx), desc = 'Loading images for evaluation'):
                all_orig.append(to_tensor(Image.open(os.path.join(images_dir, f'sample_{idx:05d}_orig.png')).convert('RGB')))
                all_recon.append(to_tensor(Image.open(os.path.join(images_dir, f'sample_{idx:05d}_recon.png')).convert('RGB')))
            all_orig  = torch.stack(all_orig,  dim = 0)
            all_recon = torch.stack(all_recon, dim = 0)

            metrics = {}
            eval_bs = 40

            print('\n--- PixCorr ---')
            metrics['PixCorr'] = compute_pixcorr(all_orig, all_recon)
            print(f"  {metrics['PixCorr']:.6f}")

            print('\n--- SSIM ---')
            metrics['SSIM'] = compute_ssim(all_orig, all_recon)
            print(f"  {metrics['SSIM']:.6f}")

            print('\n--- AlexNet(2) & AlexNet(5) ---')
            metrics['AlexNet(2)'], metrics['AlexNet(5)'] = compute_alexnet_metrics(all_orig, all_recon, device, eval_bs)
            print(f"  AlexNet(2): {metrics['AlexNet(2)']:.6f},  AlexNet(5): {metrics['AlexNet(5)']:.6f}")

            print('\n--- InceptionV3 ---')
            metrics['InceptionV3'] = compute_inception_metric(all_orig, all_recon,
                                                               device, eval_bs)
            print(f"  {metrics['InceptionV3']:.6f}")

            print('\n--- CLIP (ViT-L/14, image 2-way) ---')
            metrics['CLIP'] = compute_clip_metric(all_orig, all_recon, device, eval_bs)
            print(f"  {metrics['CLIP']:.6f}")

            print('\n--- EffNet-B ---')
            metrics['EffNet-B'] = compute_effnet_metric(all_orig, all_recon,
                                                         device, eval_bs)
            print(f"  {metrics['EffNet-B']:.6f}  (distance, lower is better)")

            print('\n--- SwAV ---')
            metrics['SwAV'] = compute_swav_metric(all_orig, all_recon, device, eval_bs)
            print(f"  {metrics['SwAV']:.6f}  (distance, lower is better)")

            results['metrics'] = {k: float(v) for k, v in metrics.items()}

            print('\n' + '=' * 60)
            directions = {
                'PixCorr': 'higher↑', 'SSIM': 'higher↑',
                'AlexNet(2)': 'higher↑', 'AlexNet(5)': 'higher↑',
                'InceptionV3': 'higher↑', 'CLIP': 'higher↑',
                'EffNet-B': 'lower↓', 'SwAV': 'lower↓',
            }
            print(f"{'Metric':<20} {'Value':>15}  {'Direction':>15}")
            print('-' * 60)
            for k, v in metrics.items():
                print(f'{k:<20} {v:>15.6f}  {directions.get(k, ""):>15}')
            print('=' * 60)

        except ImportError as e:
            print(f"WARNING: Could not import evaluation utilities ({e}). "
                  f"Skipping metrics computation.")

    # Save results JSON
    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent = 2)
    print(f"\nSaved results → {results_path}")


if __name__ == '__main__':
    main()
