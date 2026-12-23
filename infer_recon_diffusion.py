"""
infer_recon_diffusion.py — Stage 2 diffusion baseline inference ("w/o VAR (Brain-HIVE/diffusion)" ablation).

Loads a trained EEGDiffusionReconstruction model and generates images from EEG test data
via the diffusion prior → SDXL-unCLIP pipeline.

The recon checkpoint now contains the full diffusion module (EEG encoders, projectors,
and prior), so the Stage-1 alignment checkpoint is no longer required at inference.

Usage:
    python infer_recon_diffusion.py --recon_checkpoint <recon_ckpt> \\
                                    --unclip_ckpt_path <unclip_ckpt> ...
    (see scripts/infer_recon_diffusion.sh and docs/diffusion_baseline.md)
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

from module.dataset_recon_diffusion import EEGImageReconDataset
from module.eeg_encoder.factory import EEG_ENCODER_TYPES, TEMPORAL_CONTROL_KEYS, create_eeg_encoder
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP
from module.model_recon_diffusion import EEGDiffusionReconstruction

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_projector(projector_type, encoder_dim, output_dim):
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


def recover_feature_dims(diffusion_sd: dict, projector_type: str,
                         high_proj_out: int, low_proj_out: int) -> tuple:
    """
    Recover the high/low encoder feature dims (the projector *input* dims) from
    the saved diffusion state-dict.

    Since the high/low encoders + projectors are now stored inside the diffusion
    module (no separate copies in the recon checkpoint), their shapes let us
    rebuild the encoders without needing the Stage-1 alignment checkpoint.

    Args:
        diffusion_sd: state-dict saved under 'diffusion_state_dict'.
        projector_type: 'direct', 'linear', or 'mlp'.
        high_proj_out / low_proj_out: projector output dims (from train_config).

    Returns:
        (high_feature_dim, low_feature_dim)
    """
    if projector_type == 'linear':
        # ProjectorLinear: linear.weight has shape (out_dim, in_dim)
        high_dim = diffusion_sd['high_projector.linear.weight'].shape[1]
        low_dim  = diffusion_sd['low_projector.linear.weight'].shape[1]
    elif projector_type == 'mlp':
        # ProjectorMLP: mlp.0.weight is the first Linear (out_dim, in_dim)
        high_dim = diffusion_sd['high_projector.mlp.0.weight'].shape[1]
        low_dim  = diffusion_sd['low_projector.mlp.0.weight'].shape[1]
    elif projector_type == 'direct':
        # ProjectorDirect is a no-op, so the encoder feature dim equals the
        # projector output dim used when building the model.
        high_dim = high_proj_out
        low_dim  = low_proj_out
    else:
        raise ValueError(f'Unknown projector type: {projector_type}')
    return int(high_dim), int(low_dim)


def save_image_tensor(tensor: torch.Tensor, path: str) -> None:
    """Save a (3, H, W) float tensor in [0, 1] as PNG."""
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description = 'Stage 2: EEG-to-image reconstruction inference (diffusion)')

    # Checkpoints
    # The recon checkpoint now contains the full diffusion module (including the
    # high/low encoders + projectors), so the Stage-1 alignment checkpoint is no
    # longer needed at inference time.
    parser.add_argument('--recon_checkpoint', type = str, required = True)

    # unCLIP decoder (SDXL-unCLIP DiffusionEngine) used by model.generate()
    parser.add_argument('--unclip_ckpt_path', type = str, required = True,
                        help = 'Path to the MindEyeV2 unCLIP DiffusionEngine checkpoint '
                               '(e.g. unclip6_epoch0_step110000.ckpt).')
    parser.add_argument('--unclip_config_path', type = str, default = None,
                        help = 'Optional override for the unCLIP YAML config. '
                               'Defaults to configs/diffusion/unclip6.yaml.')

    # EEG encoder / projector (must match the trained recon checkpoint)
    parser.add_argument('--eeg_encoder_type', type = str,
                        choices = EEG_ENCODER_TYPES,
                        default = 'EEGProject')
    parser.add_argument('--projector', type = str,
                        choices = ['direct', 'linear', 'mlp'], default = 'linear')
    parser.add_argument('--feature_dim', type = int, default = 512)

    # Normalisation
    parser.add_argument('--normalize_emb',
                        type = lambda x: x.lower() == 'true', default = True)

    # EEG data
    parser.add_argument('--eeg_data_dir',      type = str, default = './data/things_eeg/preprocessed_eeg')
    parser.add_argument('--selected_channels', default = [], nargs = '*', type = str)
    parser.add_argument('--time_window',       type = int, default = [0, 250], nargs = 2)
    parser.add_argument('--test_subject_ids',  default = [8], nargs = '+', type = int)

    # Image set
    parser.add_argument('--image_set_dir', type = str, default = './data/things_eeg/image_set')
    parser.add_argument('--image_size',    type = int, default = 256)

    # Inference
    parser.add_argument('--batch_size',          type = int,   default = 4)
    parser.add_argument('--cfg_scale',           type = float, default = 7.5)
    # Prior reverse-chain CFG scale — distinct from the unCLIP decoder's cfg_scale.
    # MindEyeV2 runs the diffusion *prior* at scale ~1; the larger cfg_scale above
    # belongs to the SDXL-unCLIP decoder only.  Keep these decoupled.
    parser.add_argument('--prior_cond_scale',    type = float, default = 1.0)
    parser.add_argument('--num_inference_steps', type = int,   default = 50)
    parser.add_argument('--seed',                type = int,   default = 42)
    parser.add_argument('--max_samples',         type = int,   default = None)

    # Evaluation
    parser.add_argument('--skip_eval', type = lambda x: x.lower() == 'true', default = False)

    # Output
    parser.add_argument('--output_dir',   type = str, required = True)
    parser.add_argument('--num_workers',  type = int, default = 4)
    parser.add_argument('--device',       type = str, default = 'cuda')

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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

    total_samples = len(test_dataset)
    if args.max_samples is not None:
        total_samples = min(total_samples, args.max_samples)
    print(f"Test samples: {total_samples}")
    print(f"EEG channels: {test_dataset.num_channels}, "
          f"EEG sample points: {test_dataset.num_sample_points}")

    test_loader = DataLoader(
        test_dataset, batch_size = args.batch_size, shuffle = False,
        num_workers = args.num_workers, pin_memory = True,
    )
    eeg_sample_points = test_dataset.num_sample_points
    channels_num      = test_dataset.num_channels

    # Load recon checkpoint — it now holds the full diffusion module (encoders,
    # projectors, prior) so no Stage-1 alignment checkpoint is required.
    print(f'\n>>> Loading recon checkpoint: {args.recon_checkpoint} <<<')
    recon_ckpt = torch.load(args.recon_checkpoint, map_location = device, weights_only = False)
    stored_cfg    = recon_ckpt.get('train_config', {})
    diffusion_sd  = recon_ckpt['diffusion_state_dict']

    # Projector output dims come from the stored train_config; the encoder feature
    # (projector input) dims are recovered from the saved weight shapes.
    high_proj_out = stored_cfg.get('high_proj_out_dim')
    low_proj_out  = stored_cfg.get('low_proj_out_dim')

    # Fall back to feature_dim when train_config predates these keys.
    if high_proj_out is None:
        high_proj_out = args.feature_dim
    if low_proj_out is None:
        low_proj_out = args.feature_dim

    high_feature_dim, low_feature_dim = recover_feature_dims(
        diffusion_sd, args.projector, high_proj_out, low_proj_out)
    print(f'Recovered feature dims — high: {high_feature_dim}, low: {low_feature_dim}')
    print(f'Projector output dims — high: {high_proj_out}, low: {low_proj_out}')

    # Build Stage-1 EEG encoders and projectors (weights loaded via diffusion_sd below)
    print('\n>>> Building Stage-1 EEG encoders and projectors <<<')
    stored_type = stored_cfg.get('eeg_encoder_type')
    if stored_type is not None and stored_type != args.eeg_encoder_type:
        raise ValueError(f'--eeg_encoder_type {args.eeg_encoder_type} does not match the recon checkpoint ({stored_type})')
    encoder_kwargs = {
        'mlp_hidden_dim':    stored_cfg.get('mlp_hidden_dim', 1024),
        'channel_names':     stored_cfg.get('channel_names') or (args.selected_channels or test_dataset.all_channels),
        'labram_model_size': stored_cfg.get('labram_model_size', 'base'),
    }
    encoder_kwargs.update({key: stored_cfg[key] for key in TEMPORAL_CONTROL_KEYS if key in stored_cfg})
    high_encoder   = create_eeg_encoder(args.eeg_encoder_type, high_feature_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    low_encoder    = create_eeg_encoder(args.eeg_encoder_type, low_feature_dim,  eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    high_projector = create_projector(args.projector, high_feature_dim, high_proj_out).to(device)
    low_projector  = create_projector(args.projector, low_feature_dim,  low_proj_out).to(device)

    # Recover prior/diffusion config from the recon checkpoint
    prior_config = {
        'depth':          stored_cfg.get('prior_depth',    6),
        'dim_head':       stored_cfg.get('prior_dim_head', 52),
        'cond_drop_prob': stored_cfg.get('brain_cond_drop', 0.1),
    }
    diffusion_config = {
        'timesteps':            stored_cfg.get('timesteps',      1000),
        'beta_schedule':        stored_cfg.get('beta_schedule',  'linear'),
        # Prior reverse-chain CFG scale (NOT the decoder's cfg_scale). Defaults to
        # 1.0 (no prior guidance), matching MindEyeV2's diffusion prior.
        'cond_scale':           args.prior_cond_scale,
        'brain_cond_drop_prob': stored_cfg.get('brain_cond_drop', 0.1),
        'image_cond_drop_prob': stored_cfg.get('image_cond_drop', 0.1),
    }

    print('\n>>> Building EEGDiffusionReconstruction model <<<')
    # Only override unclip_config_path when explicitly provided; otherwise let the
    # model fall back to its vendored default config.
    unclip_kwargs = {}
    if args.unclip_config_path is not None:
        unclip_kwargs['unclip_config_path'] = args.unclip_config_path

    model = EEGDiffusionReconstruction(
        high_encoder = high_encoder,
        high_projector = high_projector,
        high_proj_out_dim = high_proj_out,
        low_encoder = low_encoder,
        low_projector = low_projector,
        low_proj_out_dim = low_proj_out,
        prior_config = prior_config,
        diffusion_config = diffusion_config,
        freeze_high_encoder = True,
        freeze_low_encoder  = True,
        normalize_emb = args.normalize_emb,
        mlp_n_blocks  = stored_cfg.get('mlp_n_blocks', 4),
        unclip_ckpt_path = args.unclip_ckpt_path,
        device = str(device),
        **unclip_kwargs,
    ).to(device)

    # The entire diffusion module (encoders + projectors + prior) is restored
    # from the single saved state-dict.
    model.diffusion.load_state_dict(diffusion_sd)
    print(f"Recon checkpoint loaded (epoch {recon_ckpt.get('epoch', '?')}, "
          f"val_loss: {recon_ckpt.get('val_loss', '?')})")

    model = model.to(device)
    model.eval()

    # Generate images
    print('\n>>> Generating images <<<')
    sample_idx = 0
    samples_remaining = total_samples

    with torch.no_grad():
        for batch_idx, (eeg, gt_images, subject_id) in enumerate(tqdm(test_loader)):
            if samples_remaining <= 0:
                break

            eeg        = eeg.to(device)
            gt_images  = gt_images.to(device)
            subject_id = subject_id.to(device)

            cur_batch_size = min(eeg.shape[0], samples_remaining)
            eeg        = eeg[:cur_batch_size]
            gt_images  = gt_images[:cur_batch_size]
            subject_id = subject_id[:cur_batch_size]

            sid = subject_id if args.eeg_encoder_type == 'ATM' else None
            gen_images = model.generate(
                eeg = eeg,
                subject_id = sid,
                cfg_scale = args.cfg_scale,
                num_inference_steps = args.num_inference_steps,
                image_size = args.image_size,
                g_seed = args.seed + batch_idx,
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

    gen_config = {
        'recon_checkpoint':     args.recon_checkpoint,
        'unclip_ckpt_path':     args.unclip_ckpt_path,
        'cfg_scale':            args.cfg_scale,
        'prior_cond_scale':     args.prior_cond_scale,
        'num_inference_steps':  args.num_inference_steps,
        'seed':                 args.seed,
        'num_samples':          sample_idx,
        'eeg_encoder_type':     args.eeg_encoder_type,
        'projector':            args.projector,
        'normalize_emb':        args.normalize_emb,
    }
    results = {'generation_config': gen_config}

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
                all_orig.append(to_tensor(Image.open(
                    os.path.join(images_dir, f'sample_{idx:05d}_orig.png')).convert('RGB')))
                all_recon.append(to_tensor(Image.open(
                    os.path.join(images_dir, f'sample_{idx:05d}_recon.png')).convert('RGB')))
            all_orig  = torch.stack(all_orig,  dim = 0)
            all_recon = torch.stack(all_recon, dim = 0)

            eval_bs  = 40
            metrics  = {}

            print('\n--- PixCorr ---')
            metrics['PixCorr'] = compute_pixcorr(all_orig, all_recon)
            print(f"  {metrics['PixCorr']:.6f}")

            print('\n--- SSIM ---')
            metrics['SSIM'] = compute_ssim(all_orig, all_recon)
            print(f"  {metrics['SSIM']:.6f}")

            print('\n--- AlexNet(2) & AlexNet(5) ---')
            metrics['AlexNet(2)'], metrics['AlexNet(5)'] = compute_alexnet_metrics(
                all_orig, all_recon, device, eval_bs)
            print(f"  AlexNet(2): {metrics['AlexNet(2)']:.6f},  AlexNet(5): {metrics['AlexNet(5)']:.6f}")

            print('\n--- InceptionV3 ---')
            metrics['InceptionV3'] = compute_inception_metric(all_orig, all_recon, device, eval_bs)
            print(f"  {metrics['InceptionV3']:.6f}")

            print('\n--- CLIP (ViT-L/14, image 2-way) ---')
            metrics['CLIP'] = compute_clip_metric(all_orig, all_recon, device, eval_bs)
            print(f"  {metrics['CLIP']:.6f}")

            print('\n--- EffNet-B ---')
            metrics['EffNet-B'] = compute_effnet_metric(all_orig, all_recon, device, eval_bs)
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
            print(f"WARNING: Could not import evaluation utilities ({e}). Skipping metrics.")

    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent = 2)
    print(f"\nSaved results → {results_path}")


if __name__ == '__main__':
    main()
