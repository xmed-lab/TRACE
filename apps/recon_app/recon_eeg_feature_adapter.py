"""
recon_eeg_feature_adapter.py
This file will extract the stage1 (alignment) embeddings again
(You will see how embeddings develop if you unlock encoders in recon-training).

Dict. content:
    high_level_eeg      : (N, feature_dim) float32 — high_projector(high_encoder(eeg))
    low_level_eeg       : (N, feature_dim) float32 — low_projector(low_encoder(eeg))
    high_level_img      : None              (no image projector saved in recon)
    low_level_img       : None              (no image projector saved in recon)
    high_level_img_raw  : (N, high_dim) float32 — raw high-level image features
    low_level_img_raw   : (N, low_dim)  float32 — raw low-level image features
    object_idx          : (N,) int
    image_idx           : (N,) int
Usage:
    python -m analysis.recon_app.recon_eeg_feature_adapter \
        --recon_checkpoint {recon ckpt} \
        --save_features_path {output path} \
        --split train --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from module.dataset import EEGPreImageDataset
from module.eeg_encoder.factory import create_eeg_encoder, stage1_encoder_settings
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_projector(projector_type: str, encoder_dim: int, output_dim: int):
    if projector_type == 'direct':
        return ProjectorDirect()
    elif projector_type == 'linear':
        return ProjectorLinear(encoder_dim, output_dim)
    elif projector_type == 'mlp':
        return ProjectorMLP(encoder_dim, output_dim)
    else:
        raise ValueError(f'Unknown projector type: {projector_type}')


def load_run_config(recon_checkpoint: str, cli_alignment_checkpoint: str) -> dict:
    """
    Resolve the model config from the run's args.json (written by train_recon.py),
    sitting one directory above the checkpoints/ folder — the analysis/recon_app
    convention. A CLI alignment_checkpoint overrides the one in args.json.
    """
    args_json_path = os.path.normpath(
        os.path.join(os.path.dirname(recon_checkpoint), '..', 'args.json'))
    if not os.path.exists(args_json_path):
        raise FileNotFoundError(
            f'args.json not found at expected location: {args_json_path}. '
            f'Point --recon_checkpoint at <run>/checkpoints/<ckpt>.pth.')
    with open(args_json_path, 'r') as f:
        run_cfg = json.load(f)
    print(f'Loaded run config from: {args_json_path}')

    required = [
        'eeg_encoder_type', 'projector', 'feature_dim',
        'test_subject_ids', 'eeg_data_dir', 'selected_channels', 'time_window',
    ]
    missing = [k for k in required if k not in run_cfg]
    if missing:
        raise KeyError(f'Missing required keys in args.json: {missing}')

    if cli_alignment_checkpoint:
        run_cfg['alignment_checkpoint'] = cli_alignment_checkpoint
    if not run_cfg.get('alignment_checkpoint'):
        raise ValueError('alignment_checkpoint not provided on the CLI and not present in args.json.')

    return run_cfg


# ---------------------------------------------------------------------------
# Feature collection (mirrors Stage-1 collect_embeddings; no image projector)
# ---------------------------------------------------------------------------

def collect_recon_embeddings(
    dataloader: DataLoader,
    high_encoder,
    low_encoder,
    high_projector,
    low_projector,
    eeg_encoder_type: str,
    device: torch.device,
) -> dict:
    """
    Run encoder → projector on each branch and gather the Stage-1-space EEG
    embeddings, plus the raw image features from the dataset. Matches the field
    naming of Stage-1 `collect_embeddings`; the projected image tracks are set to
    None because the recon pipeline has no image projector.
    """
    high_encoder.eval()
    low_encoder.eval()
    high_projector.eval()
    low_projector.eval()

    high_level_eeg_list = []
    low_level_eeg_list = []
    high_level_img_raw_list = []
    low_level_img_raw_list = []
    object_idx_list = []
    image_idx_list = []

    with torch.no_grad():
        # EEGPreImageDataset returns the 8-tuple
        # (eeg, high_img, text, subject_id, object_idx, image_idx, repetition_idx, low_img)
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            high_level_image_feature_batch = batch[1].to(device)
            subject_id_batch = batch[3].to(device)
            object_idx_batch = batch[4].cpu().numpy()
            image_idx_batch = batch[5].cpu().numpy()
            low_level_image_feature_batch = batch[7].to(device)

            if eeg_encoder_type == 'ATM':
                eeg_feature_high_level_batch = high_encoder(eeg_batch, subject_id_batch)
                eeg_feature_low_level_batch = low_encoder(eeg_batch, subject_id_batch)
            else:
                eeg_feature_high_level_batch = high_encoder(eeg_batch)
                eeg_feature_low_level_batch = low_encoder(eeg_batch)

            high_level_eeg_feature_batch = high_projector(eeg_feature_high_level_batch)
            low_level_eeg_feature_batch = low_projector(eeg_feature_low_level_batch)

            high_level_eeg_list.append(high_level_eeg_feature_batch.cpu().numpy())
            low_level_eeg_list.append(low_level_eeg_feature_batch.cpu().numpy())
            high_level_img_raw_list.append(high_level_image_feature_batch.cpu().numpy())
            low_level_img_raw_list.append(low_level_image_feature_batch.cpu().numpy())
            object_idx_list.append(object_idx_batch)
            image_idx_list.append(image_idx_batch)

    return {
        'high_level_eeg': np.concatenate(high_level_eeg_list, axis = 0),
        'low_level_eeg': np.concatenate(low_level_eeg_list, axis = 0),
        # No image projector is saved in the recon checkpoint → None (per request).
        'high_level_img': None,
        'low_level_img': None,
        'high_level_img_raw': np.concatenate(high_level_img_raw_list, axis = 0),
        'low_level_img_raw': np.concatenate(low_level_img_raw_list, axis = 0),
        'object_idx': np.concatenate(object_idx_list, axis = 0),
        'image_idx': np.concatenate(image_idx_list, axis = 0),
    }


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description = 'Dump Stage-1-style retrieval features from a Stage-2 recon checkpoint')

    parser.add_argument('--recon_checkpoint', type = str, required = True,
                        help = 'Path to trained recon checkpoint (<run>/checkpoints/<ckpt>.pth)')
    parser.add_argument('--alignment_checkpoint', type = str, default = '',
                        help = 'Stage-1 alignment checkpoint (overrides args.json if given). '
                               'Provides frozen-branch encoder/projector weights.')
    parser.add_argument('--save_features_path', type = str, required = True,
                        help = 'Output .pkl path')
    parser.add_argument('--split', type = str, choices = ['train', 'test'], default = 'test')
    parser.add_argument('--batch_size', type = int, default = 200)
    parser.add_argument('--num_workers', type = int, default = 4)
    parser.add_argument('--device', type = str, default = 'cuda')
    parser.add_argument('--seed', type = int, default = 42)

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    seed_everything(args.seed)

    cfg = load_run_config(args.recon_checkpoint, args.alignment_checkpoint)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # ---- Stage-1 feature dirs come from the alignment checkpoint's train_config.json ----
    stage1_cfg_path = os.path.join(os.path.dirname(cfg['alignment_checkpoint']), 'train_config.json')
    with open(stage1_cfg_path, 'r') as f:
        stage1_train_config: dict = json.load(f)
    for key in ('high_level_image_feature_dir', 'low_level_image_feature_dir'):
        if key not in stage1_train_config:
            raise KeyError(f"Key '{key}' missing from {stage1_cfg_path} — use the latest stage-1 training code.")

    # ---- Dataset (same as Stage-1 retrieval webapp: EEG + raw image features) ----
    print(f'\n>>> Loading {args.split} data <<<')
    dataset = EEGPreImageDataset(
        subject_ids = cfg['test_subject_ids'],
        eeg_data_dir = cfg['eeg_data_dir'],
        selected_channels = cfg['selected_channels'],
        time_window = cfg['time_window'],
        high_level_image_feature_dir = stage1_train_config['high_level_image_feature_dir'],
        low_level_image_feature_dir = stage1_train_config['low_level_image_feature_dir'],
        text_feature_dir = None,
        image_aug = False,
        high_level_aug_image_feature_dirs = [],
        low_level_aug_image_feature_dirs = [],
        average = True,
        _random = False,
        eeg_transform = None,
        train = args.split == 'train',
        image_test_aug = False,
        eeg_test_aug = False,
        frozen_eeg_prior = False,
    )
    dataloader = DataLoader(dataset, batch_size = args.batch_size, shuffle = False,
                            num_workers = args.num_workers)

    eeg_sample_points = dataset.num_sample_points
    channels_num = dataset.channels_num
    high_feature_dim = dataset.high_level_image_feature_dim
    low_feature_dim = dataset.low_level_image_feature_dim
    encoder_settings = stage1_encoder_settings(
        stage1_train_config, cfg['eeg_encoder_type'], cfg['selected_channels'],
        dataset.all_channels, high_feature_dim, low_feature_dim)
    high_eeg_dim = encoder_settings['high_dim']
    low_eeg_dim = encoder_settings['low_dim']
    encoder_kwargs = encoder_settings['encoder_kwargs']
    print(f'EEG channels: {channels_num}, sample points: {eeg_sample_points}')
    print(f'Feature dims — high: {high_feature_dim}, low: {low_feature_dim}')

    # ---- Build EEG encoders + projectors (encoder out dim == image feature dim) ----
    eeg_encoder_type = cfg['eeg_encoder_type']
    projector = cfg['projector']
    feature_dim = cfg['feature_dim']

    high_encoder = create_eeg_encoder(eeg_encoder_type, high_eeg_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    low_encoder = create_eeg_encoder(eeg_encoder_type, low_eeg_dim, eeg_sample_points, channels_num, **encoder_kwargs).to(device)
    high_projector = create_projector(projector, high_eeg_dim, feature_dim).to(device)
    low_projector = create_projector(projector, low_eeg_dim, feature_dim).to(device)

    # ---- Load weights: alignment ckpt first, override with fine-tuned recon weights ----
    # (same resolution order infer_recon.py uses.)
    print(f"\n>>> Loading alignment checkpoint: {cfg['alignment_checkpoint']} <<<")
    align_ckpt = torch.load(cfg['alignment_checkpoint'], map_location = device)
    high_encoder.load_state_dict(align_ckpt['model_high_level_state_dict'])
    low_encoder.load_state_dict(align_ckpt['model_low_level_state_dict'])
    high_projector.load_state_dict(align_ckpt['high_level_eeg_projector_state_dict'])
    low_projector.load_state_dict(align_ckpt['low_level_eeg_projector_state_dict'])

    print(f'\n>>> Loading recon checkpoint: {args.recon_checkpoint} <<<')
    recon_ckpt = torch.load(args.recon_checkpoint, map_location = device, weights_only = False)
    # The recon checkpoint only holds encoder/projector weights for a fine-tuned
    # (unfrozen) branch; frozen branches keep the Stage-1 weights loaded above.
    if 'high_encoder_state_dict' in recon_ckpt:
        high_encoder.load_state_dict(recon_ckpt['high_encoder_state_dict'])
        high_projector.load_state_dict(recon_ckpt['high_projector_state_dict'])
        print('Loaded fine-tuned high-level encoder/projector from recon checkpoint.')
    else:
        print('High-level branch was frozen in recon; using Stage-1 weights.')
    if 'low_encoder_state_dict' in recon_ckpt:
        low_encoder.load_state_dict(recon_ckpt['low_encoder_state_dict'])
        low_projector.load_state_dict(recon_ckpt['low_projector_state_dict'])
        print('Loaded fine-tuned low-level encoder/projector from recon checkpoint.')
    else:
        print('Low-level branch was frozen in recon; using Stage-1 weights.')

    # ---- Collect features ----
    print('\n>>> Collecting features <<<')
    features = collect_recon_embeddings(
        dataloader = dataloader,
        high_encoder = high_encoder,
        low_encoder = low_encoder,
        high_projector = high_projector,
        low_projector = low_projector,
        eeg_encoder_type = eeg_encoder_type,
        device = device,
    )

    n = features['high_level_eeg'].shape[0]
    print(f'Collected {n} samples.')
    print(f"  high_level_eeg: {features['high_level_eeg'].shape}")
    print(f"  low_level_eeg:  {features['low_level_eeg'].shape}")
    print(f"  high_level_img: {features['high_level_img']}  (no image projector in recon)")
    print(f"  low_level_img:  {features['low_level_img']}  (no image projector in recon)")
    print(f"  high_level_img_raw: {features['high_level_img_raw'].shape}")
    print(f"  low_level_img_raw:  {features['low_level_img_raw'].shape}")

    # ---- Save pickle (same call as stage1_retrieval_webapp line ~121) ----
    save_dir = os.path.dirname(args.save_features_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok = True)
    with open(args.save_features_path, 'wb') as f:
        pickle.dump(features, f, protocol = pickle.HIGHEST_PROTOCOL)
    print(f'\nFeatures saved to {args.save_features_path}')


if __name__ == '__main__':
    main()
