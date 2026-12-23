"""
Trains stage 1 alignment (encoder) network

Usage:
    (refer to scripts/intra-subjects.sh)
"""

import os
import argparse
import logging
from datetime import datetime
import json
import random
import time
import sys
import shutil

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import pandas as pd

from module.dataset import EEGPreImageDataset
from module.eeg_encoder.atm.atm import ATMS
from module.eeg_encoder.model import EEGNet, EEGProject, TSConv, EEGTransformer, EEGLinear, EEGProjectWidth, EEGProjectTimeShared, TSConvTemporal
from module.eeg_encoder.labram import LaBraMEncoder
from module.loss import ContrastiveLoss
from module.util import retrieve_all, retrieve_mixed
from module.projector import *
from module.eeg_augmentation import RandomTimeShift, RandomGaussianNoise, RandomChannelDropout, RandomSmooth

# Set the random seed. If not provided, generate a new one based on the current time.
def seed_everything(seed: int = None):
    if seed is None:
        # If no seed is provided, generate a new one based on the current time
        seed = int(time.time()) % (2**32 - 1)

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

if __name__ == '__main__':
    # Get input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0', type=str, help='training device')
    parser.add_argument('--num_epochs', default=50, type=int, help='number of epochs')
    parser.add_argument('--batch_size', default=1024, type=int, help='batch size')
    parser.add_argument('--learning_rate', default=1e-4, type=float)
    parser.add_argument('--output_dir', default='./result', type=str)
    parser.add_argument('--output_name', default=None, type=str)
    parser.add_argument('--run_dir', default=None, type=str, help='explicit new run directory; bypasses timestamp naming')
    parser.add_argument('--train_subject_ids', default=[8], nargs='+', type=int)
    parser.add_argument('--test_subject_ids', default=[8], nargs='+', type=int)
    parser.add_argument('--data_average', action='store_true')
    parser.add_argument('--data_random', action='store_true')
    parser.add_argument('--init_temperature', default=0.07, type=float)
    parser.add_argument('--t_learnable', action='store_true')
    parser.add_argument('--softplus', action='store_true')
    parser.add_argument('--alpha', default=1.0, type=float)
    parser.add_argument('--beta', default=1.0, type=float)
    parser.add_argument('--img_l2norm', action='store_true')
    parser.add_argument('--text_l2norm', action='store_true')
    parser.add_argument('--eeg_l2norm', action='store_true')
    parser.add_argument('--eeg_data_dir', default='./things_eeg/data/preprocessed_eeg', type=str, help='where your EEG data are')
    parser.add_argument("--selected_channels", default=[], nargs='*', type=str, help="selected EEG channels, empty means all channels")
    parser.add_argument('--time_window', type=int, default=[0, 250], nargs=2, help='time window for EEG data, in sample points')
    parser.add_argument('--eeg_aug', action='store_true')
    parser.add_argument('--eeg_aug_type', type=str, choices=['noise', 'time_shift', 'channel_dropout', 'smooth'], default='noise', help='eeg augmentation type')
    parser.add_argument('--eeg_encoder_type', type=str, choices=['ATM', "EEGNet", "EEGProject", "TSConv", "EEGTransformer", "Linear", "ProjectWidth", "LaBraM", "ProjectTimeShared", "TSConvTemporal"], default='EEGProject')
    # Temporal controls (Appendix B.8). Defaults reproduce the original encoders.
    parser.add_argument('--eegproject_smoothing_window', type=int, default=1, help='EEGProject input smoothing: odd moving-average window in samples (1 = off; 51 = 204 ms at 250 Hz)')
    parser.add_argument('--time_share_block', type=int, default=1, help='ProjectTimeShared: tie first-layer time weights in blocks of this many samples (1 = EEGProject; 10 = 40 ms)')
    parser.add_argument('--tsconv_conv_kernel', type=int, default=25, help='TSConvTemporal: temporal convolution kernel in samples (original 25 = 100 ms)')
    parser.add_argument('--tsconv_pool_window', type=int, default=51, help='TSConvTemporal: average-pooling window W in samples (original 51 = 204 ms)')
    parser.add_argument('--tsconv_pool_stride', type=int, default=5, help='TSConvTemporal: average-pooling stride S in samples (original 5 = 20 ms)')
    parser.add_argument('--mlp_hidden_dim', type=int, default=1024, help='hidden width of ProjectWidth; output dimensions remain unchanged')
    parser.add_argument('--high_eeg_width', type=int, default=None, help='EEGProject high-slot width, independent of image feature dimension')
    parser.add_argument('--low_eeg_width', type=int, default=None, help='EEGProject low-slot width, independent of image feature dimension')
    parser.add_argument('--labram_ckpt', type=str, default='', help='official pretrained checkpoint; required for LaBraM')
    parser.add_argument('--labram_model_size', choices=['base', 'large', 'huge'], default='base')
    parser.add_argument('--image_aug', action='store_true')
    parser.add_argument('--image_test_aug', action='store_true')
    parser.add_argument('--eeg_test_aug', action='store_true')
    parser.add_argument('--frozen_eeg_prior', action='store_true', help='whether to use frozen eeg prior')
    
    parser.add_argument('--projector', type=str, choices=['direct', 'linear', 'mlp'], default='direct')
    parser.add_argument('--feature_dim', type=int, default=512, help='dont work when direct')

    parser.add_argument('--high_level_image_feature_dir', default='./data/things_eeg/image_feature/RN50', type=str, help='where your high-level image feature are')
    parser.add_argument('--low_level_image_feature_dir', default='./data/things_eeg/image_feature/RN50-LOW', type=str, help='where your low-level image feature are')
    parser.add_argument('--high_level_aug_image_feature_dirs', default=[], nargs='+', type=str, help='where your high-level augmentation image feature are')
    parser.add_argument('--low_level_aug_image_feature_dirs', default=[], nargs='+', type=str, help='where your low-level augmentation image feature are')
    parser.add_argument('--text_feature_dir', default='./data/things_eeg/text_feature/BLIP2', type=str, help='where your text feature are')

    parser.add_argument('--save_weights', action='store_true', help='whether to save model weights')
    
    # Add target high and low checkpoints to save for blended
    # originally, we use accuracy as indicator to test when to stop in general,
    # use this override to upkeep data integrity.
    # All reported results pass fixed epochs (H60/L100) through the provided scripts.
    parser.add_argument('--target_high_epoch', default = 'None', type = str)
    parser.add_argument('--target_low_epoch', default = 'None', type = str)
    parser.add_argument('--fixed_epoch_only', action='store_true', help='save only explicitly fixed-epoch model weights, with no test-based selection')
    parser.add_argument('--diagnostic_epochs', nargs='*', type=int, default=[], help='predeclared diagnostic snapshots; primary fixed epochs remain unchanged')

    parser.add_argument('--seed', type=int, default=None, help='random seed for reproducibility')

    args = parser.parse_args()
    if args.mlp_hidden_dim <= 0:
        parser.error('--mlp_hidden_dim must be positive')
    if args.high_eeg_width is not None or args.low_eeg_width is not None:
        if args.eeg_encoder_type != 'EEGProject' or args.projector != 'linear':
            parser.error('EEG width overrides require EEGProject with linear projectors')
        if any(width is not None and width <= 0 for width in (args.high_eeg_width, args.low_eeg_width)):
            parser.error('EEG width overrides must be positive')
    if args.fixed_epoch_only:
        try:
            fixed_epochs = [int(args.target_high_epoch), int(args.target_low_epoch)]
        except ValueError:
            parser.error('--fixed_epoch_only requires explicit integer target epochs')
        if not args.save_weights or any(epoch < 1 or epoch > args.num_epochs for epoch in fixed_epochs):
            parser.error('--fixed_epoch_only requires --save_weights and target epochs in [1, num_epochs]')
    if args.eegproject_smoothing_window != 1 and args.eeg_encoder_type != 'EEGProject':
        parser.error('--eegproject_smoothing_window applies only to EEGProject')
    if args.eeg_encoder_type == 'LaBraM' and not os.path.isfile(args.labram_ckpt):
        parser.error('LaBraM requires --labram_ckpt pointing to an existing pretrained checkpoint')
    if args.diagnostic_epochs and (not args.fixed_epoch_only or
            len(set(args.diagnostic_epochs)) != len(args.diagnostic_epochs) or
            any(epoch < 1 or epoch > args.num_epochs for epoch in args.diagnostic_epochs)):
        parser.error('--diagnostic_epochs requires fixed-epoch mode and distinct epochs in [1, num_epochs]')
    
    seed = seed_everything(seed=args.seed)
    
    if args.run_dir is not None:
        log_dir = os.path.abspath(args.run_dir)
        # Never scan for, resume, replace, or remove another run.
        os.makedirs(log_dir, exist_ok=False)
    elif args.output_name is not None:
        log_dir = os.path.join(args.output_dir, f"{datetime.now().strftime(r'%Y%m%d-%H%M%S')}-{args.output_name}")
    else:
        log_dir = os.path.join(args.output_dir, datetime.now().strftime(r'%Y%m%d-%H%M%S'))
        
    log_dir_suffix = '-'.join(log_dir.split('-')[2:])
    if args.run_dir is None and os.path.exists(args.output_dir):
        for existing_dir in os.listdir(args.output_dir):
            if existing_dir.endswith(log_dir_suffix):
                if os.path.exists(os.path.join(args.output_dir, existing_dir, "result.csv")):
                    print(f"Experiment with the same name '{log_dir_suffix}' already exists. Exiting to avoid overwriting.")
                    sys.exit(0)
                else:
                    shutil.rmtree(os.path.join(args.output_dir, existing_dir))
                    print(f"Removed incomplete experiment directory '{existing_dir}' to avoid conflicts.")

    writer = SummaryWriter(log_dir=log_dir)
    
    # Save the configuration to a JSON file
    args_dict = vars(args)
    with open(os.path.join(writer.log_dir, "train_config.json"), 'w') as f:
        json.dump(args_dict, f, indent=4)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        encoding='utf-8',
        filename=f'{writer.log_dir}/train.log',
        filemode='w'
    )

    def log(str):
        logging.info(str)
        print(str)

    log('Input arguments:')
    for key, val in vars(args).items():
        log(f'{key:22} {val}')
        
    if args.run_dir is None:
        with open(os.path.join(args.output_dir, "last_run.txt"), 'w') as f:
            f.write(writer.log_dir)
        
    print("")
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    log(f'Using device: {device}')

    print('\n>>> Loading Train Data <<<')
    if args.eeg_aug:
        if args.eeg_aug_type == 'noise':
            eeg_transform = RandomGaussianNoise(std=0.001)
        elif args.eeg_aug_type == 'time_shift':
            eeg_transform = RandomTimeShift(max_shift=5)
        elif args.eeg_aug_type == 'channel_dropout':
            eeg_transform = RandomChannelDropout(drop_prob=0.1)
        elif args.eeg_aug_type == 'smooth':
            eeg_transform = RandomSmooth(kernel_size=5, smooth_prob=0.3)
    else:
        eeg_transform = None
    
    train_dataset = EEGPreImageDataset(
        subject_ids = args.train_subject_ids,
        eeg_data_dir = args.eeg_data_dir,
        selected_channels = args.selected_channels,
        time_window = args.time_window,
        high_level_image_feature_dir = args.high_level_image_feature_dir,
        low_level_image_feature_dir = args.low_level_image_feature_dir,
        text_feature_dir = args.text_feature_dir,
        image_aug = args.image_aug,
        high_level_aug_image_feature_dirs = args.high_level_aug_image_feature_dirs,
        low_level_aug_image_feature_dirs = args.low_level_aug_image_feature_dirs,
        average = args.data_average,
        _random = args.data_random,
        eeg_transform = eeg_transform,
        train = True,
        image_test_aug = args.image_test_aug,
        eeg_test_aug = args.eeg_test_aug,
        frozen_eeg_prior = args.frozen_eeg_prior
    )
    
    eeg_sample_points = train_dataset.num_sample_points
    log(f'EEG sample points: {eeg_sample_points}')
    high_level_image_feature_dim = train_dataset.high_level_image_feature_dim
    low_level_image_feature_dim = train_dataset.low_level_image_feature_dim
    text_feature_dim = train_dataset.text_feature_dim
    
    # TODO: placed as 'high_level_image_feature_dim' for now
    eeg_encoder_high_level_feature_dim_out = args.high_eeg_width or high_level_image_feature_dim
    eeg_encoder_low_level_feature_dim_out = args.low_eeg_width or low_level_image_feature_dim

    log(f'high-level image feature dimension: {high_level_image_feature_dim}')
    log(f'low-level image feature dimension: {low_level_image_feature_dim}')
    log(f'text feature dimension: {text_feature_dim}')
    log(f'eeg feature HIGH LEVEL (out) dimension: {eeg_encoder_high_level_feature_dim_out}')
    log(f'eeg feature LOW LEVEL (out) dimension: {eeg_encoder_low_level_feature_dim_out}')

    log(f'data length: {len(train_dataset)}')
    channels_num = train_dataset.channels_num
    log(f'number of channels: {channels_num}')

    dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    
    print('\n>>> Loading Test Data <<<')
    test_dataset = EEGPreImageDataset(
        subject_ids = args.test_subject_ids,
        eeg_data_dir = args.eeg_data_dir,
        selected_channels = args.selected_channels,
        time_window = args.time_window,
        high_level_image_feature_dir = args.high_level_image_feature_dir,
        low_level_image_feature_dir = args.low_level_image_feature_dir,
        text_feature_dir = args.text_feature_dir,
        image_aug = args.image_aug,
        high_level_aug_image_feature_dirs = args.high_level_aug_image_feature_dirs,
        low_level_aug_image_feature_dirs = args.low_level_aug_image_feature_dirs,
        average = True,
        _random = False,
        eeg_transform = eeg_transform,
        train = False,
        image_test_aug = args.image_test_aug,
        eeg_test_aug = args.eeg_test_aug,
        frozen_eeg_prior = args.frozen_eeg_prior
    )
    test_dataloader = DataLoader(test_dataset, batch_size=200, shuffle=False)
    
    args_dict = vars(args)
    keys_needed = ['eeg_encoder_type', 'eeg_data_dir', 'high_level_image_feature_dir', 'low_level_image_feature_dir']
    inference_config = {k: args_dict[k] for k in keys_needed}
    inference_config['eeg_sample_points'] = eeg_sample_points
    inference_config['eeg_encoder_high_level_feature_dim_out'] = eeg_encoder_high_level_feature_dim_out
    inference_config['eeg_encoder_low_level_feature_dim_out'] = eeg_encoder_low_level_feature_dim_out
    inference_config['high_level_image_feature_dim'] = high_level_image_feature_dim
    inference_config['low_level_image_feature_dim'] = low_level_image_feature_dim
    inference_config['text_feature_dim'] = text_feature_dim
    inference_config['projector_output_dim'] = args.feature_dim
    inference_config['mlp_hidden_dim'] = args.mlp_hidden_dim
    inference_config['labram_model_size'] = args.labram_model_size
    inference_config['eegproject_smoothing_window'] = args.eegproject_smoothing_window
    inference_config['time_share_block'] = args.time_share_block
    inference_config['tsconv_conv_kernel'] = args.tsconv_conv_kernel
    inference_config['tsconv_pool_window'] = args.tsconv_pool_window
    inference_config['tsconv_pool_stride'] = args.tsconv_pool_stride
    with open(os.path.join(writer.log_dir, "evaluate_config.json"), 'w') as f:
        json.dump(inference_config, f, indent=4)
    
    if args.eeg_encoder_type == 'ATM':
        model_high_level = ATMS(feature_dim = eeg_encoder_high_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
        model_low_level = ATMS(feature_dim = eeg_encoder_low_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
    elif args.eeg_encoder_type == 'EEGNet':
        model_high_level = EEGNet(feature_dim = eeg_encoder_high_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
        model_low_level = EEGNet(feature_dim = eeg_encoder_low_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
    elif args.eeg_encoder_type == 'EEGProject':
        model_high_level = EEGProject(feature_dim = eeg_encoder_high_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num, smoothing_window = args.eegproject_smoothing_window)
        model_low_level = EEGProject(feature_dim = eeg_encoder_low_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num, smoothing_window = args.eegproject_smoothing_window)
    elif args.eeg_encoder_type == 'TSConv':
        model_high_level = TSConv(feature_dim = eeg_encoder_high_level_feature_dim_out, eeg_sample_points =  eeg_sample_points, channels_num = channels_num)
        model_low_level = TSConv(feature_dim = eeg_encoder_low_level_feature_dim_out, eeg_sample_points =  eeg_sample_points, channels_num = channels_num)
    elif args.eeg_encoder_type == 'EEGTransformer':
        model_high_level = EEGTransformer(feature_dim = eeg_encoder_high_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
        model_low_level = EEGTransformer(feature_dim = eeg_encoder_low_level_feature_dim_out, eeg_sample_points = eeg_sample_points, channels_num = channels_num)
    elif args.eeg_encoder_type == 'Linear':
        model_high_level = EEGLinear(feature_dim=eeg_encoder_high_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num)
        model_low_level = EEGLinear(feature_dim=eeg_encoder_low_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num)
    elif args.eeg_encoder_type == 'ProjectTimeShared':
        model_high_level = EEGProjectTimeShared(feature_dim=eeg_encoder_high_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, share_block=args.time_share_block)
        model_low_level = EEGProjectTimeShared(feature_dim=eeg_encoder_low_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, share_block=args.time_share_block)
    elif args.eeg_encoder_type == 'TSConvTemporal':
        tsconv_kwargs = dict(conv_kernel=args.tsconv_conv_kernel, pool_window=args.tsconv_pool_window, pool_stride=args.tsconv_pool_stride)
        model_high_level = TSConvTemporal(feature_dim=eeg_encoder_high_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, **tsconv_kwargs)
        model_low_level = TSConvTemporal(feature_dim=eeg_encoder_low_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, **tsconv_kwargs)
    elif args.eeg_encoder_type == 'ProjectWidth':
        model_high_level = EEGProjectWidth(feature_dim=eeg_encoder_high_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, hidden_dim=args.mlp_hidden_dim)
        model_low_level = EEGProjectWidth(feature_dim=eeg_encoder_low_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, hidden_dim=args.mlp_hidden_dim)
    elif args.eeg_encoder_type == 'LaBraM':
        channel_names = args.selected_channels or train_dataset.all_channels
        model_high_level = LaBraMEncoder(feature_dim=eeg_encoder_high_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, channel_names=channel_names, model_size=args.labram_model_size)
        model_low_level = LaBraMEncoder(feature_dim=eeg_encoder_low_level_feature_dim_out, eeg_sample_points=eeg_sample_points, channels_num=channels_num, channel_names=channel_names, model_size=args.labram_model_size)
        loading_report = {
            'checkpoint': os.path.abspath(args.labram_ckpt),
            'policy': 'Require every transferable backbone key and shape; explicitly report new head/mean-pool norm and ignored pretraining-only heads',
            'branches': {},
        }
        for branch, encoder in [('high', model_high_level), ('low', model_low_level)]:
            missing, unexpected = encoder.load_pretrained(args.labram_ckpt)
            loading_report['branches'][branch] = {
                **encoder.pretrained_loading_report,
                'backbone_validation': 'passed',
                'missing_keys': list(missing),
                'unexpected_keys': list(unexpected),
            }
            log(f'LaBraM {branch}: checkpoint={args.labram_ckpt}, missing={missing}, unexpected={unexpected}')
            log(f'LaBraM {branch}: input_hz=250, patch_hz=200, patch_size={encoder.patch_size}, patches_per_channel={encoder.num_patches}, frozen=False')
        with open(os.path.join(writer.log_dir, 'labram_loading.json'), 'w') as f:
            json.dump(loading_report, f, indent=4)
    model_high_level = model_high_level.to(device)
    model_low_level = model_low_level.to(device)

    # Output the number of trainable parameters in the model (formatted in millions)
    num_params = sum(p.numel() for p in model_high_level.parameters() if p.requires_grad)
    num_params_m = num_params / 1e6
    log(f'EEG Encoder HIGH LEVEL trainable parameters: {num_params_m:.2f}M')

    num_params = sum(p.numel() for p in model_low_level.parameters() if p.requires_grad)
    num_params_m = num_params / 1e6
    log(f'EEG Encoder LOW LEVEL trainable parameters: {num_params_m:.2f}M')

    log(f"str(model_high_level): {str(model_high_level)}")
    log(f"str(model_low_level): {str(model_low_level)}")

    if args.projector == 'direct':
        if not (
            eeg_encoder_high_level_feature_dim_out == high_level_image_feature_dim and
            eeg_encoder_low_level_feature_dim_out == low_level_image_feature_dim and
            eeg_encoder_high_level_feature_dim_out == text_feature_dim # use high level as stub
        ):
            raise ValueError(
                "Projector 'direct' requires eeg/high-level-image/low-level-image/text feature dimensions to match."
            )
        high_level_eeg_projector = ProjectorDirect().to(device)
        low_level_eeg_projector = ProjectorDirect().to(device)
        high_level_img_projector = ProjectorDirect().to(device)
        low_level_img_projector = ProjectorDirect().to(device)
        text_projector = ProjectorDirect().to(device)
    elif args.projector == 'linear':
        high_level_eeg_projector = ProjectorLinear(eeg_encoder_high_level_feature_dim_out, args.feature_dim).to(device)
        low_level_eeg_projector = ProjectorLinear(eeg_encoder_low_level_feature_dim_out, args.feature_dim).to(device)
        high_level_img_projector = ProjectorLinear(high_level_image_feature_dim, args.feature_dim).to(device)
        low_level_img_projector = ProjectorLinear(low_level_image_feature_dim, args.feature_dim).to(device)
        text_projector = ProjectorLinear(text_feature_dim, args.feature_dim).to(device)
    elif args.projector == 'mlp':
        high_level_eeg_projector = ProjectorMLP(eeg_encoder_high_level_feature_dim_out, args.feature_dim).to(device)
        low_level_eeg_projector = ProjectorMLP(eeg_encoder_low_level_feature_dim_out, args.feature_dim).to(device)
        high_level_img_projector = ProjectorMLP(high_level_image_feature_dim, args.feature_dim).to(device)
        low_level_img_projector = ProjectorMLP(low_level_image_feature_dim, args.feature_dim).to(device)
        text_projector = ProjectorMLP(text_feature_dim, args.feature_dim).to(device)
        
    num_params = (
        sum(p.numel() for p in high_level_eeg_projector.parameters() if p.requires_grad)
        + sum(p.numel() for p in low_level_eeg_projector.parameters() if p.requires_grad)
        + sum(p.numel() for p in high_level_img_projector.parameters() if p.requires_grad)
        + sum(p.numel() for p in low_level_img_projector.parameters() if p.requires_grad)
        + sum(p.numel() for p in text_projector.parameters() if p.requires_grad)
    )
    num_params_m = num_params / 1e6
    log(f'Projector trainable parameters: {num_params_m:.2f}M')
    active_components = {
        'high_encoder': model_high_level, 'low_encoder': model_low_level,
        'high_eeg_projector': high_level_eeg_projector, 'low_eeg_projector': low_level_eeg_projector,
        'high_image_projector': high_level_img_projector, 'low_image_projector': low_level_img_projector,
    }
    component_counts = {name: sum(p.numel() for p in model.parameters() if p.requires_grad)
                        for name, model in active_components.items()}
    high_storage = {p.data_ptr() for p in model_high_level.parameters()}
    low_storage = {p.data_ptr() for p in model_low_level.parameters()}
    shared_encoder_parameters = bool(high_storage & low_storage)
    if shared_encoder_parameters:
        raise ValueError('the two EEG encoder branches must not share parameter storage')
    parameter_report = {
        'components': component_counts,
        'active_total': sum(component_counts.values()),
        'excluded_unused_text_projector': sum(p.numel() for p in text_projector.parameters() if p.requires_grad),
        'definition': 'two EEG encoders and four active EEG/image projectors; excludes unused text projector',
        'shared_encoder_parameter_storage': shared_encoder_parameters,
        'initialization': 'separate model constructors draw sequentially from the seeded RNG; no branch weights are copied',
        'high_eeg_width': eeg_encoder_high_level_feature_dim_out,
        'low_eeg_width': eeg_encoder_low_level_feature_dim_out,
        'high_image_dim': high_level_image_feature_dim,
        'low_image_dim': low_level_image_feature_dim,
    }
    with open(os.path.join(writer.log_dir, 'active_parameter_counts.json'), 'w') as f:
        json.dump(parameter_report, f, indent=2)
    log(f'Active encoder + EEG/image projector parameters: {parameter_report["active_total"]}')
    
    # Two independent criterion instances so each branch learns its own temperature.
    # text_projector belongs to the high-level branch (text alignment is a high-level
    # semantic objective; beta=1.0 default disables it, but the param grouping stays correct).
    criterion_high = ContrastiveLoss(args.init_temperature, args.alpha, args.beta, args.eeg_l2norm, args.img_l2norm, args.text_l2norm, args.t_learnable, args.softplus).to(device)
    criterion_low  = ContrastiveLoss(args.init_temperature, args.alpha, args.beta, args.eeg_l2norm, args.img_l2norm, args.text_l2norm, args.t_learnable, args.softplus).to(device)
    log(f"criterion_high: {str(criterion_high)}")
    log(f"criterion_low:  {str(criterion_low)}")

    # check args.beta, should be 1.0 default, legacy param
    if args.beta != 1.0:
        log(f"WARNING: You are using beta={args.beta}, legacy feature, does NOTHING!!!")

    # High-level branch: encoder + projectors + text projector + temperature.
    # Low-level branch:  encoder + projectors + temperature.
    # Separate optimizers ensure each backward pass updates only its own branch.
    high_level_params = (
        list(model_high_level.parameters())
        + list(high_level_eeg_projector.parameters())
        + list(high_level_img_projector.parameters())
        # NOTE: text level actually not used
        + list(text_projector.parameters())
    )
    low_level_params = (
        list(model_low_level.parameters())
        + list(low_level_eeg_projector.parameters())
        + list(low_level_img_projector.parameters())
    )
    if args.t_learnable:
        high_level_params.extend([p for p in criterion_high.parameters() if p.requires_grad])
        low_level_params.extend([p for p in criterion_low.parameters() if p.requires_grad])

    optimizer_high = optim.AdamW(high_level_params, lr = args.learning_rate, betas = (0.9, 0.999), weight_decay = 1e-4)
    optimizer_low  = optim.AdamW(low_level_params,  lr = args.learning_rate, betas = (0.9, 0.999), weight_decay = 1e-4)

    # Training process
    model_high_level.train()
    model_low_level.train()
    high_level_eeg_projector.train()
    low_level_eeg_projector.train()
    high_level_img_projector.train()
    low_level_img_projector.train()
    text_projector.train()
    best_high_top1_acc = 0.0
    best_high_top5_acc = 0.0
    best_low_top1_acc = 0.0
    best_low_top5_acc = 0.0
    for epoch in range(1, args.num_epochs + 1):
        model_high_level.train()
        model_low_level.train()
        total_loss = 0.0
        total_train_high_level_loss = 0.0
        total_train_low_level_loss = 0.0
        for batch in tqdm(dataloader, desc = f"Epoch {epoch}/{args.num_epochs} [Train]"):
            eeg_batch = batch[0].to(device)
            high_level_image_feature_batch = batch[1].to(device)
            text_feature_batch = batch[2].to(device)
            subject_id_batch = batch[3].to(device)
            low_level_image_feature_batch = batch[7].to(device)

            if args.eeg_encoder_type in ['ATM']:
                eeg_feature_high_level_batch = model_high_level(eeg_batch, subject_id_batch)
                eeg_feature_low_level_batch = model_low_level(eeg_batch, subject_id_batch)
            else:
                eeg_feature_high_level_batch = model_high_level(eeg_batch)
                eeg_feature_low_level_batch = model_low_level(eeg_batch)

            # --- High-level branch backward pass ---
            # Projects both EEG and image features, then computes the contrastive loss
            # for the high-level branch only and back-propagates through it independently.
            high_level_eeg_feature_batch   = high_level_eeg_projector(eeg_feature_high_level_batch)
            high_level_image_feature_batch = high_level_img_projector(high_level_image_feature_batch)
            text_feature_batch_proj        = text_projector(text_feature_batch)
            high_level_loss: torch.Tensor  = criterion_high(high_level_eeg_feature_batch, high_level_image_feature_batch, text_feature_batch_proj)
            optimizer_high.zero_grad()
            high_level_loss.backward()
            optimizer_high.step()

            # --- Low-level branch backward pass ---
            # The low-level encoder output is re-computed (its graph was freed above) so
            # that this backward only touches low-level parameters.
            if args.eeg_encoder_type in ['ATM']:
                eeg_feature_low_level_batch = model_low_level(eeg_batch, subject_id_batch)
            else:
                eeg_feature_low_level_batch = model_low_level(eeg_batch)
            low_level_eeg_feature_batch   = low_level_eeg_projector(eeg_feature_low_level_batch)
            low_level_image_feature_batch = low_level_img_projector(low_level_image_feature_batch)
            low_level_loss: torch.Tensor  = criterion_low(low_level_eeg_feature_batch, low_level_image_feature_batch, text_feature_batch)
            optimizer_low.zero_grad()
            low_level_loss.backward()
            optimizer_low.step()

            # Calculate total loss for logging
            total_loss += high_level_loss.item() + low_level_loss.item()
            total_train_high_level_loss += high_level_loss.item()
            total_train_low_level_loss += low_level_loss.item()

        avg_loss = total_loss / len(dataloader)
        avg_train_high_level_loss = total_train_high_level_loss / len(dataloader)
        avg_train_low_level_loss = total_train_low_level_loss / len(dataloader)
        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('Loss/train_high_level', avg_train_high_level_loss, epoch)
        writer.add_scalar('Loss/train_low_level', avg_train_low_level_loss, epoch)
        log(f"Epoch [{epoch}/{args.num_epochs}] Train Loss: {avg_loss:.4f}")
        log(f"Train high_level_loss = {avg_train_high_level_loss:.4f}\tlow_level_loss = {avg_train_low_level_loss:.4f}")
        if args.save_weights and not args.fixed_epoch_only:
            torch.save({
                'epoch': epoch,
                'model_high_level_state_dict': model_high_level.state_dict(),
                'model_low_level_state_dict': model_low_level.state_dict(),
                'high_level_eeg_projector_state_dict': high_level_eeg_projector.state_dict(),
                'low_level_eeg_projector_state_dict': low_level_eeg_projector.state_dict(),
                'high_level_img_projector_state_dict': high_level_img_projector.state_dict(),
                'low_level_img_projector_state_dict': low_level_img_projector.state_dict(),
                # Optimizer states stored per-branch; downstream loaders that only read
                # model/projector state_dicts are unaffected by this key change.
                'optimizer_high_state_dict': optimizer_high.state_dict(),
                'optimizer_low_state_dict': optimizer_low.state_dict(),
                'loss': avg_loss
            }, f"{writer.log_dir}/checkpoint_last.pth")

        model_high_level.eval()
        model_low_level.eval()
        high_level_eeg_projector.eval()
        low_level_eeg_projector.eval()
        high_level_img_projector.eval()
        low_level_img_projector.eval()
        text_projector.eval()
        total_test_loss = 0.0
        high_level_eeg_feature_list = []
        high_level_image_feature_list = []
        low_level_eeg_feature_list = []
        low_level_image_feature_list = []
        total_test_high_level_loss = 0.0
        total_test_low_level_loss = 0.0

        with torch.no_grad():
            for batch in test_dataloader:
                eeg_batch = batch[0].to(device)

                high_level_image_feature_batch = batch[1].to(device)
                low_level_image_feature_batch = batch[7].to(device)

                text_feature_batch = batch[2].to(device)
                subject_id_batch = batch[3].to(device)

                if args.eeg_encoder_type in ['ATM']:
                    eeg_feature_high_level_batch = model_high_level(eeg_batch, subject_id_batch)
                    eeg_feature_low_level_batch = model_low_level(eeg_batch, subject_id_batch)
                else:
                    eeg_feature_high_level_batch = model_high_level(eeg_batch)
                    eeg_feature_low_level_batch = model_low_level(eeg_batch)

                high_level_eeg_feature_batch = high_level_eeg_projector(eeg_feature_high_level_batch)
                low_level_eeg_feature_batch = low_level_eeg_projector(eeg_feature_low_level_batch)
                high_level_image_feature_batch = high_level_img_projector(high_level_image_feature_batch)
                low_level_image_feature_batch = low_level_img_projector(low_level_image_feature_batch)
                text_feature_batch = text_projector(text_feature_batch)
                
                high_level_loss = criterion_high(high_level_eeg_feature_batch, high_level_image_feature_batch, text_feature_batch)
                low_level_loss  = criterion_low(low_level_eeg_feature_batch, low_level_image_feature_batch, text_feature_batch)
                loss = high_level_loss + low_level_loss
                total_test_loss += loss.item()
                total_test_high_level_loss += high_level_loss.item()
                total_test_low_level_loss += low_level_loss.item()

                high_level_eeg_feature_list.append(high_level_eeg_feature_batch.cpu().numpy())
                high_level_image_feature_list.append(high_level_image_feature_batch.cpu().numpy())
                low_level_eeg_feature_list.append(low_level_eeg_feature_batch.cpu().numpy())
                low_level_image_feature_list.append(low_level_image_feature_batch.cpu().numpy())

                # del eeg_batch, image_feature_batch
                # torch.cuda.empty_cache()

        avg_test_loss = total_test_loss / len(test_dataloader)
        avg_test_high_level_loss = total_test_high_level_loss / len(test_dataloader)
        avg_test_low_level_loss = total_test_low_level_loss / len(test_dataloader)
        writer.add_scalar('Loss/test', avg_test_loss, epoch)
        writer.add_scalar('Loss/test_high_level', avg_test_high_level_loss, epoch)
        writer.add_scalar('Loss/test_low_level', avg_test_low_level_loss, epoch)

        # Concatenate all EEG and image features for retrieval
        high_level_eeg_all = np.concatenate(high_level_eeg_feature_list, axis=0)
        high_level_image_all = np.concatenate(high_level_image_feature_list, axis=0)
        low_level_eeg_all = np.concatenate(low_level_eeg_feature_list, axis=0)
        low_level_image_all = np.concatenate(low_level_image_feature_list, axis=0)

        # NOTE: data average is NOT used
        high_top5_count, high_top1_count, total = retrieve_all(high_level_eeg_all, high_level_image_all, args.data_average)
        low_top5_count, low_top1_count, _ = retrieve_all(low_level_eeg_all, low_level_image_all, args.data_average)

        high_level_top5_acc = high_top5_count / total * 100
        high_level_top1_acc = high_top1_count / total * 100
        low_level_top5_acc = low_top5_count / total * 100
        low_level_top1_acc = low_top1_count / total * 100

        log(f"high_level_top5 {high_level_top5_acc:.2f}%\thigh_level_top1 {high_level_top1_acc:.2f}%\tlow_level_top5 {low_level_top5_acc:.2f}%\tlow_level_top1 {low_level_top1_acc:.2f}%\tTest Loss: {avg_test_loss:.4f}")
        log(f"Test high_level_loss = {avg_test_high_level_loss:.4f}\tlow_level_loss = {avg_test_low_level_loss:.4f}")

        # log accuracy to tensorboard
        writer.add_scalar('Accuracy/high_level_top5', high_level_top5_acc, epoch)
        writer.add_scalar('Accuracy/high_level_top1', high_level_top1_acc, epoch)
        writer.add_scalar('Accuracy/low_level_top5', low_level_top5_acc, epoch)
        writer.add_scalar('Accuracy/low_level_top1', low_level_top1_acc, epoch)

        # if true we do the mixed retrieval
        # manually set this please
        if False:
            # weights
            high_level_eeg_weight = 0.5
            low_level_eeg_weight = 1.0
            # mixed retrieval
            mixed_top5_count, mixed_top1_count, _ = retrieve_mixed(
                high_level_eeg_all, low_level_eeg_all, high_level_image_all, low_level_image_all,
                high_level_eeg_weight, low_level_eeg_weight
            )
            # convert to percentage
            mixed_top5_acc = mixed_top5_count / total * 100
            mixed_top1_acc = mixed_top1_count / total * 100
            # log mixed accuracy to tensorboard
            writer.add_scalar('Accuracy/mixed_top5', mixed_top5_acc, epoch)
            writer.add_scalar('Accuracy/mixed_top1', mixed_top1_acc, epoch)

        # Save the best model
        # Determine which branch checkpoints to save (HIGH / LOW).
        improved = []

        # we determine saving strategy first
        # then we save HIGH and LOW branches accordingly
        if args.target_high_epoch.lower() != 'none':
            if epoch == int(args.target_high_epoch):
                improved.append("HIGH")
        else:
            if high_level_top1_acc > best_high_top1_acc:
                improved.append("HIGH")
        if args.target_low_epoch.lower() != 'none':
            if epoch == int(args.target_low_epoch):
                improved.append("LOW")
        else:
            if low_level_top1_acc > best_low_top1_acc:
                improved.append("LOW")
        
        if len(improved) > 0:
            # Prepare a single save state to reuse for each improved criterion.
            # Model and projector keys are identical to the joint-training format so
            # that train_recon.py can load this checkpoint without any changes.
            save_state = {
                'epoch': epoch,
                'model_high_level_state_dict': model_high_level.state_dict(),
                'model_low_level_state_dict': model_low_level.state_dict(),
                'high_level_eeg_projector_state_dict': high_level_eeg_projector.state_dict(),
                'low_level_eeg_projector_state_dict': low_level_eeg_projector.state_dict(),
                'high_level_img_projector_state_dict': high_level_img_projector.state_dict(),
                'low_level_img_projector_state_dict': low_level_img_projector.state_dict(),
                'optimizer_high_state_dict': optimizer_high.state_dict(),
                'optimizer_low_state_dict': optimizer_low.state_dict(),
                'loss': avg_test_loss
            }
            # Update corresponding best metrics and write checkpoints per criterion
            for which in improved:
                if which == "HIGH":
                    best_high_top5_acc = high_level_top5_acc
                    best_high_top1_acc = high_level_top1_acc
                elif which == "LOW":
                    best_low_top5_acc = low_level_top5_acc
                    best_low_top1_acc = low_level_top1_acc

                if args.save_weights:
                    if args.fixed_epoch_only:
                        # Both branches are retained for the predeclared equal-epoch controls.
                        model_state = {key: value for key, value in save_state.items()
                                       if not key.startswith('optimizer_')}
                        torch.save(model_state, f"{writer.log_dir}/checkpoint_fixed_{which}_epoch{epoch}.pth")
                    else:
                        torch.save(save_state, f"{writer.log_dir}/checkpoint_best_{which}.pth")
    
        if epoch in args.diagnostic_epochs:
            torch.save({
                'epoch': epoch,
                'purpose': 'predeclared diagnostic snapshot; not primary checkpoint selection',
                'model_high_level_state_dict': model_high_level.state_dict(),
                'model_low_level_state_dict': model_low_level.state_dict(),
                'high_level_eeg_projector_state_dict': high_level_eeg_projector.state_dict(),
                'low_level_eeg_projector_state_dict': low_level_eeg_projector.state_dict(),
                'high_level_img_projector_state_dict': high_level_img_projector.state_dict(),
                'low_level_img_projector_state_dict': low_level_img_projector.state_dict(),
            }, f'{writer.log_dir}/checkpoint_diagnostic_epoch{epoch}.pth')

    result_dict = {}
    result_dict['high_level_top1 acc'] = f'{high_level_top1_acc:.2f}'
    result_dict['high_level_top5 acc'] = f'{high_level_top5_acc:.2f}'
    result_dict['low_level_top1 acc'] = f'{low_level_top1_acc:.2f}'
    result_dict['low_level_top5 acc'] = f'{low_level_top5_acc:.2f}'
    result_dict['best_high_level_top1 acc'] = f'{best_high_top1_acc:.2f}'
    result_dict['best_high_level_top5 acc'] = f'{best_high_top5_acc:.2f}'
    result_dict['best_low_level_top1 acc'] = f'{best_low_top1_acc:.2f}'
    result_dict['best_low_level_top5 acc'] = f'{best_low_top5_acc:.2f}'
    if args.fixed_epoch_only:
        result_dict = {
            'high_epoch': fixed_epochs[0], 'low_epoch': fixed_epochs[1],
            'fixed_high_top1': f'{best_high_top1_acc:.2f}',
            'fixed_high_top5': f'{best_high_top5_acc:.2f}',
            'fixed_low_top1': f'{best_low_top1_acc:.2f}',
            'fixed_low_top5': f'{best_low_top5_acc:.2f}',
        }
    df =pd.DataFrame(result_dict, index=[0])
    df.to_csv(os.path.join(log_dir, 'result.csv'), index=False)
    
    if args.fixed_epoch_only:
        log(f'Fixed epochs H{fixed_epochs[0]}/L{fixed_epochs[1]}: high Top-1 {best_high_top1_acc:.2f}%, low Top-1 {best_low_top1_acc:.2f}%')
    else:
        log(f'high_level_best_top5: {best_high_top5_acc:.2f} high_level_best_top1: {best_high_top1_acc:.2f} low_level_best_top5: {best_low_top5_acc:.2f} low_level_best_top1: {best_low_top1_acc:.2f}')

    # Blended checkpoint: high-level weights from best-HIGH, low-level weights from best-LOW.
    # Model and projector keys are identical to the joint-training format so train_recon.py
    # can load this checkpoint without any changes.
    if args.save_weights:
        if args.fixed_epoch_only:
            high_path = f"{writer.log_dir}/checkpoint_fixed_HIGH_epoch{int(args.target_high_epoch)}.pth"
            low_path = f"{writer.log_dir}/checkpoint_fixed_LOW_epoch{int(args.target_low_epoch)}.pth"
            best_high_checkpoint = torch.load(high_path, map_location='cpu', weights_only=True)
            best_low_checkpoint = torch.load(low_path, map_location='cpu', weights_only=True)
            if (best_high_checkpoint['epoch'], best_low_checkpoint['epoch']) != tuple(fixed_epochs):
                raise ValueError('fixed checkpoint epochs disagree with the requested protocol')
        else:
            best_high_checkpoint = torch.load(f"{writer.log_dir}/checkpoint_best_HIGH.pth")
            best_low_checkpoint = torch.load(f"{writer.log_dir}/checkpoint_best_LOW.pth")

        blended_checkpoint = {
            'epoch': f"H{best_high_checkpoint['epoch']}_L{best_low_checkpoint['epoch']}",
            'model_high_level_state_dict': best_high_checkpoint['model_high_level_state_dict'],
            'model_low_level_state_dict': best_low_checkpoint['model_low_level_state_dict'],
            'high_level_eeg_projector_state_dict': best_high_checkpoint['high_level_eeg_projector_state_dict'],
            'low_level_eeg_projector_state_dict': best_low_checkpoint['low_level_eeg_projector_state_dict'],
            'high_level_img_projector_state_dict': best_high_checkpoint['high_level_img_projector_state_dict'],
            'low_level_img_projector_state_dict': best_low_checkpoint['low_level_img_projector_state_dict'],
            'optimizer_high_state_dict': None,  # not meaningful for a blended snapshot
            'optimizer_low_state_dict': None,
            'loss': None
        }

        if args.fixed_epoch_only:
            blended_path = f"{writer.log_dir}/checkpoint_fixed_H{fixed_epochs[0]}_L{fixed_epochs[1]}.pth"
        else:
            blended_path = f"{writer.log_dir}/checkpoint_best_BLENDED.pth"
        torch.save(blended_checkpoint, blended_path)
    writer.close()
