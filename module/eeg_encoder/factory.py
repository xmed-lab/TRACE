"""
Shared EEG encoder construction for Stage 2 (VAR and diffusion decoders).

Stage 2 rebuilds the two Stage-1 branches and loads their trained weights from
the alignment checkpoint. Encoder hyper-parameters therefore come from the
Stage-1 ``train_config.json`` saved next to that checkpoint, so the rebuilt
graph matches the trained one. Constructors mirror ``train.py``.
"""

from __future__ import annotations

import torch.nn as nn

from module.eeg_encoder.atm.atm import ATMS
from module.eeg_encoder.model import (
    EEGNet, EEGProject, TSConv, EEGTransformer, EEGLinear, EEGProjectWidth,
    EEGProjectTimeShared, TSConvTemporal,
)

EEG_ENCODER_TYPES = [
    'ATM', 'EEGNet', 'EEGProject', 'TSConv', 'EEGTransformer',
    'Linear', 'ProjectWidth', 'LaBraM', 'ProjectTimeShared', 'TSConvTemporal',
]


TEMPORAL_CONTROL_KEYS = (
    'eegproject_smoothing_window', 'time_share_block',
    'tsconv_conv_kernel', 'tsconv_pool_window', 'tsconv_pool_stride',
)


def create_eeg_encoder(eeg_encoder_type: str, feature_dim: int,
                       eeg_sample_points: int, channels_num: int, *,
                       mlp_hidden_dim: int = 1024,
                       channel_names: list[str] | None = None,
                       labram_model_size: str = 'base',
                       eegproject_smoothing_window: int = 1,
                       time_share_block: int = 1,
                       tsconv_conv_kernel: int = 25,
                       tsconv_pool_window: int = 51,
                       tsconv_pool_stride: int = 5) -> nn.Module:
    """Instantiate one EEG encoder branch exactly as ``train.py`` does.

    LaBraM weights are not loaded from the pretrained file here: Stage 2 loads
    the complete fine-tuned Stage-1 state from the alignment checkpoint.
    """
    common = dict(feature_dim = feature_dim, eeg_sample_points = eeg_sample_points,
                  channels_num = channels_num)
    if eeg_encoder_type == 'ATM':
        return ATMS(**common)
    if eeg_encoder_type == 'EEGNet':
        return EEGNet(**common)
    if eeg_encoder_type == 'EEGProject':
        return EEGProject(**common, smoothing_window = eegproject_smoothing_window)
    if eeg_encoder_type == 'TSConv':
        return TSConv(**common)
    if eeg_encoder_type == 'EEGTransformer':
        return EEGTransformer(**common)
    if eeg_encoder_type == 'Linear':
        return EEGLinear(**common)
    if eeg_encoder_type == 'ProjectWidth':
        return EEGProjectWidth(**common, hidden_dim = mlp_hidden_dim)
    if eeg_encoder_type == 'ProjectTimeShared':
        return EEGProjectTimeShared(**common, share_block = time_share_block)
    if eeg_encoder_type == 'TSConvTemporal':
        return TSConvTemporal(**common, conv_kernel = tsconv_conv_kernel,
                              pool_window = tsconv_pool_window, pool_stride = tsconv_pool_stride)
    if eeg_encoder_type == 'LaBraM':
        if channel_names is None:
            raise ValueError('LaBraM requires the ordered EEG channel names')
        from module.eeg_encoder.labram import LaBraMEncoder
        return LaBraMEncoder(**common, channel_names = list(channel_names),
                             model_size = labram_model_size)
    raise ValueError(f'Unknown eeg_encoder_type: {eeg_encoder_type}')


def stage1_encoder_settings(stage1_train_config: dict, eeg_encoder_type: str,
                            selected_channels: list[str], all_channels: list[str],
                            high_image_dim: int, low_image_dim: int) -> dict:
    """Resolve and check the Stage-1 encoder settings needed to rebuild both branches.

    Returns a dict with ``high_dim`` / ``low_dim`` (encoder output widths) and
    ``encoder_kwargs`` for :func:`create_eeg_encoder`.
    Raises ``ValueError`` when the Stage-2 command disagrees with Stage 1.
    """
    stage1_type = stage1_train_config.get('eeg_encoder_type')
    if stage1_type is not None and stage1_type != eeg_encoder_type:
        raise ValueError(
            f'--eeg_encoder_type {eeg_encoder_type} does not match the Stage-1 '
            f'checkpoint ({stage1_type}).')

    stage1_channels = stage1_train_config.get('selected_channels')
    if stage1_channels is not None and list(stage1_channels) != list(selected_channels):
        raise ValueError(
            f'--selected_channels {list(selected_channels)} does not match the Stage-1 '
            f'checkpoint ({list(stage1_channels)}).')

    channel_names = list(selected_channels) if selected_channels else list(all_channels)
    encoder_kwargs = {
        'mlp_hidden_dim': stage1_train_config.get('mlp_hidden_dim', 1024),
        'channel_names': channel_names,
        'labram_model_size': stage1_train_config.get('labram_model_size', 'base'),
    }
    # Temporal-control settings (Appendix B.8); absent keys mean the original encoders.
    for key in TEMPORAL_CONTROL_KEYS:
        if key in stage1_train_config:
            encoder_kwargs[key] = stage1_train_config[key]
    # Optional EEGProject width overrides (train.py --high_eeg_width/--low_eeg_width).
    high_dim = stage1_train_config.get('high_eeg_width') or high_image_dim
    low_dim = stage1_train_config.get('low_eeg_width') or low_image_dim
    return {'high_dim': high_dim, 'low_dim': low_dim, 'encoder_kwargs': encoder_kwargs}
