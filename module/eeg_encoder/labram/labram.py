"""
LaBraM EEG encoder
The is ported from https://github.com/935963004/LaBraM
"""

import math
from functools import partial
from collections import OrderedDict
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from einops import rearrange


# -----------------------------------------------------------------------------
# Standard 10-20 / 10-10 electrode names (128 positions). ``get_input_chans``
# maps a dataset's channel names to indices into the pretrained position
# embedding (which has 128 + 1 rows: 128 electrodes + 1 cls token). Verbatim
# from LaBraM ``utils.py`` so the pretrained spatial embedding lines up exactly.
# -----------------------------------------------------------------------------
standard_1020 = [
    'FP1', 'FPZ', 'FP2',
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2',
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2',
    'CFC1', 'CFC2', 'CFC3', 'CFC4', 'CFC5', 'CFC6', 'CFC7', 'CFC8',
    'CCP1', 'CCP2', 'CCP3', 'CCP4', 'CCP5', 'CCP6', 'CCP7', 'CCP8',
    'T1', 'T2', 'FTT9h', 'TTP7h', 'TPP9h', 'FTT10h', 'TPP8h', 'TPP10h',
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
]


def get_input_chans(ch_names):
    """Map a list of EEG channel names to LaBraM position-embedding indices.

    Prepends ``0`` for the cls token, then maps each (upper-cased) channel name
    to ``standard_1020.index(name) + 1`` (the ``+1`` leaves row 0 for the cls
    token). The returned list has length ``len(ch_names) + 1`` and indexes into
    the model's ``pos_embed`` of shape ``[1, 128 + 1, embed_dim]``.

    Args:
        ch_names: dataset channel names, e.g. ``['Pz', 'PO7', 'Oz', ...]``.

    Returns:
        list[int]: ``[0, idx_0 + 1, idx_1 + 1, ...]``.
    """
    input_chans = [0]  # row 0 is reserved for the cls token
    for ch_name in ch_names:
        input_chans.append(standard_1020.index(ch_name.upper()) + 1)
    return input_chans


# -----------------------------------------------------------------------------
# Building blocks (timm-free port of LaBraM ``modeling_finetune.py``)
# -----------------------------------------------------------------------------
def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Stochastic-depth drop path (per-sample), re-implemented without timm."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    # work for any number of dims, not just 2D conv-nets
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Drop paths (stochastic depth) per sample, applied in the residual path."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self) -> str:
        return 'p={}'.format(self.drop_prob)


class Mlp(nn.Module):
    """Transformer feed-forward block."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        # NOTE: dropout after fc1 is intentionally omitted (matches the original
        # BERT-style LaBraM implementation).
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with optional QK-LayerNorm (LaBraM variant).

    Absolute-position-embedding only: the relative-position-bias path from the
    original implementation is dropped because it is unused by this integration.
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=None,
                 qk_scale=None, attn_drop=0., proj_drop=0., attn_head_dim=None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        if attn_head_dim is not None:
            head_dim = attn_head_dim
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Single fused QKV projection without bias; q/v biases (if enabled) are
        # kept as separate parameters and concatenated at run time, exactly as in
        # LaBraM so the pretrained weight names match.
        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        if qk_norm is not None:
            self.q_norm = qk_norm(head_dim)
            self.k_norm = qk_norm(head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            # k has no bias term; concatenate [q_bias, 0, v_bias]
            qkv_bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias)
            )
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each [B, num_heads, N, head_dim]

        if self.q_norm is not None:
            q = self.q_norm(q).type_as(v)
        if self.k_norm is not None:
            k = self.k_norm(k).type_as(v)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """Pre-norm transformer block with LayerScale (``gamma_1`` / ``gamma_2``)."""

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_norm=None,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., init_values=None,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, attn_head_dim=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm,
            qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # LayerScale: learnable per-channel residual gains (LaBraM uses init_values > 0).
        if init_values is not None and init_values > 0:
            self.gamma_1 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
            self.gamma_2 = nn.Parameter(init_values * torch.ones((dim)), requires_grad=True)
        else:
            self.gamma_1, self.gamma_2 = None, None

    def forward(self, x):
        if self.gamma_1 is None:
            x = x + self.drop_path(self.attn(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.gamma_1 * self.attn(self.norm1(x)))
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class TemporalConv(nn.Module):
    """EEG-to-patch temporal embedding (the LaBraM patch embedder).

    Consumes ``[B, num_electrodes, num_patches, patch_size]`` and produces one
    ``embed_dim``-dimensional token per (electrode, patch) pair. The three 1D
    temporal convolutions (stride-8 then two stride-1) collapse the 200-sample
    patch into ``embed_dim = out_chans * 25`` features.
    """

    def __init__(self, in_chans=1, out_chans=8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans, out_chans, kernel_size=(1, 15), stride=(1, 8), padding=(0, 7))
        self.gelu1 = nn.GELU()
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.gelu2 = nn.GELU()
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)
        self.gelu3 = nn.GELU()

    def forward(self, x, **kwargs):
        # [B, N, A, T] -> flatten electrode & patch dims into the token axis
        x = rearrange(x, 'B N A T -> B (N A) T')
        B, NA, T = x.shape
        x = x.unsqueeze(1)  # add the conv "channel" dim -> [B, 1, NA, T]
        x = self.gelu1(self.norm1(self.conv1(x)))
        x = self.gelu2(self.norm2(self.conv2(x)))
        x = self.gelu3(self.norm3(self.conv3(x)))
        # [B, C_out, NA, T'] -> [B, NA, T' * C_out] (= embed_dim)
        x = rearrange(x, 'B C NA T -> B NA (T C)')
        return x


class NeuralTransformer(nn.Module):
    """LaBraM transformer backbone (timm-free port).

    Expects input ``[B, num_electrodes, num_patches, patch_size]``. With
    ``use_mean_pooling = True`` the default ``forward`` returns
    ``head(fc_norm(patch_tokens.mean(1)))`` of shape ``[B, num_classes]``.
    """

    def __init__(self, patch_size=200, in_chans=1, out_chans=8, num_classes=1000,
                 embed_dim=200, depth=12, num_heads=10, mlp_ratio=4., qkv_bias=False,
                 qk_norm=None, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, init_values=None,
                 use_abs_pos_emb=True, use_mean_pooling=True, init_scale=0.001, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size

        # in_chans == 1 -> raw EEG, use the TemporalConv patch embedder.
        self.patch_embed = TemporalConv(out_chans=out_chans)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # Spatial (electrode) position embedding: 128 standard positions + 1 cls.
        if use_abs_pos_emb:
            self.pos_embed = nn.Parameter(torch.zeros(1, 128 + 1, embed_dim), requires_grad=True)
        else:
            self.pos_embed = None
        # Temporal (patch) position embedding: up to 16 patches.
        self.time_embed = nn.Parameter(torch.zeros(1, 16, embed_dim), requires_grad=True)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                qk_norm=qk_norm, qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], norm_layer=norm_layer, init_values=init_values)
            for i in range(depth)])

        # With mean pooling, the final norm is applied after pooling (fc_norm).
        self.norm = nn.Identity() if use_mean_pooling else norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.time_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        if isinstance(self.head, nn.Linear):
            trunc_normal_(self.head.weight, std=.02)
        self.apply(self._init_weights)
        self.fix_init_weight()

        if isinstance(self.head, nn.Linear):
            self.head.weight.data.mul_(init_scale)
            self.head.bias.data.mul_(init_scale)

    def fix_init_weight(self):
        """Rescale residual-branch weights by ``1/sqrt(2 * layer_id)`` (BEiT trick)."""
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'time_embed'}

    def forward_features(self, x, input_chans=None, return_patch_tokens=False,
                         return_all_tokens=False, **kwargs):
        batch_size, n, a, t = x.shape
        input_time_window = a if t == self.patch_size else t
        x = self.patch_embed(x)  # [B, n * a, embed_dim]

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add spatial position embedding (per electrode), selected by input_chans.
        if self.pos_embed is not None:
            pos_embed_used = self.pos_embed[:, input_chans] if input_chans is not None else self.pos_embed
            # expand the per-electrode embedding across the patch (time) axis
            pos_embed = pos_embed_used[:, 1:, :].unsqueeze(2).expand(
                batch_size, -1, input_time_window, -1).flatten(1, 2)
            pos_embed = torch.cat(
                (pos_embed_used[:, 0:1, :].expand(batch_size, -1, -1), pos_embed), dim=1)
            x = x + pos_embed
        # Add temporal position embedding (per patch), excluding the cls token.
        if self.time_embed is not None:
            nc = n if t == self.patch_size else a
            time_embed = self.time_embed[:, 0:input_time_window, :].unsqueeze(1).expand(
                batch_size, nc, -1, -1).flatten(1, 2)
            x[:, 1:, :] += time_embed

        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        if self.fc_norm is not None:
            if return_all_tokens:
                return self.fc_norm(x)
            t = x[:, 1:, :]
            if return_patch_tokens:
                return self.fc_norm(t)
            # default: mean-pool over patch tokens (cls excluded), then norm
            return self.fc_norm(t.mean(1))
        else:
            if return_all_tokens:
                return x
            elif return_patch_tokens:
                return x[:, 1:]
            return x[:, 0]

    def forward(self, x, input_chans=None, return_patch_tokens=False,
                return_all_tokens=False, **kwargs):
        """Args:
            x: ``[B, num_electrodes, num_patches, patch_size]``.
            input_chans: position-embedding indices from :func:`get_input_chans`.
        Returns:
            ``[B, num_classes]`` (the head output).
        """
        x = self.forward_features(
            x, input_chans=input_chans, return_patch_tokens=return_patch_tokens,
            return_all_tokens=return_all_tokens, **kwargs)
        x = self.head(x)
        return x


# -----------------------------------------------------------------------------
# Model-size presets (config matches the official ``labram_*_patch200_200``).
# -----------------------------------------------------------------------------
LABRAM_CONFIGS = {
    'base':  dict(embed_dim=200, depth=12, num_heads=10, out_chans=8),
    'large': dict(embed_dim=400, depth=24, num_heads=16, out_chans=16),
    'huge':  dict(embed_dim=800, depth=48, num_heads=16, out_chans=32),
}


def _strip_pretrained_state_dict(checkpoint, target_state_dict):
    """Extract and clean a LaBraM pretrained state dict so it can be loaded.

    The released checkpoints store weights under the ``model`` (or ``module``)
    key with every tensor prefixed ``student.`` (the EMA student of the
    pretraining tokenizer). This:

    * unwraps the ``model`` / ``module`` sub-dict,
    * strips the ``student.`` prefix,
    * drops ``head.*`` if its shape differs (our head dim = ``feature_dim``),
    * drops any ``relative_position_index`` buffers (unused here).

    Every transferable backbone key and tensor shape must match before loading.
    The recognized official masked-pretraining format also has a new mean-pool
    fc_norm in fine-tuning: preserve its initialization and report it explicitly.
    Only the explicit head tensors may otherwise be missing or replaced.
    Unknown containers, prefixes, keys, and ambiguous normalized keys fail.
    Returns the validated ``OrderedDict`` ready for loading with a new head.
    """
    if not isinstance(checkpoint, Mapping):
        raise ValueError("LaBraM pretrained checkpoint must be a state-dict mapping or model/module container")
    if 'model' in checkpoint and 'module' in checkpoint:
        raise ValueError("LaBraM pretrained checkpoint has ambiguous model and module containers")
    checkpoint_model = None
    for model_key in ('model', 'module'):
        if model_key in checkpoint:
            checkpoint_model = checkpoint[model_key]
            print(f"[LaBraM] Loading state_dict by model_key = '{model_key}'")
            break
    if checkpoint_model is None:
        checkpoint_model = checkpoint
    if not isinstance(checkpoint_model, Mapping):
        raise ValueError("LaBraM model/module container must contain a state-dict mapping")

    # Official masked-pretraining checkpoints contain both student.lm_head and
    # outer contrastive heads. They are distinct pretraining-only modules, not
    # colliding backbone tensors. Keep an exact allowlist, never ignore arbitrary
    # unknown keys or missing transformer/patch/positional weights.
    pretrain_signature = {'student.mask_token', 'student.norm.weight',
                          'student.norm.bias', 'student.lm_head.weight',
                          'student.lm_head.bias'}
    official_pretraining = pretrain_signature.issubset(checkpoint_model)
    ignored = set()
    if official_pretraining:
        ignored = pretrain_signature | {'logit_scale', 'lm_head.weight', 'lm_head.bias',
                                       'projection_head.0.weight', 'projection_head.0.bias'}
        for suffix in ('weight', 'bias'):
            source = checkpoint_model[f'student.norm.{suffix}']
            target = target_state_dict.get(f'fc_norm.{suffix}')
            if target is None or not torch.is_tensor(source) or source.shape != target.shape:
                raise ValueError('LaBraM official pretraining norm does not match fine-tuning dimension')
    new_dict = OrderedDict()
    ignored_present = []
    for key, value in checkpoint_model.items():
        if not isinstance(key, str):
            raise ValueError("LaBraM pretrained state-dict keys must be strings")
        if key in ignored:
            if not torch.is_tensor(value):
                raise ValueError(f"LaBraM pretrained value must be a tensor: {key}")
            ignored_present.append(key)
            continue
        if key.startswith('student.'):
            key = key[len('student.'):]
        if key in new_dict:
            raise ValueError(f"LaBraM pretrained checkpoint has duplicate normalized key: {key}")
        new_dict[key] = value
    initialized_keys = []
    if official_pretraining:
        for key in ('fc_norm.weight', 'fc_norm.bias'):
            if key not in new_dict:
                # Do not relabel pretraining norm as post-pooling norm: these
                # operate at different positions. Preserve original fine-tune
                # initialization, as in the existing TRACE implementation.
                new_dict[key] = target_state_dict[key]
                initialized_keys.append(key)
    new_dict.initialized_keys = initialized_keys
    new_dict.ignored_pretraining_keys = sorted(ignored_present)
    checkpoint_model = new_dict

    for key, value in checkpoint_model.items():
        if key.rsplit('.', 1)[-1] != 'relative_position_index' and not torch.is_tensor(value):
            raise ValueError(f"LaBraM pretrained value must be a tensor: {key}")

    # Drop the pretrained classification head if its shape no longer matches
    # (our head projects to feature_dim, not the pretraining num_classes).
    for k in ('head.weight', 'head.bias'):
        if k in checkpoint_model and k in target_state_dict \
                and checkpoint_model[k].shape != target_state_dict[k].shape:
            print(f"[LaBraM] Removing key '{k}' (shape mismatch) from pretrained checkpoint")
            del checkpoint_model[k]

    for key in list(checkpoint_model.keys()):
        if key.rsplit('.', 1)[-1] == 'relative_position_index':
            checkpoint_model.pop(key)

    required = set(target_state_dict) - {'head.weight', 'head.bias'}
    missing = sorted(required - set(checkpoint_model))
    if missing:
        raise ValueError(f"LaBraM pretrained checkpoint is missing backbone keys: {missing}")
    unexpected = sorted(set(checkpoint_model) - set(target_state_dict))
    if unexpected:
        raise ValueError(f"LaBraM pretrained checkpoint has unexpected keys: {unexpected}")
    mismatched = {
        key: (getattr(checkpoint_model[key], 'shape', None), target_state_dict[key].shape)
        for key in sorted(required)
        if getattr(checkpoint_model[key], 'shape', None) != target_state_dict[key].shape
    }
    if mismatched:
        raise ValueError(f"LaBraM pretrained backbone shape mismatch (checkpoint, expected): {mismatched}")

    return checkpoint_model


class LaBraMEncoder(nn.Module):
    """LaBraM EEG encoder with the our stage 1 encoder interface.

    Construction mirrors the other encoders — ``(feature_dim, eeg_sample_points,
    channels_num, ...)`` — and the forward takes a single EEG tensor
    ``[B, channels_num, eeg_sample_points]`` and returns ``[B, feature_dim]``.

    The encoder internally resamples the time axis to a whole number of
    ``patch_size``-sample patches (250 Hz, 250 samples -> 200 Hz, 200 samples =
    1 patch) and builds the ``input_chans`` index from ``channel_names`` so the
    pretrained spatial position embedding is used correctly.

    Args:
        feature_dim: output embedding dim (= LaBraM head ``num_classes``). Must
            match the image-feature dim consumed by the projector.
        eeg_sample_points: number of time samples per EEG window from the
            dataloader (e.g. 250).
        channels_num: number of EEG channels from the dataloader.
        channel_names: ordered channel names matching the channel axis of the
            input tensor (e.g. ``selected_channels`` or ``info['ch_names']``).
            Required to build ``input_chans``; if ``None``, the spatial position
            embedding is applied without electrode selection (not recommended).
        model_size: one of ``'base'`` / ``'large'`` / ``'huge'``.
        input_sfreq: sampling rate of the incoming EEG (Hz). Default 250.
        patch_sfreq: LaBraM's native sampling rate (Hz). Default 200.
        patch_size: samples per temporal patch at ``patch_sfreq``. Default 200.
        drop_path_rate / init_values / qkv_bias / use_abs_pos_emb: forwarded to
            :class:`NeuralTransformer` (defaults match the ``avde`` integration).
    """

    def __init__(self, feature_dim=1024, eeg_sample_points=250, channels_num=63,
                 channel_names=None, model_size='base', input_sfreq=250.0,
                 patch_sfreq=200.0, patch_size=200, drop_rate=0.0,
                 drop_path_rate=0.1, attn_drop_rate=0.0, init_values=0.1,
                 qkv_bias=False, use_abs_pos_emb=True, use_mean_pooling=True,
                 init_scale=0.001):
        super().__init__()
        if model_size not in LABRAM_CONFIGS:
            raise ValueError(f"Unknown LaBraM model_size '{model_size}', "
                             f"expected one of {list(LABRAM_CONFIGS)}.")
        cfg = LABRAM_CONFIGS[model_size]

        self.feature_dim = feature_dim
        self.channels_num = channels_num
        self.channel_names = list(channel_names) if channel_names is not None else None
        self.patch_size = patch_size

        # --- Decide the resampled time length (a whole multiple of patch_size) ---
        # Convert the window length to LaBraM's sampling rate, then round to the
        # nearest non-zero number of patches. For 250 Hz / 250 samples this gives
        # 200 samples = exactly 1 patch.
        resampled_len = round(eeg_sample_points * patch_sfreq / input_sfreq)
        self.num_patches = max(1, round(resampled_len / patch_size))
        self.target_time_len = self.num_patches * patch_size
        if self.num_patches > 16:
            # time_embed only has 16 slots in the pretrained model.
            raise ValueError(
                f"LaBraM supports at most 16 temporal patches, but the configured "
                f"window resolves to {self.num_patches}. Reduce the EEG window.")

        # --- Pre-compute input_chans buffer (non-persistent: rebuilt from
        # channel_names on construction, so it is excluded from state_dict and
        # never causes load_state_dict mismatches across stages). ---
        if self.channel_names is not None:
            if len(self.channel_names) != channels_num:
                raise ValueError(
                    f"channel_names length ({len(self.channel_names)}) does not match "
                    f"channels_num ({channels_num}).")
            input_chans = torch.tensor(get_input_chans(self.channel_names), dtype=torch.long)
        else:
            input_chans = None
        self.register_buffer('input_chans', input_chans, persistent=False)

        # --- The LaBraM backbone; head dim = feature_dim ---
        self.backbone = NeuralTransformer(
            patch_size=patch_size,
            in_chans=1,
            out_chans=cfg['out_chans'],
            num_classes=feature_dim,
            embed_dim=cfg['embed_dim'],
            depth=cfg['depth'],
            num_heads=cfg['num_heads'],
            mlp_ratio=4.,
            qkv_bias=qkv_bias,
            qk_norm=partial(nn.LayerNorm, eps=1e-6),
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            init_values=init_values,
            use_abs_pos_emb=use_abs_pos_emb,
            use_mean_pooling=use_mean_pooling,
            init_scale=init_scale,
        )

    def load_pretrained(self, ckpt_path, map_location='cpu'):
        """Validate and load official LaBraM pretrained backbone weights.

        Call this once after construction, before Stage-1 alignment training.
        All backbone keys and shapes are checked before model weights change.
        The classifier head and the recognized pretraining-to-mean-pooling
        fc_norm transition retain their fine-tuning initialization. Pretraining
        auxiliary heads are discarded and logged. All transferable backbone
        weights are mandatory, including every transformer and patch tensor.

        Args:
            ckpt_path: path to the pretrained checkpoint, e.g.
                ``data/pretrain_weights/labram-base.pth``.
        """
        checkpoint = torch.load(ckpt_path, map_location=map_location,
                                weights_only = False)
        target_state = self.backbone.state_dict()
        cleaned = _strip_pretrained_state_dict(checkpoint, target_state)
        self.pretrained_loading_report = {
            'initialized_keys': list(cleaned.initialized_keys),
            'ignored_pretraining_keys': list(cleaned.ignored_pretraining_keys),
            'transferable_backbone_keys': len(set(target_state) - {'head.weight', 'head.bias'} - set(cleaned.initialized_keys)),
            'transferable_backbone_coverage': 1.0,
        }
        missing, unexpected = self.backbone.load_state_dict(cleaned, strict=False)
        invalid_missing = sorted(set(missing) - {'head.weight', 'head.bias'})
        if invalid_missing or unexpected:
            raise RuntimeError(
                f"LaBraM loading violated the validated backbone contract: "
                f"missing={invalid_missing}, unexpected={unexpected}"
            )
        print(f"[LaBraM] Loaded pretrained weights from '{ckpt_path}'")
        if cleaned.initialized_keys:
            print(f"[LaBraM] Newly initialized mean-pool norm: {cleaned.initialized_keys}")
        if cleaned.ignored_pretraining_keys:
            print(f"[LaBraM] Ignored pretraining-only keys: {cleaned.ignored_pretraining_keys}")
        if missing:
            print(f"[LaBraM]   missing keys ({len(missing)}): {missing}")
        if unexpected:
            print(f"[LaBraM]   unexpected keys ({len(unexpected)}): {unexpected}")
        return missing, unexpected

    def forward(self, x):
        """Args:
            x: EEG tensor ``[B, channels_num, eeg_sample_points]``.
        Returns:
            ``[B, feature_dim]`` embedding.
        """
        B, C, T = x.shape

        # Resample the time axis to a whole number of patches at LaBraM's rate.
        if T != self.target_time_len:
            x = F.interpolate(x, size=self.target_time_len, mode='linear', align_corners=False)

        # [B, C, target_time_len] -> [B, C, num_patches, patch_size]
        x = x.reshape(B, C, self.num_patches, self.patch_size)

        # input_chans is a registered buffer -> already on the right device.
        input_chans = self.input_chans if self.input_chans is not None else None
        out = self.backbone(x, input_chans=input_chans)
        return out


if __name__ == "__main__":
    # Smoke test: 17 posterior channels, 250 samples @ 250 Hz, 1024-dim output.
    posterior = ['P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
                 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']
    model = LaBraMEncoder(feature_dim=1024, eeg_sample_points=250,
                          channels_num=len(posterior), channel_names=posterior,
                          model_size='base')
    dummy = torch.randn(8, len(posterior), 250)
    out = model(dummy)
    print("output shape:", out.shape)  # expected: [8, 1024]
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"parameters: {n_params:.2f}M")
