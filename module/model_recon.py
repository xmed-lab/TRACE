"""
TRACE (full) reconstruction network
"""

import math
from itertools import chain
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from module.var.vqvae import VQVAE
from module.var.var_eeg import VAREEG

# Import available experiment modes
# (for default init only)
from module.var.var_eeg import VALID_VAR_EEG_EXPERIMENT_MODES

# fixed dimension passed to VAREEG
# dimension after high/low_to_var projector
VAR_EMBED_DIM = 1024


class EEGVARReconstruction(nn.Module):
    """
    Stage 2 VAR-based image reconstruction model.

    Args:
        high_encoder: instantiated high-level EEG encoder from Stage 1.
        high_projector: instantiated high-level projector from Stage 1.
        high_proj_out_dim: output dimension of high_projector.
        low_encoder: instantiated low-level EEG encoder from Stage 1.
        low_projector: instantiated low-level projector from Stage 1.
        low_proj_out_dim: output dimension of low_projector.
        vae_ckpt_path: path to pretrained VQVAE checkpoint.
        var_ckpt_path: path to pretrained VAR checkpoint.
        var_config: VAR configuration dict — must contain 'patch_nums', 'depth',
                    'embed_dim', 'num_heads', 'vocab_size', 'z_channels', 'ch'.
                    Experiment-mode config is passed separately via the
                    explicit keyword args below.
        experiment_mode: VAREEG experiment mode string.
        cross_attn_num_heads: cross-attention head count (ignored by baseline mode).
        low_dropout: dropout on low_emb before use.
        high_dropout: dropout on high_emb before use.
        cross_attn_drop: attention-weight dropout inside cross-attention.
        use_cross_guidance_per_scale: per-scale list of booleans; None = all True.
        freeze_high_encoder: freeze high encoder + projector (default True).
        freeze_low_encoder: freeze low  encoder + projector (default True).
        normalize_emb: L2-normalise both high_emb and low_emb after the to_var_proj
                       steps.  Applied once here in model_recon, not inside VAREEG.
        device: device string.
    """

    def __init__(
        self,
        high_encoder: nn.Module,
        high_projector: nn.Module,
        high_proj_out_dim: int,
        low_encoder: nn.Module,
        low_projector: nn.Module,
        low_proj_out_dim: int,
        vae_ckpt_path: str,
        var_ckpt_path: str,
        var_config: dict,
        experiment_mode: str = VALID_VAR_EEG_EXPERIMENT_MODES[0],
        cross_attn_num_heads: int = 4,
        low_dropout: float = 0.0,
        high_dropout: float = 0.0,
        cross_attn_drop: float = 0.0,
        use_cross_guidance_per_scale: Optional[List[bool]] = None,
        freeze_high_encoder: bool = True,
        freeze_low_encoder: bool = True,
        normalize_emb: bool = True,
        device: str = 'cuda',
    ):
        super().__init__()
        self.device_str = device
        self.normalize_emb = normalize_emb

        # ---- high-level branch ----
        self.high_encoder = high_encoder
        self.high_projector = high_projector
        self.high_to_var_proj = (
            nn.Linear(high_proj_out_dim, VAR_EMBED_DIM)
            if high_proj_out_dim != VAR_EMBED_DIM
            else nn.Identity()
        )
        # freeze encoder if specified
        if freeze_high_encoder:
            for p in chain(self.high_encoder.parameters(), self.high_projector.parameters()):
                p.requires_grad = False
            print('High-level EEG encoder + projector: frozen')
        else:
            print('High-level EEG encoder + projector: trainable')

        # ---- low-level branch ----
        self.low_encoder = low_encoder
        self.low_projector = low_projector
        self.low_to_var_proj = (
            nn.Linear(low_proj_out_dim, VAR_EMBED_DIM)
            if low_proj_out_dim != VAR_EMBED_DIM
            else nn.Identity()
        )
        # freeze encoder if specified
        if freeze_low_encoder:
            for p in chain(self.low_encoder.parameters(), self.low_projector.parameters()):
                p.requires_grad = False
            print('Low-level EEG encoder + projector: frozen')
        else:
            print('Low-level EEG encoder + projector: trainable')

        # ---- frozen VQVAE ----
        print(f'Loading VQVAE from {vae_ckpt_path}')
        self.vae = VQVAE(
            vocab_size = var_config['vocab_size'],
            z_channels = var_config['z_channels'],
            ch = var_config['ch'],
            test_mode = True,
            share_quant_resi = 4,
            v_patch_nums = var_config['patch_nums'],
        )
        vae_state = torch.load(vae_ckpt_path, map_location = device)
        self.vae.load_state_dict(vae_state, strict = True)
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        print('VQVAE loaded and frozen')

        # ---- trainable VAR ----
        print(f'Loading VAR from {var_ckpt_path}')
        self.var = VAREEG(
            vae_local = self.vae,
            depth = var_config['depth'],
            embed_dim = var_config['embed_dim'],
            num_heads = var_config['num_heads'],
            mlp_ratio = var_config.get('mlp_ratio', 4.0),
            drop_rate = var_config.get('drop_rate', 0.0),
            attn_drop_rate = var_config.get('attn_drop_rate', 0.0),
            drop_path_rate = var_config.get('drop_path_rate', 0.0),
            norm_eps = var_config.get('norm_eps', 1e-6),
            shared_aln = var_config.get('shared_aln', False),
            cond_drop_rate = var_config.get('cond_drop_rate', 0.1),
            attn_l2_norm = var_config.get('attn_l2_norm', False),
            patch_nums = var_config['patch_nums'],
            flash_if_available = var_config.get('flash_if_available', True),
            fused_if_available = var_config.get('fused_if_available', True),
            high_emb_dim = VAR_EMBED_DIM,
            low_emb_dim = VAR_EMBED_DIM,
            experiment_mode = experiment_mode,
            cross_attn_num_heads = cross_attn_num_heads,
            low_dropout = low_dropout,
            high_dropout = high_dropout,
            cross_attn_drop = cross_attn_drop,
            use_cross_guidance_per_scale = use_cross_guidance_per_scale,
            # normalization is applied in model_recon before tensors reach VAREEG
        )
        var_state = torch.load(var_ckpt_path, map_location = device)
        # Load with strict=False to allow missing keys (e.g., class_emb if not used)
        self.var.load_state_dict(var_state, strict = False)
        print('VAR loaded (trainable)')

        # ---- per-scale loss weighting ----
        patch_nums = var_config['patch_nums']
        L = sum(pn ** 2 for pn in patch_nums)
        self.register_buffer('loss_weight', torch.ones(1, L) / L)
        print(f'Per-scale loss weight initialised (L={L})')

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_high(self, eeg: torch.Tensor, subject_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Run high-level encoder → projector → high_to_var_proj → optional L2 norm.
        """

        if subject_id is not None:
            feat = self.high_encoder(eeg, subject_id)
        else:
            feat = self.high_encoder(eeg)
        feat = self.high_projector(feat)
        high_emb = self.high_to_var_proj(feat)   # (B, VAR_EMBED_DIM)
        if self.normalize_emb:
            high_emb = F.normalize(high_emb, dim = -1)
        return high_emb

    def _encode_low(self, eeg: torch.Tensor, subject_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Run low-level encoder → projector → low_to_var_proj → optional L2 norm.
        """
        
        if subject_id is not None:
            feat = self.low_encoder(eeg, subject_id)
        else:
            feat = self.low_encoder(eeg)
        feat = self.low_projector(feat)
        low_emb = self.low_to_var_proj(feat)   # (B, VAR_EMBED_DIM)
        if self.normalize_emb:
            low_emb = F.normalize(low_emb, dim = -1)
        return low_emb

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_high_level_feature(self, eeg: torch.Tensor) -> torch.Tensor:
        """
        Return the high-level Stage-1 feature (encoder → projector), matching the DB EEG side.
        """
        feat = self.high_encoder(eeg)
        return self.high_projector(feat)

    def forward(
        self,
        eeg: torch.Tensor,
        images: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
        identity: Optional[List[Tuple]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass for training (teacher forcing).

        Args:
            eeg: (B, channels, time_points)
            images: ground-truth images (B, 3, 256, 256) in [-1, 1]
            subject_id: optional subject ID tensor for ATM-style encoders
            identity: optional list of per-sample trial-identity tuples
                      (subject_id, object_index, image_index, repetition_index, split)
                      from EEGImageReconDataset

        Returns:
            logits_BLV: (B, L, vocab_size)
            gt_idx_Bl: list of per-scale ground-truth token index tensors
        """

        # Encode EEG to get high_emb and low_emb,
        # both (B, VAR_EMBED_DIM)
        high_emb = self._encode_high(eeg, subject_id)
        low_emb = self._encode_low(eeg, subject_id)

        # Tokenize images with frozen VQVAE
        with torch.no_grad():
            gt_idx_Bl = self.vae.img_to_idxBl(images)
            x_BLCv = self.vae.quantize.idxBl_to_var_input(gt_idx_Bl)

        # VAR teacher-forcing forward
        logits_BLV = self.var(x_BLCv, high_emb, low_emb, identity = identity)
        return logits_BLV, gt_idx_Bl

    def compute_loss(
        self,
        logits_BLV: torch.Tensor,
        gt_idx_Bl: List[torch.Tensor],
        label_smoothing: float = 0.1,
    ) -> torch.Tensor:
        """
        Per-scale weighted cross-entropy loss.
        
        Args:
            logits_BLV: VAR logits (B, L, vocab_size)
            gt_idx_Bl: Ground truth token indices (list of tensors)
            label_smoothing: Label smoothing factor

        Returns:
            loss: Scalar loss value
        """
        B, L, V = logits_BLV.shape
        gt_BL = torch.cat(gt_idx_Bl, dim = 1) # (B, L)
        # Compute per-token loss (reduction='none')
        loss_BL = F.cross_entropy(
            logits_BLV.view(-1, V),
            gt_BL.view(-1),
            label_smoothing = label_smoothing,
            reduction = 'none',
        ).view(B, L)  # (B, L)
        # Apply per-scale weighting (uniform: 1/L per token)
        # This ensures each scale contributes equally to the gradient
        return loss_BL.mul(self.loss_weight).sum(dim = -1).mean()

    def compute_per_scale_metrics(
        self,
        logits_BLV: torch.Tensor,
        gt_idx_Bl: List[torch.Tensor],
        label_smoothing: float = 0.0,
    ) -> Tuple[List[float], List[float]]:
        """
        Compute loss and accuracy for each scale separately.

        Args:
            logits_BLV: VAR logits (B, L, vocab_size)
            gt_idx_Bl: Ground truth token indices (list of tensors)
            label_smoothing: Label smoothing factor

        Returns:
            per_scale_losses: List of scalars (loss per scale)
            per_scale_accs: List of scalars (accuracy per scale)
        """
        B, L, V = logits_BLV.shape
        gt_BL = torch.cat(gt_idx_Bl, dim = 1)  # (B, L)
        # Compute per-token loss
        loss_BL = F.cross_entropy(
            logits_BLV.view(-1, V),
            gt_BL.view(-1),
            label_smoothing = label_smoothing,
            reduction = 'none',
        ).view(B, L)

        # Compute per-token accuracy
        pred_BL = torch.argmax(logits_BLV, dim = -1) # (B, L)
        correct_BL = (pred_BL == gt_BL).float()      # (B, L)

        # Extract per-scale metrics using pre-computed boundaries from VAR
        per_scale_losses, per_scale_accs = [], []
        for begin, end in self.var.begin_ends:
            per_scale_losses.append(loss_BL[:, begin:end].mean().item())
            per_scale_accs.append(correct_BL[:, begin:end].mean().item())
        return per_scale_losses, per_scale_accs

    def compute_topk_accuracy(
        self,
        logits_BLV: torch.Tensor,
        gt_idx_Bl: List[torch.Tensor],
        k: int = 5,
    ) -> float:
        """
        Compute top-k accuracy (whether correct token is in top-k predictions).

        Args:
            logits_BLV: VAR logits (B, L, vocab_size)
            gt_idx_Bl: Ground truth token indices
            k: Top-k value

        Returns:
            topk_acc: Top-k accuracy as float
        """
        B, L, V = logits_BLV.shape
        gt_BL = torch.cat(gt_idx_Bl, dim = 1)  # (B, L)
        topk_preds = torch.topk(logits_BLV, k = k, dim = -1).indices
        correct = (topk_preds == gt_BL.unsqueeze(-1)).any(dim = -1).float()
        return correct.mean().item()

    def compute_perplexity(
        self,
        logits_BLV: torch.Tensor,
        gt_idx_Bl: List[torch.Tensor],
    ) -> float:
        """Perplexity = exp(cross_entropy). Lower is better."""
        return torch.exp(self.compute_loss(logits_BLV, gt_idx_Bl, label_smoothing = 0.0)).item()

    def compute_prediction_entropy(
        self,
        logits_BLV: torch.Tensor,
    ) -> float:
        """
        Compute normalized prediction entropy (range [0, 1]).
        Near 0: model is confident. Near 1: model is uncertain (random guessing).
        """
        V = logits_BLV.size(-1)
        probs = F.softmax(logits_BLV, dim = -1)  # (B, L, V)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim = -1)
        return entropy.mean().item() / math.log(V)

    @torch.no_grad()
    def generate(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.5,
        top_k: int = 900,
        top_p: float = 0.95,
        g_seed: Optional[int] = None,
        identity: Optional[List[Tuple]] = None,
    ) -> torch.Tensor:
        """
        Autoregressive image generation with classifier-free guidance.

        Args:
            eeg: (B, channels, time_points)
            subject_id: optional subject ID for ATM encoders
            cfg_scale: CFG scale
            top_k / top_p: sampling parameters
            g_seed: optional random seed
            identity: optional list of per-sample trial-identity tuples
                      (subject_id, object_index, image_index, repetition_index, split)
                      from EEGImageReconDataset

        Returns:
            images (B, 3, 256, 256) in [0, 1]
        """
        self.eval()
        # Get EEG embeddings
        high_emb = self._encode_high(eeg, subject_id)
        low_emb = self._encode_low(eeg, subject_id)
        # Autoregressive generation with CFG
        return self.var.autoregressive_infer_cfg(
            B = eeg.shape[0],
            high_emb = high_emb,
            low_emb = low_emb,
            cfg = cfg_scale,
            top_k = top_k,
            top_p = top_p,
            g_seed = g_seed,
            identity = identity,
        ) # (B, 3, 256, 256) in [0, 1]
