# EEGDiffusion: wrapper that combines the EEG projector with EEGDiffusionPrior
# and the SDXL-unCLIP generation engine for end-to-end EEG-to-image inference.
#
# Flow
# ----
#   EEG  ──[high_encoder]──[high_projector]──┐
#                                             ├──[concat_proj]──[brain_proj]──► brain_embed (B, 256, 1664)
#   EEG  ──[low_encoder] ──[low_projector] ──┘
#
#   brain_embed  ──[EEGDiffusionPrior]──► pred_clip_embed (B, 256, 1664)
#   pred_clip_embed  ──[SDXL-unCLIP DiffusionEngine]──► image (B, 3, H, W)
#
# The high-level and low-level EEG embeddings are concatenated along the
# feature dimension and projected to the CLIP token space, mirroring the
# 'sos-high+low_atten-x_adaln-high+low' fusion strategy from the VAR branch.
#
# References
# ----------
#   MedARC-AI/MindEyeV2 — unclip_recon in utils.py
#   MedARC-AI/MindEyeV2 — generative_models/configs/unclip6.yaml + DiffusionEngine

from itertools import chain
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clip_embedder import CLIP_SEQ_DIM, CLIP_EMB_DIM
from .diffusion_prior import EEGDiffusionPrior


# ── EEGDiffusion ────────────────────────────────────────────────────────────────

class EEGDiffusion(nn.Module):

    """
    Stage-2 diffusion-based image reconstruction module.

    Combines:
      1. Pre-trained high-level EEG encoder + projector (frozen Stage-1 alignment).
      2. Pre-trained low-level  EEG encoder + projector (frozen Stage-1 alignment).
      3. concat_proj: fuses concatenated [high ‖ low] embedding → CLIP_EMB_DIM.
      4. brain_proj: sequence of MLP blocks that maps the fused (B, CLIP_EMB_DIM)
                     vector to (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) token sequence.
      5. EEGDiffusionPrior: Gaussian diffusion prior that denoises CLIP image
                            token embeddings conditioned on the brain token sequence.
      6. (inference only) SDXL-unCLIP DiffusionEngine: decodes predicted CLIP
                            embeddings to pixel images.

    The EEG encoders and Stage-1 projectors are frozen by default.  Only
    concat_proj, brain_proj, and the EEGDiffusionPrior are trained.

    Args:
        high_encoder: instantiated high-level EEG encoder from Stage 1.
        high_projector: instantiated high-level projector from Stage 1.
        high_proj_out_dim: output dimension of high_projector.
        low_encoder: instantiated low-level EEG encoder from Stage 1.
        low_projector: instantiated low-level projector from Stage 1.
        low_proj_out_dim: output dimension of low_projector.
        diffusion_prior: EEGDiffusionPrior instance (prior + denoiser network).
        freeze_high_encoder: freeze high encoder + projector (default True).
        freeze_low_encoder: freeze low  encoder + projector (default True).
        normalize_emb: L2-normalise high_emb and low_emb before concatenation.
        mlp_hidden_dim: hidden dimension of brain_proj MLP blocks.
        mlp_n_blocks: number of MLP blocks in brain_proj.
    """

    def __init__(
        self,
        high_encoder: nn.Module,
        high_projector: nn.Module,
        high_proj_out_dim: int,
        low_encoder: nn.Module,
        low_projector: nn.Module,
        low_proj_out_dim: int,
        diffusion_prior: EEGDiffusionPrior,
        freeze_high_encoder: bool = True,
        freeze_low_encoder: bool = True,
        normalize_emb: bool = True,
        mlp_hidden_dim: int = CLIP_EMB_DIM,
        mlp_n_blocks: int = 4,
    ):

        """
        Args:
            high_encoder: instantiated high-level EEG encoder from Stage 1.
            high_projector: instantiated high-level projector from Stage 1.
            high_proj_out_dim: output dimension of high_projector.
            low_encoder: instantiated low-level EEG encoder from Stage 1.
            low_projector: instantiated low-level projector from Stage 1.
            low_proj_out_dim: output dimension of low_projector.
            diffusion_prior: EEGDiffusionPrior instance (prior + denoiser network).
            freeze_high_encoder: freeze high encoder + projector (default True).
            freeze_low_encoder: freeze low  encoder + projector (default True).
            normalize_emb: L2-normalise high_emb and low_emb before concatenation.
            mlp_hidden_dim: hidden dimension of brain_proj MLP blocks.
            mlp_n_blocks: number of MLP blocks in brain_proj.
        """

        super().__init__()

        self.normalize_emb = normalize_emb

        # ── high-level branch ───────────────────────────────────────────────────
        self.high_encoder = high_encoder
        self.high_projector = high_projector

        if freeze_high_encoder:
            for p in chain(self.high_encoder.parameters(), self.high_projector.parameters()):
                p.requires_grad = False
            print("High-level EEG encoder + projector: frozen")
        else:
            print("High-level EEG encoder + projector: trainable")

        # ── low-level branch ────────────────────────────────────────────────────
        self.low_encoder = low_encoder
        self.low_projector = low_projector

        if freeze_low_encoder:
            for p in chain(self.low_encoder.parameters(), self.low_projector.parameters()):
                p.requires_grad = False
            print("Low-level EEG encoder + projector: frozen")
        else:
            print("Low-level EEG encoder + projector: trainable")

        # ── concat_proj: [high ‖ low] → CLIP_EMB_DIM ────────────────────────────
        # Mirrors the 'sos-high+low_atten-x_adaln-high+low' fusion strategy.
        self.concat_proj = nn.Linear(high_proj_out_dim + low_proj_out_dim, CLIP_EMB_DIM)

        # ── brain_proj: (B, CLIP_EMB_DIM) → (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) ────
        # MLP Mixer-inspired blocks that expand the fused embedding into a
        # full CLIP token sequence matching the prior's expected input shape.
        self.brain_proj = self._build_brain_proj(CLIP_EMB_DIM, mlp_hidden_dim, mlp_n_blocks)

        # ── diffusion prior ─────────────────────────────────────────────────────
        self.prior = diffusion_prior

        print(
            f"[EEGDiffusion] concat_proj: ({high_proj_out_dim} + {low_proj_out_dim}) → {CLIP_EMB_DIM}, "
            f"brain_proj: {CLIP_EMB_DIM} → ({CLIP_SEQ_DIM}, {CLIP_EMB_DIM}), "
            f"mlp_blocks = {mlp_n_blocks}"
        )

    # ── helpers ─────────────────────────────────────────────────────────────────

    def _build_brain_proj(self, in_dim: int, hidden_dim: int, n_blocks: int) -> nn.Module:

        """
        Build the brain projection network.

        Projects a (B, in_dim) fused EEG vector to (B, CLIP_SEQ_DIM, in_dim)
        token sequence via a linear expansion followed by n_blocks of residual
        MLP layers, matching the MindEyeV2 backbone structure.

        Args:
            in_dim: input feature dimension (= CLIP_EMB_DIM).
            hidden_dim: hidden layer width in each MLP block.
            n_blocks: number of residual MLP blocks.

        Returns:
            nn.Sequential module that maps (B, in_dim) → (B, CLIP_SEQ_DIM, in_dim).
        """

        class _BrainProjNet(nn.Module):
            def __init__(self, in_dim, hidden_dim, n_blocks):
                super().__init__()
                out_tokens = CLIP_SEQ_DIM
                self.token_dim = in_dim
                self.out_tokens = out_tokens

                # Learned position-like token seeds: (CLIP_SEQ_DIM, in_dim).
                # Each token slot is initialised independently and conditioned on
                # the fused EEG embedding via a small cross-projection — this is
                # O(CLIP_SEQ_DIM * in_dim) parameters instead of the
                # O(CLIP_SEQ_DIM * in_dim^2) cost of a full Linear expansion.
                self.token_seeds = nn.Parameter(
                    torch.randn(out_tokens, in_dim) * in_dim ** -0.5
                )
                # Project EEG context to each token slot (broadcast addition)
                self.context_proj = nn.Linear(in_dim, in_dim)

                # Residual MLP blocks (token-wise)
                self.blocks = nn.ModuleList([
                    nn.Sequential(
                        nn.LayerNorm(in_dim),
                        nn.Linear(in_dim, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(0.1),
                        nn.Linear(hidden_dim, in_dim),
                    )
                    for _ in range(n_blocks)
                ])
                self.norm_out = nn.LayerNorm(in_dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x: (B, in_dim)
                # Broadcast token seeds across batch and add EEG context
                ctx = self.context_proj(x)                          # (B, in_dim)
                tokens = self.token_seeds.unsqueeze(0) + ctx.unsqueeze(1)  # (B, CLIP_SEQ_DIM, in_dim)
                for block in self.blocks:
                    tokens = tokens + block(tokens)
                return self.norm_out(tokens)   # (B, CLIP_SEQ_DIM, in_dim)

        return _BrainProjNet(in_dim, hidden_dim, n_blocks)

    # ── EEG encoding ────────────────────────────────────────────────────────────

    def _encode_high(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        """
        Run high-level EEG encoder → projector → optional L2 normalisation.

        Args:
            eeg: (B, channels, time_points).
            subject_id: optional subject ID for ATM-style encoders.

        Returns:
            feat: (B, high_proj_out_dim).
        """

        feat = self.high_encoder(eeg, subject_id) if subject_id is not None else self.high_encoder(eeg)
        feat = self.high_projector(feat)
        if self.normalize_emb:
            feat = F.normalize(feat, dim = -1)
        return feat

    def _encode_low(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        """
        Run low-level EEG encoder → projector → optional L2 normalisation.

        Args:
            eeg: (B, channels, time_points).
            subject_id: optional subject ID for ATM-style encoders.

        Returns:
            feat: (B, low_proj_out_dim).
        """

        feat = self.low_encoder(eeg, subject_id) if subject_id is not None else self.low_encoder(eeg)
        feat = self.low_projector(feat)
        if self.normalize_emb:
            feat = F.normalize(feat, dim = -1)
        return feat

    def _encode_brain(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        """
        Full EEG → brain token sequence:
            high_encode ‖ low_encode → concat_proj → brain_proj

        Args:
            eeg: (B, channels, time_points).
            subject_id: optional.

        Returns:
            brain_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM).
        """

        high_feat = self._encode_high(eeg, subject_id)   # (B, high_proj_out_dim)
        low_feat  = self._encode_low(eeg, subject_id)    # (B, low_proj_out_dim)
        fused = self.concat_proj(torch.cat([high_feat, low_feat], dim = -1))  # (B, CLIP_EMB_DIM)
        return self.brain_proj(fused)   # (B, CLIP_SEQ_DIM, CLIP_EMB_DIM)

    # ── public API ───────────────────────────────────────────────────────────────

    def forward(
        self,
        eeg: torch.Tensor,
        clip_image_embed: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Training forward pass: compute prior loss.

        Args:
            eeg: (B, channels, time_points).
            clip_image_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) ground-truth CLIP
                              image token embeddings from FrozenOpenCLIPImageEmbedder.
            subject_id: optional subject ID for ATM-style encoders.

        Returns:
            loss: scalar prior MSE loss.
            pred_clip_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) predicted x_0.
        """

        brain_embed = self._encode_brain(eeg, subject_id)
        loss, pred_clip_embed = self.prior.compute_loss(clip_image_embed, brain_embed)
        return loss, pred_clip_embed

    def compute_loss(
        self,
        eeg: torch.Tensor,
        clip_image_embed: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Alias for forward(); kept for API consistency with the trainer.

        Args:
            eeg: (B, channels, time_points).
            clip_image_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) ground-truth CLIP tokens.
            subject_id: optional.

        Returns:
            loss: scalar MSE.
            pred_clip_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM).
        """

        return self.forward(eeg, clip_image_embed, subject_id)

    @torch.no_grad()
    def predict_clip_embed(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
        cond_scale: Optional[float] = None,
        timesteps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:

        """
        Run the full diffusion prior reverse chain to produce predicted CLIP
        image token embeddings from EEG.  Used during inference before calling
        the SDXL-unCLIP engine.

        Args:
            eeg: (B, channels, time_points).
            subject_id: optional.
            cond_scale: CFG scale override (defaults to prior's cond_scale).
            timesteps: reverse-chain length override.
            generator: optional torch.Generator for reproducibility.

        Returns:
            clip_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) predicted CLIP tokens.
        """

        brain_embed = self._encode_brain(eeg, subject_id)
        return self.prior.generate_clip_embed(
            brain_embed,
            cond_scale = cond_scale,
            timesteps = timesteps,
            generator = generator,
        )
