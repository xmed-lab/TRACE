# Causal transformer denoiser for the EEG diffusion prior.
# Predicts x_0 (the clean CLIP image embedding) from the noisy embedding,
# diffusion timestep, and the brain (EEG) conditioning token sequence.
#
# Architecture mirrors the PriorNetwork in MindEyeV2 but is implemented
# from scratch without any dalle2_pytorch dependency.
#
# Reference:
#   MedARC-AI/MindEyeV2 — PriorNetwork / FlaggedCausalTransformer in models.py

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .clip_embedder import CLIP_SEQ_DIM, CLIP_EMB_DIM


# ── sinusoidal timestep embedding ───────────────────────────────────────────────

class SinusoidalTimestepEmbedding(nn.Module):

    """
    Maps a scalar diffusion timestep t ∈ [0, T] to a fixed sinusoidal embedding
    of dimension `dim`, followed by a two-layer MLP projection.

    This is the continuous-time variant — no learned embedding table — which
    generalises to any number of diffusion steps at inference time.
    """

    def __init__(self, dim: int, mlp_dim: int = None):

        """
        Args:
            dim: output dimension of the sinusoidal features (before MLP).
            mlp_dim: hidden and output dimension of the MLP projection; defaults
                     to `dim` if not specified.
        """

        super().__init__()

        if mlp_dim is None:
            mlp_dim = dim

        # Projection MLP that maps the raw sin/cos features to `mlp_dim`
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.SiLU(),
            nn.Linear(mlp_dim, mlp_dim),
        )
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:

        """
        Args:
            t: (B,) float tensor of timestep values.

        Returns:
            emb: (B, mlp_dim) timestep embeddings.
        """

        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device = t.device, dtype = t.dtype) / half
        )
        # outer product → (B, half)
        args = t[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim = -1)
        return self.mlp(emb)


# ── multi-head self-attention (causal-optional) ─────────────────────────────────

class AttentionBlock(nn.Module):

    """
    Pre-norm multi-head attention block with optional causal masking and
    relative position bias (additive, shared across heads).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        causal: bool = True,
    ):

        """
        Args:
            dim: model dimension.
            num_heads: number of attention heads.
            dim_head: dimension per head; total head dim = num_heads * dim_head.
            dropout: dropout on attention weights.
            causal: if True, apply causal (lower-triangular) masking.
        """

        super().__init__()

        self.num_heads = num_heads
        self.dim_head = dim_head
        self.causal = causal
        inner_dim = num_heads * dim_head
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )
        # Learned relative positional bias (scalar per (query-pos, key-pos) pair,
        # shared across heads — cheap but effective at generalising to different
        # sequence lengths than seen during training)
        self.rel_pos_bias = nn.Embedding(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        """
        Args:
            x: (B, T, dim) input token sequence.

        Returns:
            out: (B, T, dim) same shape as input.
        """

        B, T, _ = x.shape
        x_norm = self.norm(x)

        qkv = self.to_qkv(x_norm).chunk(3, dim = -1)
        q, k, v = (t.view(B, T, self.num_heads, self.dim_head).transpose(1, 2)
                   for t in qkv)   # (B, H, T, d)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale   # (B, H, T, T)

        # Additive relative position bias (distance clamped to 511)
        positions = torch.arange(T, device = x.device)
        dist = (positions[None, :] - positions[:, None]).abs().clamp(max = 511)   # (T, T)
        attn = attn + self.rel_pos_bias(dist).squeeze(-1)   # broadcast over B, H

        if self.causal:
            mask = torch.triu(torch.ones(T, T, device = x.device, dtype = torch.bool), diagonal = 1)
            attn = attn.masked_fill(mask, float("-inf"))

        attn = F.softmax(attn, dim = -1)
        out = torch.matmul(attn, v)   # (B, H, T, d)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)   # (B, T, inner_dim)
        return x + self.to_out(out)


# ── feed-forward block ──────────────────────────────────────────────────────────

class FeedForwardBlock(nn.Module):

    """Pre-norm feed-forward block with GELU activation."""

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):

        """
        Args:
            dim: model dimension.
            mult: hidden-layer expansion multiplier.
            dropout: dropout applied after the activation.
        """

        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        """
        Args:
            x: (B, T, dim).

        Returns:
            out: (B, T, dim).
        """

        return x + self.net(x)


# ── full prior network ──────────────────────────────────────────────────────────

class EEGPriorNetwork(nn.Module):

    """
    Causal transformer that denoises CLIP image embeddings conditioned on
    EEG brain embeddings.

    Token sequence fed to the transformer (positions 0 … T+1):
        [ brain_embed (num_tokens) | time_embed (1) | noisy_image_embed (num_tokens) ]

    The network predicts x_0 (the clean CLIP image embedding) directly,
    reading off the last `num_tokens` positions of the transformer output.

    Classifier-free guidance is implemented via learned null embeddings for
    both the brain and image token slots.  During training each slot is
    independently zeroed-out with probability `cond_drop_prob`.

    Reference:
        MedARC-AI/MindEyeV2 — PriorNetwork in models.py
    """

    def __init__(
        self,
        dim: int = CLIP_EMB_DIM,
        depth: int = 6,
        num_heads: int = 32,
        dim_head: int = 52,
        ff_mult: int = 4,
        num_tokens: int = CLIP_SEQ_DIM,
        dropout: float = 0.0,
        causal: bool = False,
        cond_drop_prob: float = 0.1,
    ):

        """
        Args:
            dim: model dimension (= CLIP_EMB_DIM = 1664 for ViT-bigG-14).
            depth: number of transformer layers.
            num_heads: number of attention heads.
            dim_head: head dimension; num_heads * dim_head need not equal dim.
            ff_mult: feed-forward hidden multiplier.
            num_tokens: number of CLIP token positions (= CLIP_SEQ_DIM = 256).
            dropout: dropout applied in attention and feed-forward.
            causal: whether to use a causal attention mask (False follows MindEyeV2).
            cond_drop_prob: probability of dropping each conditioning slot during
                            training for classifier-free guidance.
        """

        super().__init__()

        self.dim = dim
        self.num_tokens = num_tokens
        self.cond_drop_prob = cond_drop_prob

        # Timestep embedding — continuous sinusoidal → MLP
        self.time_embed = SinusoidalTimestepEmbedding(dim = dim, mlp_dim = dim)

        # Transformer blocks
        self.layers = nn.ModuleList([
            nn.ModuleList([
                AttentionBlock(
                    dim = dim,
                    num_heads = num_heads,
                    dim_head = dim_head,
                    dropout = dropout,
                    causal = causal,
                ),
                FeedForwardBlock(dim = dim, mult = ff_mult, dropout = dropout),
            ])
            for _ in range(depth)
        ])

        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, dim, bias = False)

        # Learned null embeddings for classifier-free guidance dropout
        self.null_brain_embed = nn.Parameter(torch.randn(num_tokens, dim) * dim ** -0.5)
        self.null_image_embed = nn.Parameter(torch.randn(num_tokens, dim) * dim ** -0.5)

        # Positional bias for the image-prediction token slot
        scale = dim ** -0.5
        self.pos_bias = nn.Parameter(torch.randn(num_tokens, dim) * scale)

    def forward(
        self,
        noisy_image_embed: torch.Tensor,
        timesteps: torch.Tensor,
        brain_embed: torch.Tensor,
        brain_cond_drop_prob: float = 0.0,
        image_cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:

        """
        Args:
            noisy_image_embed: (B, num_tokens, dim) noisy CLIP image tokens at
                               diffusion step `t`.
            timesteps: (B,) integer or float diffusion timestep values.
            brain_embed: (B, num_tokens, dim) EEG-derived CLIP-space tokens.
            brain_cond_drop_prob: probability of replacing brain_embed with the
                                  learned null embedding (CFG; used at training time).
            image_cond_drop_prob: probability of replacing noisy_image_embed with
                                  the learned null embedding.

        Returns:
            pred_x0: (B, num_tokens, dim) predicted clean CLIP image embedding.
        """

        B = noisy_image_embed.shape[0]
        device = noisy_image_embed.device

        # ── CFG conditioning dropout ────────────────────────────────────────────
        if brain_cond_drop_prob > 0.0:
            keep_mask = (torch.rand(B, device = device) > brain_cond_drop_prob)
            keep_mask = keep_mask[:, None, None]   # (B, 1, 1)
            null = self.null_brain_embed[None].expand(B, -1, -1)
            brain_embed = torch.where(keep_mask, brain_embed, null)

        if image_cond_drop_prob > 0.0:
            keep_mask = (torch.rand(B, device = device) > image_cond_drop_prob)
            keep_mask = keep_mask[:, None, None]
            null = self.null_image_embed[None].expand(B, -1, -1)
            noisy_image_embed = torch.where(keep_mask, noisy_image_embed, null)

        # Add position bias to image token slot (helps predict sequence position)
        noisy_image_embed = noisy_image_embed + self.pos_bias[None]

        # ── build token sequence ────────────────────────────────────────────────
        time_emb = self.time_embed(timesteps.float())   # (B, dim)
        time_token = time_emb[:, None, :]               # (B, 1, dim)

        tokens = torch.cat([brain_embed, time_token, noisy_image_embed], dim = 1)
        # shape: (B, 2*num_tokens + 1, dim)

        # ── transformer forward ─────────────────────────────────────────────────
        for attn, ff in self.layers:
            tokens = attn(tokens)
            tokens = ff(tokens)

        tokens = self.norm_out(tokens)

        # Read the last `num_tokens` positions → predicted x_0
        pred_x0 = self.proj_out(tokens[:, -self.num_tokens:, :])   # (B, num_tokens, dim)
        return pred_x0
