# module/diffusion — TRACE Stage-2 diffusion baseline (ablation only).
# Self-contained DDPM prior + SDXL-unCLIP decoder (no dalle2_pytorch required).

from .clip_embedder import FrozenOpenCLIPImageEmbedder, CLIP_SEQ_DIM, CLIP_EMB_DIM
from .prior_network import EEGPriorNetwork, SinusoidalTimestepEmbedding
from .diffusion_prior import EEGDiffusionPrior, linear_beta_schedule, cosine_beta_schedule
from .eeg_diffusion import EEGDiffusion

__all__ = [
    "FrozenOpenCLIPImageEmbedder",
    "CLIP_SEQ_DIM",
    "CLIP_EMB_DIM",
    "EEGPriorNetwork",
    "SinusoidalTimestepEmbedding",
    "EEGDiffusionPrior",
    "linear_beta_schedule",
    "cosine_beta_schedule",
    "EEGDiffusion",
]
