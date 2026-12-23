# OpenCLIP ViT-bigG-14 image embedder for the diffusion-baseline prior.
# Produces 256 × 1664 token embeddings matching the MindEyeV2 / SDXL-unCLIP
# target space (arch = "ViT-bigG-14", pretrained = "laion2b_s39b_b160k").
#
# Reference:
#   MedARC-AI/MindEyeV2 — FrozenOpenCLIPImageEmbedder in generative_models/sgm

import torch
import torch.nn as nn
import open_clip


# ── constants ──────────────────────────────────────────────────────────────────

CLIP_SEQ_DIM = 256   # number of token positions returned by ViT-bigG-14
CLIP_EMB_DIM = 1664  # per-token feature dimension of ViT-bigG-14


# ── module ─────────────────────────────────────────────────────────────────────

class FrozenOpenCLIPImageEmbedder(nn.Module):

    """
    Frozen OpenCLIP ViT-bigG-14 image encoder that returns patch-level token
    embeddings (not the pooled CLS embedding) in the shape expected by the
    SDXL-unCLIP cross-attention conditioning.

    Output shape: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) = (B, 256, 1664).

    NOTE: weights are frozen; this module is never trained.
    """

    def __init__(
        self,
        arch: str = "ViT-bigG-14",
        pretrained: str = "laion2b_s39b_b160k",
        cache_dir: str = None,
        device: str = "cuda",
    ):

        """
        Args:
            arch: OpenCLIP model architecture name.
            pretrained: OpenCLIP pretrained weight tag.
            cache_dir: optional local cache directory for model weights.
            device: device string for weight initialisation.
        """

        super().__init__()

        # Create model; open_clip returns (model, _, preprocess)
        create_kwargs = {}
        if cache_dir is not None:
            create_kwargs["cache_dir"] = cache_dir

        model, _, _ = open_clip.create_model_and_transforms(
            arch,
            pretrained = pretrained,
            **create_kwargs,
        )

        # Keep only the visual encoder
        self.visual = model.visual
        self.visual.output_tokens = True   # enable patch-token output path

        # Freeze all weights
        for p in self.parameters():
            p.requires_grad = False

        print(
            f"[FrozenOpenCLIPImageEmbedder] {arch} ({pretrained}) loaded and frozen. "
            f"Token shape: ({CLIP_SEQ_DIM}, {CLIP_EMB_DIM})"
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        """
        Args:
            x: preprocessed image tensor (B, 3, H, W) in the range expected by
               open_clip (normalised by its own preprocess transform, roughly
               mean=[0.48, 0.46, 0.41], std=[0.27, 0.26, 0.28]).

        Returns:
            tokens: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) float32 patch embeddings.
        """

        _, tokens = self.visual(x)  # (B, seq, dim)
        return tokens.float()


if __name__ == "__main__":

    import torch

    # Minimal smoke-test: forward shape check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = FrozenOpenCLIPImageEmbedder(device = device).to(device)

    # Fake a batch of already-normalised images
    dummy = torch.randn(2, 3, 224, 224, device = device)
    out = embedder(dummy)
    assert out.shape == (2, CLIP_SEQ_DIM, CLIP_EMB_DIM), f"unexpected shape {out.shape}"
    print("FrozenOpenCLIPImageEmbedder smoke-test passed:", out.shape)
