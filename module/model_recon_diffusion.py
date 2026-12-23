"""
EEGDiffusionReconstruction:
Stage 2 diffusion-based image reconstruction model.
(For the "w/o VAR (Brain-HIVE/diffusion)" ablation ONLY; TRACE itself uses
module/model_recon.py.)

Architecture
------------
Two independent EEG branches (high-level and low-level) each have:
    encoder  ->  projector
[These are the pretrained stage 1 models]

The concatenated [high | low] embedding is projected via concat_proj into the
OpenCLIP ViT-bigG-14 token space (CLIP_EMB_DIM = 1664), then expanded by
brain_proj into a (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) token sequence.

The token sequence conditions an EEGDiffusionPrior (DDPM prior) that denoises
CLIP image embeddings.  At training time the prior MSE loss is the only loss.
At inference the predicted CLIP embedding is decoded to pixels by the frozen
SDXL-unCLIP pipeline. (similar to MindEYE2 implementation but without low-level
submodules.)

Design notes
------------
- The high+low embedding fusion mirrors the 'sos-high+low_atten-x_adaln-high+low'
  strategy from the VAR branch experiment a single concat_proj over [high | low].
  [This makes sure that the diffusion operates on both intel]
- CLIP image embeddings are pre-computed by FrozenOpenCLIPImageEmbedder and
  supplied to forward() at training time (not computed inside this class) to
  avoid loading the CLIP backbone on every worker.
- The unCLIP decoder (used only at inference) is the MindEyeV2 SDXL-unCLIP
  `DiffusionEngine` from the Stability-AI `sgm` package shipped in MindEyeV2's
  `generative_models` directory (external dependency; see docs/diffusion_baseline.md).
  Its location is given by the SGM_ROOT environment variable.  It is loaded
  lazily when generate() is first called.  It operates on the full (B, 256, 1664) ViT-bigG-14 token
  sequence — matching FrozenOpenCLIPImageEmbedder — so no embedding-dimension
  adapter is required.
- Checkpoint keys are stable across training runs.
"""

import os
import sys
from itertools import chain
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from module.diffusion import EEGDiffusion, EEGDiffusionPrior
from module.diffusion import EEGPriorNetwork, CLIP_SEQ_DIM, CLIP_EMB_DIM


# The sgm package comes from MindEyeV2's generative_models directory, which is
# not redistributed here. Point SGM_ROOT at that directory (the one containing
# the `sgm/` package); it is only needed by generate().
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SGM_ROOT = os.environ.get("SGM_ROOT")
if _SGM_ROOT and _SGM_ROOT not in sys.path:
    sys.path.insert(0, _SGM_ROOT)

# MindEyeV2 unCLIP config
_DEFAULT_UNCLIP_CONFIG = os.path.join(_REPO_ROOT, "configs", "diffusion", "unclip6.yaml")


class EEGDiffusionReconstruction(nn.Module):

    """
    Stage 2 diffusion-based image reconstruction model.

    Combines:
      1. Pre-trained high-level EEG encoder + projector (Stage-1 alignment, frozen).
      2. Pre-trained low-level  EEG encoder + projector (Stage-1 alignment, frozen).
      3. EEGDiffusion: concat_proj + brain_proj + EEGDiffusionPrior.
      4. (inference only) Frozen MindEyeV2 SDXL-unCLIP DiffusionEngine (vendored
         sgm) for pixel decoding.

    Args:
        high_encoder: instantiated high-level EEG encoder from Stage 1.
        high_projector: instantiated high-level projector from Stage 1.
        high_proj_out_dim: output dimension of high_projector.
        low_encoder: instantiated low-level EEG encoder from Stage 1.
        low_projector: instantiated low-level projector from Stage 1.
        low_proj_out_dim: output dimension of low_projector.
        prior_config: config dict for EEGPriorNetwork.  Recognised keys:
                      'dim', 'depth', 'num_heads', 'dim_head', 'ff_mult',
                      'num_tokens', 'dropout', 'causal', 'cond_drop_prob'.
        diffusion_config: config dict for EEGDiffusionPrior.  Recognised keys:
                          'timesteps', 'beta_schedule', 'cond_scale',
                          'brain_cond_drop_prob', 'image_cond_drop_prob'.
        freeze_high_encoder: freeze high encoder + projector (default True).
        freeze_low_encoder: freeze low  encoder + projector (default True).
        normalize_emb: L2-normalise high_emb and low_emb before fusion.
        mlp_hidden_dim: hidden dim of the brain_proj MLP blocks.
        mlp_n_blocks: number of MLP blocks in brain_proj.
        unclip_config_path: path to the MindEyeV2 unCLIP YAML config (used at inference).
        unclip_ckpt_path: path to the unCLIP DiffusionEngine checkpoint
                          (e.g. unclip6_epoch0_step110000.ckpt).  Required for generate().
        device: device string used for weight loading.
    """

    def __init__(
        self,
        high_encoder: nn.Module,
        high_projector: nn.Module,
        high_proj_out_dim: int,
        low_encoder: nn.Module,
        low_projector: nn.Module,
        low_proj_out_dim: int,
        prior_config: dict = None,
        diffusion_config: dict = None,
        freeze_high_encoder: bool = True,
        freeze_low_encoder: bool = True,
        normalize_emb: bool = True,
        mlp_hidden_dim: int = CLIP_EMB_DIM,
        mlp_n_blocks: int = 4,
        unclip_config_path: str = _DEFAULT_UNCLIP_CONFIG,
        unclip_ckpt_path: str = None,
        device: str = "cuda",
    ):
        super().__init__()

        self.device_str = device
        self.unclip_config_path = unclip_config_path
        self.unclip_ckpt_path = unclip_ckpt_path
        self._diffusion_engine = None   # loaded lazily on first generate() call
        self._vector_suffix = None      # cached unCLIP vector conditioning

        # ── build EEGPriorNetwork ────────────────────────────────────────────────
        if prior_config is None:
            prior_config = {}

        prior_network = EEGPriorNetwork(
            dim = prior_config.get("dim", CLIP_EMB_DIM),
            depth = prior_config.get("depth", 6),
            num_heads = prior_config.get("num_heads", 32),
            dim_head = prior_config.get("dim_head", 52),
            ff_mult = prior_config.get("ff_mult", 4),
            num_tokens = prior_config.get("num_tokens", CLIP_SEQ_DIM),
            dropout = prior_config.get("dropout", 0.0),
            causal = prior_config.get("causal", False),
            cond_drop_prob = prior_config.get("cond_drop_prob", 0.1),
        )

        # ── build EEGDiffusionPrior ──────────────────────────────────────────────
        if diffusion_config is None:
            diffusion_config = {}

        diffusion_prior = EEGDiffusionPrior(
            prior_network = prior_network,
            timesteps = diffusion_config.get("timesteps", 1000),
            beta_schedule = diffusion_config.get("beta_schedule", "linear"),
            cond_scale = diffusion_config.get("cond_scale", 7.5),
            brain_cond_drop_prob = diffusion_config.get("brain_cond_drop_prob", 0.1),
            image_cond_drop_prob = diffusion_config.get("image_cond_drop_prob", 0.1),
        )

        # ── wrap everything in EEGDiffusion ──────────────────────────────────────
        self.diffusion = EEGDiffusion(
            high_encoder = high_encoder,
            high_projector = high_projector,
            high_proj_out_dim = high_proj_out_dim,
            low_encoder = low_encoder,
            low_projector = low_projector,
            low_proj_out_dim = low_proj_out_dim,
            diffusion_prior = diffusion_prior,
            freeze_high_encoder = freeze_high_encoder,
            freeze_low_encoder = freeze_low_encoder,
            normalize_emb = normalize_emb,
            mlp_hidden_dim = mlp_hidden_dim,
            mlp_n_blocks = mlp_n_blocks,
        )

        print(
            f"[EEGDiffusionReconstruction] prior depth = {prior_config.get('depth', 6)}, "
            f"timesteps = {diffusion_config.get('timesteps', 1000)}, "
            f"beta_schedule = {diffusion_config.get('beta_schedule', 'linear')}"
        )

    # ── convenience attribute aliases for backwards compat with train_recon ──────
    # These let train_recon.py reference model.high_encoder etc. directly,
    # matching the same attribute access pattern as the old EEGVARReconstruction.

    @property
    def high_encoder(self):
        return self.diffusion.high_encoder

    @property
    def high_projector(self):
        return self.diffusion.high_projector

    @property
    def low_encoder(self):
        return self.diffusion.low_encoder

    @property
    def low_projector(self):
        return self.diffusion.low_projector

    # ── public API ───────────────────────────────────────────────────────────────

    def forward(
        self,
        eeg: torch.Tensor,
        clip_image_embed: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Training forward pass: compute diffusion prior loss.

        Args:
            eeg: (B, channels, time_points).
            clip_image_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) CLIP image tokens
                              from FrozenOpenCLIPImageEmbedder — pre-computed
                              outside this class (on the dataset worker or in the
                              training loop before calling forward).
            subject_id: optional subject ID for ATM-style encoders.

        Returns:
            loss: scalar prior MSE loss.
            pred_clip_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) predicted x_0.
        """

        return self.diffusion(eeg, clip_image_embed, subject_id)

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
            clip_image_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM) CLIP image tokens.
            subject_id: optional.

        Returns:
            loss: scalar MSE.
            pred_clip_embed: (B, CLIP_SEQ_DIM, CLIP_EMB_DIM).
        """

        return self.forward(eeg, clip_image_embed, subject_id)

    def _load_diffusion_engine(self, device: str) -> None:

        """
        Lazy-load the MindEyeV2 SDXL-unCLIP DiffusionEngine from the vendored
        sgm package.  Only called on the first generate() invocation.

        Builds the engine from the unCLIP YAML config, loads the trained
        unCLIP checkpoint, and pre-computes the fixed `vector_suffix`
        conditioning (original-size + crop-coords embeddings) used by every
        sample.

        Args:
            device: device string to move the engine onto.
        """

        if self._diffusion_engine is not None:
            return

        if self.unclip_ckpt_path is None or not os.path.isfile(self.unclip_ckpt_path):
            raise FileNotFoundError(
                "generate() needs the SDXL-unCLIP checkpoint.  Set unclip_ckpt_path "
                "to the MindEyeV2 'unclip6_epoch0_step110000.ckpt' file.  "
                f"Got: {self.unclip_ckpt_path!r}"
            )

        try:
            from omegaconf import OmegaConf
            from sgm.models.diffusion import DiffusionEngine
        except ImportError as exc:
            raise ImportError(
                "The sgm package and omegaconf are required for generate().  "
                "Set SGM_ROOT to MindEyeV2's generative_models directory and see "
                "docs/diffusion_baseline.md for the remaining dependencies."
            ) from exc

        print(f"[EEGDiffusionReconstruction] Loading unCLIP config: {self.unclip_config_path}")
        config = OmegaConf.load(self.unclip_config_path)
        config = OmegaConf.to_container(config, resolve = True)
        unclip_params = config["model"]["params"]

        # Build the DiffusionEngine from the config sub-blocks
        engine = DiffusionEngine(
            network_config = unclip_params["network_config"],
            denoiser_config = unclip_params["denoiser_config"],
            first_stage_config = unclip_params["first_stage_config"],
            conditioner_config = unclip_params["conditioner_config"],
            sampler_config = unclip_params["sampler_config"],
            scale_factor = unclip_params["scale_factor"],
            disable_first_stage_autocast = unclip_params["disable_first_stage_autocast"],
        )
        engine.eval().requires_grad_(False)
        engine.to(device)

        # Load the trained unCLIP weights
        print(f"[EEGDiffusionReconstruction] Loading unCLIP checkpoint: {self.unclip_ckpt_path}")
        ckpt = torch.load(self.unclip_ckpt_path, map_location = "cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        engine.load_state_dict(state_dict)

        # Stash offset-noise level and pre-compute the fixed vector conditioning.
        # The 'jpg' input is a placeholder (only its presence matters); the real
        # cross-attention conditioning comes from our predicted CLIP tokens.
        self._offset_noise_level = unclip_params["loss_fn_config"]["params"]["offset_noise_level"]

        batch = {
            "jpg": torch.randn(1, 3, 1, 1).to(device),                      # placeholder, unused
            "original_size_as_tuple": torch.ones(1, 2).to(device) * 768,    # 768x768 source size
            "crop_coords_top_left": torch.zeros(1, 2).to(device),           # no crop offset
        }
        with torch.no_grad():
            out = engine.conditioner(batch)
        self._vector_suffix = out["vector"].to(device)

        self._diffusion_engine = engine
        print(f"[EEGDiffusionReconstruction] unCLIP DiffusionEngine loaded "
              f"(vector_suffix: {tuple(self._vector_suffix.shape)}).")

    @torch.no_grad()
    def generate(
        self,
        eeg: torch.Tensor,
        subject_id: Optional[torch.Tensor] = None,
        cfg_scale: float = 5.0,
        num_inference_steps: Optional[int] = None,
        image_size: int = 256,
        g_seed: Optional[int] = None,
        # top_k / top_p kept as no-ops for API parity with old EEGVARReconstruction
        top_k: int = 0,
        top_p: float = 0.0,
    ) -> torch.Tensor:

        """
        Generate images from EEG via diffusion prior + SDXL-unCLIP decoding.

        Flow:
            EEG → brain_embed → EEGDiffusionPrior → pred_clip_embed (B, 256, 1664)
                → MindEyeV2 SDXL-unCLIP DiffusionEngine → pixel image

        The predicted CLIP token sequence is used directly as the unCLIP
        cross-attention conditioning (the 'crossattn' key), mirroring
        MindEyeV2's unclip_recon().

        Args:
            eeg: (B, channels, time_points).
            subject_id: optional subject ID for ATM-style encoders.
            cfg_scale: classifier-free guidance scale for the unCLIP sampler.
            num_inference_steps: sampler steps override (None = config default, 50).
            image_size: output image resolution (square).
            g_seed: optional random seed for reproducibility.
            top_k: unused (kept for API parity with EEGVARReconstruction).
            top_p: unused (kept for API parity with EEGVARReconstruction).

        Returns:
            images: (B, 3, image_size, image_size) float32 tensor in [0, 1].
        """

        from sgm.util import append_dims

        device = eeg.device
        device_str = str(device)
        self._load_diffusion_engine(device_str)

        engine = self._diffusion_engine
        vector_suffix = self._vector_suffix
        offset_noise_level = self._offset_noise_level

        # Optionally override the sampler step count and CFG scale
        if num_inference_steps is not None:
            engine.sampler.num_steps = num_inference_steps
        if hasattr(engine.sampler, "guider") and hasattr(engine.sampler.guider, "scale"):
            engine.sampler.guider.scale = cfg_scale

        # Run the diffusion prior reverse chain → predicted CLIP tokens
        prior_generator = None
        if g_seed is not None:
            prior_generator = torch.Generator(device = device).manual_seed(g_seed)
        pred_clip_embed = self.diffusion.predict_clip_embed(
            eeg,
            subject_id = subject_id,
            cond_scale = self.diffusion.prior.cond_scale,
            generator = prior_generator,
        )   # (B, CLIP_SEQ_DIM, CLIP_EMB_DIM)

        # Decode each predicted token sequence to a pixel image (batch-by-batch,
        # following MindEyeV2's per-sample unclip_recon for memory stability).
        batch_size = pred_clip_embed.shape[0]
        all_images = []

        for i in range(batch_size):
            if g_seed is not None:
                torch.manual_seed(g_seed + i)

            tokens = pred_clip_embed[i : i + 1]   # (1, 256, 1664)

            with torch.cuda.amp.autocast(dtype = torch.float16), engine.ema_scope():
                # Starting noise in latent space (4 x 96 x 96 for 768px unCLIP)
                z = torch.randn(1, 4, 96, 96, device = device)

                # Conditional / unconditional cross-attention conditioning.
                # uc uses random tokens, matching MindEyeV2's unclip_recon.
                c = {"crossattn": tokens, "vector": vector_suffix}
                uc = {"crossattn": torch.randn_like(tokens), "vector": vector_suffix}

                # Build the noised latent following the engine's discretization
                noise = torch.randn_like(z)
                sigmas = engine.sampler.discretization(engine.sampler.num_steps).to(device)
                sigma = sigmas[0]

                if offset_noise_level > 0.0:
                    noise = noise + offset_noise_level * append_dims(
                        torch.randn(z.shape[0], device = device), z.ndim
                    )
                noised_z = z + noise * append_dims(sigma, z.ndim)
                noised_z = noised_z / torch.sqrt(1.0 + sigmas[0] ** 2.0)

                def denoiser(x, sigma, c):
                    return engine.denoiser(engine.model, x, sigma, c)

                samples_z = engine.sampler(denoiser, noised_z, cond = c, uc = uc)
                samples_x = engine.decode_first_stage(samples_z)
                # MindEyeV2 rescaling: (x * 0.8 + 0.2) clamped to [0, 1]
                samples = torch.clamp(samples_x * 0.8 + 0.2, min = 0.0, max = 1.0)

            # Resize to the requested output resolution
            if samples.shape[-1] != image_size or samples.shape[-2] != image_size:
                samples = F.interpolate(
                    samples, size = (image_size, image_size),
                    mode = "bilinear", align_corners = False,
                )
            all_images.append(samples[0].float())

        return torch.stack(all_images, dim = 0).to(device)   # (B, 3, H, W) in [0, 1]



# ---------------------------------------------------------------------------
# Reconstruction (generation) smoke-test
#
# Run from the repository root with:
#     python -m module.model_recon_diffusion --unclip-ckpt /path/to/unclip6_epoch0_step110000.ckpt
#
# Without --unclip-ckpt, the test exercises the full path up to the diffusion
# prior reverse chain (the core of generation) and skips the pixel decode.
# With a checkpoint, it additionally runs the MindEyeV2 SDXL-unCLIP decoder
# and saves the generated images.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from module.eeg_encoder.model import EEGProject
    from module.projector import ProjectorLinear

    parser = argparse.ArgumentParser(description = "EEGDiffusionReconstruction generation smoke-test")
    parser.add_argument("--unclip-ckpt", type = str, default = None,
                        help = "path to MindEyeV2 unclip6 checkpoint; enables full pixel decode")
    parser.add_argument("--batch-size", type = int, default = 2)
    parser.add_argument("--device", type = str, default = "cuda" if torch.cuda.is_available() else "cpu")
    test_args = parser.parse_args()

    device = torch.device(test_args.device)

    # ── synthetic EEG / feature dimensions ───────────────────────────────────────
    batch_size = test_args.batch_size           # number of EEG trials in the batch
    channels_num = 63                            # EEG channel count
    eeg_sample_points = 250                      # time points per trial
    high_feature_dim = 768                       # Stage-1 high-level feature dim
    low_feature_dim = 1024                       # Stage-1 low-level feature dim
    proj_out_dim = 512                           # projector output dim (high == low)

    print(f"[test] device = {device}, batch_size = {batch_size}")

    # ── build EEG encoders + projectors (random-initialised stand-ins) ───────────
    high_encoder = EEGProject(feature_dim = high_feature_dim,
                              eeg_sample_points = eeg_sample_points,
                              channels_num = channels_num)
    low_encoder = EEGProject(feature_dim = low_feature_dim,
                             eeg_sample_points = eeg_sample_points,
                             channels_num = channels_num)
    high_projector = ProjectorLinear(high_feature_dim, proj_out_dim)
    low_projector = ProjectorLinear(low_feature_dim, proj_out_dim)

    # ── build the reconstruction model ───────────────────────────────────────────
    # Use a shallow prior and few diffusion steps to keep the smoke-test fast.
    model = EEGDiffusionReconstruction(
        high_encoder = high_encoder,
        high_projector = high_projector,
        high_proj_out_dim = proj_out_dim,
        low_encoder = low_encoder,
        low_projector = low_projector,
        low_proj_out_dim = proj_out_dim,
        prior_config = {"depth": 2},             # shallow denoiser for speed
        diffusion_config = {"timesteps": 50},    # few steps for speed
        freeze_high_encoder = True,
        freeze_low_encoder = True,
        normalize_emb = True,
        mlp_n_blocks = 2,
        unclip_ckpt_path = test_args.unclip_ckpt,
        device = str(device),
    ).to(device)
    model.eval()

    # ── synthetic inputs ─────────────────────────────────────────────────────────
    eeg = torch.randn(batch_size, channels_num, eeg_sample_points, device = device)
    clip_image_embed = torch.randn(batch_size, CLIP_SEQ_DIM, CLIP_EMB_DIM, device = device)

    # ── 1) training forward pass (loss + predicted x_0) ──────────────────────────
    loss, pred = model(eeg, clip_image_embed)
    assert pred.shape == (batch_size, CLIP_SEQ_DIM, CLIP_EMB_DIM), \
        f"unexpected pred shape {tuple(pred.shape)}"
    print(f"[test] forward pass OK  -> loss = {loss.item():.6f}, "
          f"pred_clip_embed = {tuple(pred.shape)}")

    # ── 2) diffusion prior reverse chain (the core of generation) ────────────────
    with torch.no_grad():
        pred_clip_embed = model.diffusion.predict_clip_embed(
            eeg,
            subject_id = None,
            cond_scale = 7.5,
        )
    assert pred_clip_embed.shape == (batch_size, CLIP_SEQ_DIM, CLIP_EMB_DIM), \
        f"unexpected pred_clip_embed shape {tuple(pred_clip_embed.shape)}"
    print(f"[test] prior reverse chain OK  -> pred_clip_embed = {tuple(pred_clip_embed.shape)}")

    # ── 3) full generation (requires the unCLIP checkpoint) ──────────────────────
    if test_args.unclip_ckpt is not None:
        print("[test] running full generate() with SDXL-unCLIP decode ...")
        with torch.no_grad():
            images = model.generate(
                eeg = eeg,
                cfg_scale = 5.0,
                num_inference_steps = 50,        # paper A.14
                image_size = 256,
                g_seed = 42,
            )
        assert images.shape == (batch_size, 3, 256, 256), \
            f"unexpected image shape {tuple(images.shape)}"
        assert images.min() >= 0.0 and images.max() <= 1.0, \
            "generated images must lie in [0, 1]"
        print(f"[test] generate() OK  -> images = {tuple(images.shape)}, "
              f"range = [{images.min():.3f}, {images.max():.3f}]")

        # save images
        import torchvision.utils
        torchvision.utils.save_image(
            images,
            "test_recon_images.png",
            nrow = batch_size,
        )
        print("[test] generated images saved to test_recon_images.png")
    else:
        print("[test] skipping SDXL decode (pass --unclip-ckpt to enable)")

    print("[test] reconstruction smoke-test passed.")
