# Gaussian diffusion prior for EEG-to-CLIP-image-embedding prediction.
# Implements a DDPM-style forward/reverse process that maps EEG brain embeddings
# to the SDXL-unCLIP CLIP image embedding space (ViT-bigG-14, 256 × 1664).
#
# The prior is trained to denoise CLIP image embeddings conditioned on EEG
# embeddings.  At inference it runs the full reverse chain to produce a
# predicted CLIP image embedding, which is then decoded to a pixel image by
# the frozen SDXL-unCLIP diffusion engine.
#
# Design notes
# ------------
# - Predict x_0 directly (predict_x0 = True) following MindEyeV2.
# - Linear beta schedule matching DDPM / MindEyeV2.
# - Classifier-free guidance: at inference the network is called twice
#   (conditioned and unconditioned) and the outputs are linearly combined.
# - No external diffusion library is required.
#
# Reference:
#   MedARC-AI/MindEyeV2 — BrainDiffusionPrior in models.py

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prior_network import EEGPriorNetwork
from .clip_embedder import CLIP_SEQ_DIM, CLIP_EMB_DIM


# ── noise schedule helpers ──────────────────────────────────────────────────────

def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:

    """
    Linear beta schedule from Ho et al. (DDPM, 2020).

    Args:
        timesteps: total number of diffusion steps T.
        beta_start: smallest noise variance.
        beta_end: largest noise variance.

    Returns:
        betas: (T,) noise schedule tensor.
    """

    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 8e-3) -> torch.Tensor:

    """
    Cosine beta schedule from Nichol & Dhariwal (Improved DDPM, 2021).

    Args:
        timesteps: total diffusion steps T.
        s: small offset to prevent betas near zero.

    Returns:
        betas: (T,) noise schedule tensor, clipped to [0, 0.9999].
    """

    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(max = 0.9999)


# ── diffusion prior ─────────────────────────────────────────────────────────────

class EEGDiffusionPrior(nn.Module):

    """
    Gaussian diffusion prior that maps EEG embeddings to CLIP image embeddings.

    Training forward pass:
        1. Sample a random timestep t for each item in the batch.
        2. Add Gaussian noise to the ground-truth CLIP image embedding (q-sample).
        3. Pass the noisy embedding, t, and the EEG brain embedding through
           EEGPriorNetwork to predict the clean embedding x_0.
        4. Return MSE loss between predicted and true x_0.

    Inference (generate_clip_embed):
        Run the full DDPM reverse chain conditioned on the EEG embedding,
        applying classifier-free guidance at each step.

    Args:
        prior_network: instantiated EEGPriorNetwork denoiser.
        timesteps: total diffusion steps T (default 1000).
        beta_schedule: 'linear' or 'cosine'.
        cond_scale: default CFG scale used at inference.
        brain_cond_drop_prob: per-token dropout prob for brain embed during training.
        image_cond_drop_prob: per-token dropout prob for image embed during training.
    """

    def __init__(
        self,
        prior_network: EEGPriorNetwork,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        cond_scale: float = 7.5,
        brain_cond_drop_prob: float = 0.1,
        image_cond_drop_prob: float = 0.1,
    ):

        """
        Args:
            prior_network: the EEGPriorNetwork transformer denoiser.
            timesteps: T, the total number of diffusion steps.
            beta_schedule: 'linear' or 'cosine' noise schedule.
            cond_scale: default classifier-free guidance scale at inference.
            brain_cond_drop_prob: CFG brain conditioning dropout probability.
            image_cond_drop_prob: CFG image conditioning dropout probability.
        """

        super().__init__()

        self.net = prior_network
        self.timesteps = timesteps
        self.cond_scale = cond_scale
        self.brain_cond_drop_prob = brain_cond_drop_prob
        self.image_cond_drop_prob = image_cond_drop_prob

        # ── build and register noise-schedule buffers ───────────────────────────
        if beta_schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule!r}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim = 0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value = 1.0)

        # Forward q(x_t | x_0) parameters
        sqrt_alphas_cumprod = alphas_cumprod.sqrt()
        sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod).sqrt()

        # Reverse posterior q(x_{t-1} | x_t, x_0) parameters
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        # Clip log for numerical stability (posterior_variance[0] = 0)
        posterior_log_variance_clipped = torch.log(posterior_variance.clamp(min = 1e-20))
        posterior_mean_coef1 = betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * alphas.sqrt() / (1.0 - alphas_cumprod)

        for name, buf in [
            ("betas",                         betas),
            ("alphas_cumprod",                alphas_cumprod),
            ("alphas_cumprod_prev",           alphas_cumprod_prev),
            ("sqrt_alphas_cumprod",           sqrt_alphas_cumprod),
            ("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod),
            ("posterior_variance",            posterior_variance),
            ("posterior_log_variance_clipped",posterior_log_variance_clipped),
            ("posterior_mean_coef1",          posterior_mean_coef1),
            ("posterior_mean_coef2",          posterior_mean_coef2),
        ]:
            self.register_buffer(name, buf.float())

    # ── schedule indexing helpers ───────────────────────────────────────────────

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        """Extract entries at timesteps `t` and broadcast to `x_shape`."""
        vals = a[t]
        # broadcast: (B,) → (B, 1, 1) for 3-D tensors
        return vals.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    # ── forward diffusion q(x_t | x_0) ─────────────────────────────────────────

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Sample x_t given x_0 and noise at timestep t.

        Args:
            x_start: (B, num_tokens, dim) clean CLIP image embedding.
            t: (B,) integer timestep indices.
            noise: optional pre-generated noise tensor; sampled if None.

        Returns:
            x_noisy: (B, num_tokens, dim) noisy CLIP embedding at step t.
            noise: the noise tensor that was used.
        """

        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        x_noisy = sqrt_alpha * x_start + sqrt_one_minus * noise
        return x_noisy, noise

    # ── prior loss ──────────────────────────────────────────────────────────────

    def compute_loss(
        self,
        image_embed: torch.Tensor,
        brain_embed: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        """
        Compute the prior loss and return the predicted x_0.

        Loss flow (MindEyeV2 — BrainDiffusionPrior, predict_x_start = True):
        the network is parameterised to output x_0 directly, so the objective is
        the unweighted MSE between the predicted and the ground-truth clean CLIP
        embedding, computed uniformly over all timesteps.

        NOTE: we deliberately do NOT convert the x_0 prediction back to noise and
        supervise in epsilon space.  For an x_0-parameterised network that
        conversion is algebraically equivalent to an x_0 MSE weighted by
        SNR(t) = alpha_cumprod_t / (1 - alpha_cumprod_t), which with a linear
        schedule explodes (~1e4) at low-noise steps and vanishes at high-noise
        steps.  That weighting starves the high-noise regime — exactly where the
        reverse chain starts from pure noise and must inject structure from the
        brain conditioning — and produces detail-free reconstructions.

        Args:
            image_embed: (B, num_tokens, dim) ground-truth CLIP image tokens.
            brain_embed: (B, num_tokens, dim) EEG-derived brain token embeddings.
            noise: optional noise override for debugging / reproducibility.

        Returns:
            loss: scalar MSE loss (in x_0 space).
            pred_x0: (B, num_tokens, dim) predicted clean CLIP embedding.
        """

        B = image_embed.shape[0]
        device = image_embed.device

        # Sample random timesteps uniformly
        t = torch.randint(0, self.timesteps, (B,), device = device, dtype = torch.long)

        x_noisy, noise = self.q_sample(image_embed, t, noise = noise)

        pred_x0 = self.net(
            noisy_image_embed = x_noisy,
            timesteps = t,
            brain_embed = brain_embed,
            brain_cond_drop_prob = self.brain_cond_drop_prob,
            image_cond_drop_prob = self.image_cond_drop_prob,
        )

        # ── x_0-space objective (MindEyeV2) ──────────────────────────────────────
        # Uniform, unweighted MSE on the clean CLIP embedding.  Targets are the
        # raw (natural-scale) ViT-bigG tokens — no normalisation — so the network
        # learns to emit embeddings at the scale the unCLIP decoder expects.
        loss = F.mse_loss(pred_x0, image_embed)
        return loss, pred_x0

    # ── reverse step p(x_{t-1} | x_t) ─────────────────────────────────────────

    @torch.no_grad()
    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        brain_embed: torch.Tensor,
        cond_scale: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        """
        Compute posterior mean, variance, and log-variance for one reverse step.

        Applies classifier-free guidance by calling the network twice (conditioned
        and unconditional) and combining the outputs.

        Args:
            x_t: (B, num_tokens, dim) noisy embedding at timestep t.
            t: (B,) integer timesteps.
            brain_embed: (B, num_tokens, dim) EEG conditioning tokens.
            cond_scale: CFG guidance scale.

        Returns:
            model_mean: (B, num_tokens, dim)
            posterior_variance: (B, num_tokens, dim)
            posterior_log_variance: (B, num_tokens, dim)
        """

        # Conditioned prediction
        pred_x0 = self.net(
            noisy_image_embed = x_t,
            timesteps = t,
            brain_embed = brain_embed,
            brain_cond_drop_prob = 0.0,
            image_cond_drop_prob = 0.0,
        )

        if cond_scale != 1.0:
            # Unconditioned prediction.  We must reproduce the exact "null"
            # conditioning the network saw during training: CFG dropout replaced
            # the brain tokens with the *learned* null embedding parameter
            # (net.null_brain_embed), NOT with zeros.  Forcing brain_cond_drop_prob
            # = 1.0 makes the network swap in that learned null for every item, so
            # the (cond - uncond) guidance direction is the one the network was
            # actually trained to produce.
            pred_x0_uncond = self.net(
                noisy_image_embed = x_t,
                timesteps = t,
                brain_embed = brain_embed,
                brain_cond_drop_prob = 1.0,
                image_cond_drop_prob = 0.0,
            )
            # Linear CFG combination
            pred_x0 = pred_x0_uncond + cond_scale * (pred_x0 - pred_x0_uncond)

        # NOTE: we deliberately do NOT re-normalise pred_x0 to the unit sphere.
        # The training targets are the raw, natural-scale ViT-bigG tokens (per-token
        # norm on the order of tens), so the network learns to emit embeddings at
        # that scale.  Forcing pred_x0 to per-token norm 1 here would (a) mismatch
        # training (compute_loss never normalises), (b) make it incompatible with
        # the natural-scale x_t in the posterior-mean combination below, and
        # (c) hand the unCLIP decoder near-zero-magnitude conditioning, yielding
        # detail-free images.

        # Compute posterior mean from pred_x0
        c1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        c2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        model_mean = c1 * pred_x0 + c2 * x_t

        post_var = self._extract(self.posterior_variance, t, x_t.shape).expand_as(x_t)
        post_log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape).expand_as(x_t)

        return model_mean, post_var, post_log_var

    @torch.no_grad()
    def p_sample(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        brain_embed: torch.Tensor,
        cond_scale: float,
    ) -> torch.Tensor:

        """
        One reverse step: sample x_{t-1} ~ p(x_{t-1} | x_t).

        Args:
            x_t: (B, num_tokens, dim) at timestep t.
            t: (B,) integer timestep index.
            brain_embed: (B, num_tokens, dim).
            cond_scale: CFG scale.

        Returns:
            x_prev: (B, num_tokens, dim) sample at t - 1.
        """

        model_mean, _, model_log_var = self.p_mean_variance(x_t, t, brain_embed, cond_scale)
        noise = torch.randn_like(x_t)
        # No noise at t = 0
        nonzero = (t > 0).float().reshape(-1, 1, 1)
        return model_mean + nonzero * (0.5 * model_log_var).exp() * noise

    # ── full reverse chain ──────────────────────────────────────────────────────

    @torch.no_grad()
    def generate_clip_embed(
        self,
        brain_embed: torch.Tensor,
        cond_scale: Optional[float] = None,
        timesteps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:

        """
        Run the full DDPM reverse chain to generate a CLIP image embedding.

        Args:
            brain_embed: (B, num_tokens, dim) EEG-derived brain embeddings.
            cond_scale: CFG scale; defaults to self.cond_scale.
            timesteps: number of reverse steps; defaults to self.timesteps.
            generator: optional torch.Generator for reproducibility.

        Returns:
            clip_embed: (B, num_tokens, dim) predicted CLIP image embedding.
        """

        if cond_scale is None:
            cond_scale = self.cond_scale
        if timesteps is None:
            timesteps = self.timesteps

        B = brain_embed.shape[0]
        device = brain_embed.device
        shape = (B, self.net.num_tokens, self.net.dim)

        # Start from pure noise
        if generator is not None:
            x = torch.randn(shape, device = device, generator = generator)
        else:
            x = torch.randn(shape, device = device)

        for step in reversed(range(timesteps)):
            t_batch = torch.full((B,), step, device = device, dtype = torch.long)
            x = self.p_sample(x, t_batch, brain_embed, cond_scale)

        return x


if __name__ == "__main__":

    import torch
    from .prior_network import EEGPriorNetwork

    device = "cuda" if torch.cuda.is_available() else "cpu"

    net = EEGPriorNetwork(dim = 64, depth = 2, num_heads = 4, dim_head = 16, num_tokens = 8).to(device)
    prior = EEGDiffusionPrior(prior_network = net, timesteps = 10).to(device)

    B = 2
    image_embed = torch.randn(B, 8, 64, device = device)
    brain_embed = torch.randn(B, 8, 64, device = device)

    # Training forward
    loss, pred = prior.compute_loss(image_embed, brain_embed)
    print(f"Prior loss: {loss.item():.4f}, pred shape: {pred.shape}")

    # Inference
    prior.eval()
    out = prior.generate_clip_embed(brain_embed, cond_scale = 1.5)
    print(f"Generated CLIP embed shape: {out.shape}")
