# Diffusion decoder baseline ("w/o VAR (Brain-HIVE/diffusion)")

This entry point trains and runs the diffusion decoder used for the "w/o VAR" ablation row (Table 3). TRACE itself uses the VAR decoder (`train_recon.py`, `infer_recon.py`). The diffusion code lives in separate files so the VAR path is unchanged.

| Role | File |
|---|---|
| Training | `train_recon_diffusion.py`, `scripts/train_recon_diffusion.sh` |
| Inference + metrics | `infer_recon_diffusion.py`, `scripts/infer_recon_diffusion.sh` |
| Model | `module/model_recon_diffusion.py`, `module/diffusion/` |
| Dataset (adds the OpenCLIP target transform) | `module/dataset_recon_diffusion.py` |
| unCLIP decoder config | `configs/diffusion/unclip6.yaml` |

The diffusion modules are kept in separate files so they do not shadow the VAR modules. Encoders are built by the shared factory (`module/eeg_encoder/factory.py`, all Stage-1 encoders). Stage 2 writes periodic checkpoints only (no test-set checkpoint selection).

## Pipeline

Stage 1 is the normal TRACE alignment run (`train.py`). Stage 2 loads both Stage-1 branches, concatenates the L2-normalised high/low embeddings, projects them to 256×1664 OpenCLIP ViT-bigG-14 tokens, and trains a DDPM prior (MSE on CLIP image tokens). At inference the predicted tokens condition the frozen MindEyeV2 SDXL-unCLIP decoder; one image is generated per averaged test EEG trial (200 images), and the same seven metrics as the VAR path are computed by `eval/evaluate_reconstruction.py`.

## External dependencies

These are not redistributed in this repository.

1. Python packages beyond `environment.yml`: `omegaconf`, `kornia`, `pytorch-lightning`, plus the requirements of the `sgm` package below. `open-clip-torch` and `einops` are already listed.
2. `sgm` from the MindEyeV2 repository ([MedARC-AI/MindEyeV2](https://github.com/MedARC-AI/MindEyeV2), directory `src/generative_models`). Set `SGM_ROOT` to the directory that contains `sgm/`. Only inference needs it.
3. SDXL-unCLIP weights `unclip6_epoch0_step110000.ckpt`, released with the MindEyeV2 data ([pscotti/mindeyev2](https://huggingface.co/datasets/pscotti/mindeyev2)). Pass the path as `UNCLIP_CKPT`.
4. OpenCLIP `ViT-bigG-14` / `laion2b_s39b_b160k` weights. They download automatically through `open_clip`; `--clip_cache_dir` sets a local cache.

## Commands

```bash
# Stage 1 (fixed epochs H60/L100), as for TRACE
bash scripts/intra-subjects.sh

# Stage 2 diffusion prior (250-epoch schedule; checkpoints every 50 epochs)
# The Stage-1 checkpoint holds the fixed H epoch 60 + L epoch 100 weights; it is named
# checkpoint_fixed_H60_L100.pth with --fixed_epoch_only (scripts/train_it_all.sh) and
# checkpoint_best_BLENDED.pth from scripts/intra-subjects.sh (same weights, legacy name).
ALIGNMENT_CKPT=<stage1_run>/checkpoint_fixed_H60_L100.pth SUB_ID=8 \
    bash scripts/train_recon_diffusion.sh

# Generation and metrics
RECON_CKPT=<diffusion_run>/checkpoints/checkpoint_epoch_150.pth \
UNCLIP_CKPT=/path/to/unclip6_epoch0_step110000.ckpt \
SGM_ROOT=/path/to/MindEyeV2/src/generative_models \
SUB_ID=8 bash scripts/infer_recon_diffusion.sh
```

`EEG_ENCODER_TYPE` selects the encoder (default `EEGProject`); it must match Stage 1. `NUM_GPUS>1` launches `torchrun` DDP; `--batch_size` is then per GPU.

## Notes

Generation uses 50 sampler steps (`NUM_INFERENCE_STEPS` in `scripts/infer_recon_diffusion.sh`, `--num_inference_steps`, and `num_steps` in `configs/diffusion/unclip6.yaml`).
