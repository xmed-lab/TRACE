# Stage-1 encoder comparisons (Linear, ProjectWidth, LaBraM)

`stage1_encoder.sh` trains the additional Stage-1 encoders used in the encoder comparison and capacity sweep. The default EEGProject path (`scripts/intra-subjects.sh`) is unchanged. The dataset and cached image features must already exist (see the main README).

```bash
bash scripts/reproduce/stage1_encoder.sh Linear
REPRO_WIDTH=512 bash scripts/reproduce/stage1_encoder.sh ProjectWidth
LABRAM_CKPT=/absolute/path/labram-base.pth bash scripts/reproduce/stage1_encoder.sh LaBraM
```

`REPRO_SUBJECT`, `REPRO_SEED`, `REPRO_DEVICE`, `REPRO_DATA_ROOT`, `REPRO_OUTPUT_ROOT`, and `PYTHON_BIN` override the defaults. The default is Subject 8, seed 2025, 17 posterior channels, 0–250 samples, batch size 1024, learning rate 1e-4, 100 epochs, and fixed checkpoints H60/L100. Extra `train.py` arguments can be appended. For the capacity sweep, use widths 64, 128, 256, 512, 1024, 2048, and 4096.

## Model interfaces

- `EEGLinear(feature_dim, eeg_sample_points, channels_num)`: flatten followed by one affine layer.
- `EEGProjectWidth(feature_dim, eeg_sample_points, channels_num, hidden_dim=1024, dropout=0.3)`: input projection, residual GELU/linear/dropout block, LayerNorm, final projection. The final projection decouples the hidden width from the output dimension, so at matching widths it is not the identical graph to EEGProject.
- `LaBraMEncoder(feature_dim, eeg_sample_points, channels_num, channel_names, model_size='base')`: inputs are resampled to LaBraM's 200-Hz grid with 200-sample patches, i.e. one temporal patch per channel for a 1-s window. Both branches load the pretrained checkpoint and are fully fine-tuned; `--frozen_eeg_prior` concerns cached EEG augmentation, not parameter freezing.

`--mlp_hidden_dim` controls ProjectWidth. `--labram_model_size` accepts base, large, or huge and must match the checkpoint. LaBraM requires an existing `--labram_ckpt`; there is no silent fallback to random initialization. Before loading, every backbone key and tensor shape must match the checkpoint; only `head.weight` and `head.bias` (the new readout head) may be absent. Unexpected keys or missing/mismatched backbone weights stop the run. The loading report is written to `labram_loading.json` and `train.log`.

The loader's in-memory tests run without PyTorch or a GPU:

```bash
python -m unittest discover -s tests -p 'test_labram_loading.py' -v
```

Stage 2 for these encoders uses the standard `train_recon.py` / `infer_recon.py` (set `EEG_ENCODER_TYPE`).

# Temporal controls (Appendix B.8, Table 16)

`temporal_controls.sh` trains the three temporal controls with the same input (17 × 250 samples, 4 ms each), targets, objective, and fixed checkpoints H60/L100 as `scripts/intra-subjects.sh`; only the encoder changes.

```bash
bash scripts/reproduce/temporal_controls.sh smoothing 51          # EEGProject + 51-sample (204-ms) centered moving average on the input
bash scripts/reproduce/temporal_controls.sh weight_sharing 10     # EEGProject with first-layer time weights tied in 10-sample (40-ms) blocks
bash scripts/reproduce/temporal_controls.sh tsconv 51 5           # original TSConv pooling (204 / 20 ms)
bash scripts/reproduce/temporal_controls.sh tsconv 5 1            # refined TSConv pooling (20 / 4 ms)
```

The same environment variables as `stage1_encoder.sh` override subject, seed, device, and paths.

- `EEGProject(..., smoothing_window=1)`: `smoothing_window > 1` applies a parameter-free, stride-1 `AvgPool1d` to each channel before flattening; parameters are unchanged. `train.py --eegproject_smoothing_window`.
- `EEGProjectTimeShared(..., share_block=k)`: EEGProject whose first layer is `TimeSharedLinear`, with `W[:, c, t] = U[:, c, floor(t / k)]`; `k = 1` is EEGProject. `train.py --eeg_encoder_type ProjectTimeShared --time_share_block k`.
- `TSConvTemporal(..., pool_window=W, pool_stride=S)`: TSConv with the average-pooling window and stride exposed; defaults (`W = 51`, `S = 5`) reproduce `TSConv`. `train.py --eeg_encoder_type TSConvTemporal --tsconv_pool_window W --tsconv_pool_stride S`.

These settings are saved in the Stage-1 `train_config.json`, and Stage 2 (`train_recon.py`, `infer_recon.py`, and the diffusion entry points) rebuilds the same encoder from it.
