# <span style="font-variant: small-caps;">Rethinking EEG-to-Image Decoding</span>: From Fine-Grained Temporal Encoding to Hierarchy-Consistent Design

We have open-sourced the reconstruction images for all subjects on Hugging Face: [![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Reconstructions-yellow)](https://huggingface.co/datasets/Yuechen4/TRACE-Reconstructions)

<!-- Overview -->
## 🗺️ Overview

<!-- Add a image placeholder -->
<img src="figures/structure.jpg" alt="TRACE-Structure" style="width:100%; height:auto;">

<!-- Brief description of the model -->
<span style="font-variant: small-caps;">TRACE</span> (<b>T</b>emporal <b>R</b>esolution-<b>A</b>ware <b>C</b>omplementary <b>E</b>EG Decoding) is the architecture we propose based on the findings of our research. The model highlights the critical importance of fine-grained temporal resolution and hierarchical alignment within the EEG-to-image decoding pipeline. By leveraging these design principles, <span style="font-variant: small-caps;">TRACE</span> achieves state-of-the-art (SOTA) performance in reconstructing high-quality images from EEG signals.

<!-- Setup -->
## ⚙️ Setup

<!-- Instructions for setting up the environment -->
### 🌄 Environment Setup

> [!TIP]
> You can find all required packages in `./environment.yml`

```bash
# Create environment
conda env create -f environment.yml
# Activate environment
conda activate TRACE
```

```bash
# Additionally, removal of environment
conda env remove -n TRACE
```

> [!TIP]
> If you have "libc++" link issues with pandas or numpy, please deactivate the conda environment and run the following command to fix it:
>
> ```bash
> conda deactivate
> bash ./libc++FIX.sh
> # remember to restart your conda environment as we modified the activation and deactivation scripts
> conda activate TRACE
> ```

> [!TIP]
> If you wish to view the logging with Tensorboard, you might want to downgrade setuptools to <= 81.0.0, run the following after activating the conda environment:
>
> ```bash
> pip install setuptools==81.0.0
> ```

<!-- Data preparation -->
### 📂 Data Preparation

> [!TIP]
> **Before we start:**\
> You could make a symbolic link named `./data` in the root directory. Our data preparation work will take place in this directory. (You might want to do this if you prefer to store the data at a different location.)
>
> ```bash
> # Make a symbolic link to the data directory
> ln -s /path/to/your/desired/location ./data
> ```

<!-- Get necessary model checkpoints (VAR) -->
#### 🧩 GET Model Checkpoints
We need to download 'vae_ch160v4096z32.pth' and 'var_d16.pth' for the generative model. Run the following commands: (files should be placed under `./data/pretrain_weights`)

```bash
# Download the model checkpoints
wget -P ./data/pretrain_weights https://huggingface.co/FoundationVision/var/resolve/2fc3ff144f97ddd12207727b60dd6b997bc4cb69/vae_ch160v4096z32.pth?download=true
wget -P ./data/pretrain_weights https://huggingface.co/FoundationVision/var/resolve/main/var_d16.pth?download=true
```

<!-- Get THINGS-EEG data & IMAGES -->
#### 🧩 GET THINGS-EEG Dataset & THINGS-EEG images
Please run the following script to complete the download and extraction process:

```bash
# Download and extract THINGS-EEG dataset
# This might be slow depending on your network speed, please be patient :-)
bash ./scripts/download_eeg.sh
# Download and extract THINGS-EEG images
bash ./scripts/download_imageset.sh
```

<!-- Preprocess THINGS-EEG data & extract IMAGES' features -->
#### 🧩 PREPROCESS THINGS-EEG Dataset & THINGS-EEG images
Please run the following script to complete the preprocessing and feature extraction process:

```bash
# Preprocess THINGS-EEG dataset
# This script is VERY slow, you might wait for HOURS to finish the preprocessing, please be patient :-?
bash ./scripts/process_eeg.sh
# Extract THINGS-EEG images' features
bash ./scripts/image_feature_extract.sh
```

Up til now, you should have the following directory structure:

```
├── data
│   ├── pretrain_weights
│   │   ├── vae_ch160v4096z32.pth
│   │   └── var_d16.pth
│   ├── things_eeg
│   │   ├── image_feature
│   │   │   ├── RN50
│   │   │   └── RN50-LOW
│   │   ├── image_set
│   │   │   ├── test_images
│   │   │   └── training_images
│   │   ├── preprocessed_eeg
│   │   └── raw_eeg
│   │        ├── sub-01
│   │        ├── sub-02
...
```

<!-- Training -->
## 🔥 Training

> [!NOTE]
> Please run from project's root directory (i.e. TRACE/ )

> [!TIP]
> Use tentative script (`bash scripts/train_it_all.sh`) to run all the training stages in one go. Each call writes to its own run directory, uses the fixed-epoch Stage-1 checkpoint (H60/L100) of that run, and reports the Stage-2 checkpoint at epoch 150 of that run. Stage 1 training is fast but TRACE reconstruction training is slow (might take > 10 hrs).

<!-- Stage 1 - Alignment -->
### Stage 1 - Alignment

Please use our provided script `scripts/intra-subjects.sh` to train the model on a single subject (train and test on the same subject). Branch checkpoints are taken at fixed epochs (high-level 60, low-level 100); no test-set checkpoint selection is used.

Please configure the subjects and seeds to run within the script, and then run the following command:

```bash
# Intra-subjects training
bash ./scripts/intra-subjects.sh
```

Training results will be saved under:\
`./results/things_eeg/subjects-intra-align/sub-xx`

> [!NOTE]
> The inherited inter-subject script was not used in the paper and has been removed.

<!-- Stage 2 - TRACE reconstruction -->
### Stage 2 - TRACE reconstruction

Please use our provided script `scripts/train_recon.sh` to train the end-to-end TRACE model. Please fill in the stage 1 checkpoint path and the subjects to run within the script, and then run the following command:

```bash
# TRACE reconstruction training
bash ./scripts/train_recon.sh
```

> [!NOTE]
> Please specify the blended fixed-epoch (H60/L100) checkpoint of alignment: `.../checkpoint_fixed_H60_L100.pth` when Stage 1 runs with `--fixed_epoch_only` (`scripts/train_it_all.sh`), or `.../checkpoint_best_BLENDED.pth` from `scripts/intra-subjects.sh`, which contains the same fixed-epoch weights (the file name is kept from the original codebase).

Training results will be saved under:\
`./results/things_eeg/recon/sub-xx`

> [!TIP]
> The scheduler is scheduled for 250 epochs (reconstruction), we take the 150th epoch for every experiment in our paper. We save checkpoint every 50 epoch, feel free to explore other epochs. To replicate our exact result, please specify the 150th checkpoint to the evaluation script / recon_app.

#### Other EEG encoders in Stage 2

`train_recon.py` / `infer_recon.py` accept every Stage-1 encoder: `ATM`, `EEGNet`, `EEGProject`, `TSConv`, `EEGTransformer`, `Linear`, `ProjectWidth`, `LaBraM`, and the temporal-control encoders `ProjectTimeShared` and `TSConvTemporal`. Set `EEG_ENCODER_TYPE` in `scripts/train_recon.sh` / `scripts/infer_recon.sh` to the encoder used in Stage 1. The width (`ProjectWidth`), LaBraM model size, temporal-control settings, channel list, and any EEG width overrides are read from the Stage-1 `train_config.json` next to the alignment checkpoint, and a mismatch with the Stage-2 command is rejected. Stage-1 commands for `Linear`, `ProjectWidth`, `LaBraM`, and the three temporal controls of Appendix B.8 (input smoothing, weight sharing, TSConv pooling window/stride) are in `scripts/reproduce/`.

#### Diffusion decoder baseline

The diffusion decoder used for the "w/o VAR" ablation has its own entry points (`scripts/train_recon_diffusion.sh`, `scripts/infer_recon_diffusion.sh`). See [docs/diffusion_baseline.md](docs/diffusion_baseline.md) for its external dependencies.

<!-- Evaluation -->
## 📊 Evaluation

> [!TIP]
> We recommend using our provided webapp for evaluation, which could be find under `./apps`.\
> `apps/analysis_app`: For alignment evaluation.\
> `apps/recon_app`: For reconstruction evaluation.

<!-- Alignment -->
### Alignment Evaluation

Please configure `apps/analysis_app/run.sh` to set the alignment checkpoint and evaluation split. Then run the following command:

> [!NOTE]
> The script will automatically read the training parameters from the json file saved during training, make sure you do not delete them.

```bash
# Alignment evaluation
bash ./apps/analysis_app/run.sh
```

Fused retrieval scores the two branches by summing their cosine similarities with equal weights (1:1). `scripts/evaluate_cached_retrieval.py` reproduces this scoring from saved projected embeddings (no GPU or PyTorch needed) and aggregates mean and sample SD over seeds; see the docstring for the input format.

<!-- Reconstruction -->
### Reconstruction Evaluation

Please configure `apps/recon_app/run.sh` to set the reconstruction checkpoint and evaluation split. Then run the following command:

> [!NOTE]
> You can also configure the paths inside the webapp.\
> **The script asks for a alignment checkpoint, please provide it. (This helps setting up a reference dataset.)** \
> The script will automatically read the training parameters from the json file saved during training, make sure you do not delete them.

```bash
# Reconstruction evaluation
bash ./apps/recon_app/run.sh
```

> [!TIP]
> You can also use `./scripts/infer_recon.sh` to run the reconstruction manually. But please correctly configure the parameters inside the script.
