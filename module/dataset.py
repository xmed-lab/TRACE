"""
EEGPreImageDataset: Dataset for stage 1 alignment training.
"""

import os
import json
import random

import torch
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

class EEGPreImageDataset(Dataset):
    def __init__(
        self, 
        subject_ids: list[int], 
        eeg_data_dir: str,
        selected_channels: list[str],
        time_window: list[int],
        high_level_image_feature_dir: str,
        text_feature_dir: str,
        image_aug: bool, 
        high_level_aug_image_feature_dirs: list[str] = None,
        average: bool = True, 
        _random: bool = False,
        eeg_transform=None,
        train=True,
        image_test_aug=False,
        eeg_test_aug=False,
        frozen_eeg_prior=False,
        low_level_image_feature_dir: str = None,
        low_level_aug_image_feature_dirs: list[str] = None,
    ):
        super().__init__()
        self.subject_ids = subject_ids
        self.average = average
        self.random = _random
        self.eeg_transform = eeg_transform
        self.augment_indices = []
        self.high_level_image_feature_dir = high_level_image_feature_dir
        self.low_level_image_feature_dir = low_level_image_feature_dir if low_level_image_feature_dir else high_level_image_feature_dir
        self.text_feature_dir = text_feature_dir
        self.train = train
        self.image_aug = image_aug
        self.image_test_aug = image_test_aug
        self.eeg_test_aug = eeg_test_aug
        self.frozen_eeg_prior = frozen_eeg_prior
        high_level_aug_image_feature_dirs = high_level_aug_image_feature_dirs or []
        low_level_aug_image_feature_dirs = low_level_aug_image_feature_dirs or []
        
        self.info = json.load(open(os.path.join(eeg_data_dir, "info.json"), 'r'))
        
        # Things-EEG
        # o+p: ['P7', 'P5', 'P3', 'P1','Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8','O1', 'Oz', 'O2']
        # o+p+t: ['P7', 'P5', 'P3', 'P1','Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8','O1', 'Oz', 'O2', 'FT9', 'FT7', 'FT8', 'FT10', 'T7', 'T8', 'TP7', 'TP9', 'TP10', 'TP8']
        # f: ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8']
        # c: ['C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6']
        # t: ['FT9', 'FT7', 'FT8', 'FT10', 'T7', 'T8']
        # o: ['PO7', 'PO3', 'POz', 'PO4', 'PO8','O1', 'Oz', 'O2']
        # p: ['P7', 'P5', 'P3', 'P1','Pz', 'P2', 'P4', 'P6', 'P8']
        self.all_channels = self.info['ch_names']
        
        self.eeg_data_list = []
        for subject_id in tqdm(subject_ids, desc="Subjects", position=0):
            subject_dir = os.path.join(eeg_data_dir, f"sub-{subject_id:02}")
            if train:
                eeg_data_path = os.path.join(subject_dir, "train.npy")
            else:
                eeg_data_path = os.path.join(subject_dir, "test.npy")

            eeg_data = np.load(eeg_data_path)
            # shape: (1654, 10, 4, 63, 250)
            if self.average:
                # shape: (1654, 10, 63, 250)
                eeg_data = np.mean(eeg_data, axis=2)
            # select channels
            if len(selected_channels) > 0:
                selected_idx = [self.all_channels.index(ch) for ch in selected_channels]
                eeg_data = np.take(eeg_data, selected_idx, axis=-2)
            self.channels_num = eeg_data.shape[-2]
            
            # Apply time window
            start, end = time_window
            end = min(end, eeg_data.shape[-1])
            eeg_data = eeg_data[..., start:end]
            
            # If it's the training set and a transform is specified, apply the EEG data transformation
            if self.frozen_eeg_prior:
                if self.eeg_transform is not None and (self.train or self.eeg_test_aug):
                    for object_idx in tqdm(range(eeg_data.shape[0]), desc="Objects", position=1, leave=False):
                        for image_idx in range(eeg_data.shape[1]):
                            if not self.average:
                                for repetition_idx in range(eeg_data.shape[2]):
                                    eeg_data[object_idx, image_idx, repetition_idx] = self.eeg_transform(eeg_data[object_idx, image_idx, repetition_idx])
                            else:
                                eeg_data[object_idx, image_idx] = self.eeg_transform(eeg_data[object_idx, image_idx])

            self.eeg_data_list.append(eeg_data)
        
        self.num_subjects = len(self.eeg_data_list)
        self.num_objects = eeg_data.shape[0]
        self.num_images_per_object = eeg_data.shape[1]
        if not self.average:
            self.num_repetitions = eeg_data.shape[2]
        self.num_channels = eeg_data.shape[-2]
        self.num_sample_points = eeg_data.shape[-1]

        self.eeg_feature_dim = self.num_channels * self.num_sample_points

        if len(low_level_aug_image_feature_dirs) == 0:
            low_level_aug_image_feature_dirs = high_level_aug_image_feature_dirs
        
        if self.image_aug:
            self.high_level_aug_image_features = []
            for aug_image_feature_dir in high_level_aug_image_feature_dirs:
                if train:
                    aug_image_feature_path = os.path.join(aug_image_feature_dir, "train.npy")
                else:
                    aug_image_feature_path = os.path.join(aug_image_feature_dir, "test.npy")
                aug_image_feature = np.load(aug_image_feature_path)
                self.high_level_aug_image_features.append(aug_image_feature)
            
            self.low_level_aug_image_features = []
            for aug_image_feature_dir in low_level_aug_image_feature_dirs:
                if train:
                    aug_image_feature_path = os.path.join(aug_image_feature_dir, "train.npy")
                else:
                    aug_image_feature_path = os.path.join(aug_image_feature_dir, "test.npy")
                aug_image_feature = np.load(aug_image_feature_path)
                self.low_level_aug_image_features.append(aug_image_feature)
        
        if train:
            self.high_level_image_feature_path = os.path.join(self.high_level_image_feature_dir, "image_train.npy")
            self.low_level_image_feature_path = os.path.join(self.low_level_image_feature_dir, "image_train.npy")
        else:
            self.high_level_image_feature_path = os.path.join(self.high_level_image_feature_dir, "image_test.npy")
            self.low_level_image_feature_path = os.path.join(self.low_level_image_feature_dir, "image_test.npy")
        if self.text_feature_dir is not None and self.text_feature_dir != '':
            if train:
                self.text_feature_path = os.path.join(self.text_feature_dir, "train.npy")
            else:
                self.text_feature_path = os.path.join(self.text_feature_dir, "test.npy")
        
        self.high_level_image_features = np.load(self.high_level_image_feature_path)
        self.low_level_image_features = np.load(self.low_level_image_feature_path)
        
        self.high_level_image_feature_dim = self.high_level_image_features.shape[-1]
        self.low_level_image_feature_dim = self.low_level_image_features.shape[-1]

        if self.text_feature_dir is not None and self.text_feature_dir != '':
            self.text_features = np.load(self.text_feature_path)
            self.text_feature_dim = self.text_features.shape[-1]
        else:
            # If no text features, set text_feature_dim to be the same as
            # high_level_image_feature_dim for consistency (can be changed as needed)
            self.text_feature_dim = self.high_level_image_feature_dim
    
    def __len__(self):
        if self.average and self.random:
            length = self.num_objects * self.num_images_per_object
        elif self.average and not self.random:
            length = self.num_objects * self.num_images_per_object * self.num_subjects
        elif not self.average and self.random:
            length = self.num_objects * self.num_images_per_object
        else:  # not self.average and not self.random
            length = self.num_objects * self.num_images_per_object * self.num_repetitions * self.num_subjects
        return length
        
    def __getitem__(self, index):
        # When averaging, use default 0
        repetition_idx = 0
        
        # Average & Random: Loop through objects and images, random subject
        if self.average and self.random:
            subject_idx = random.randint(0, len(self.subject_ids) - 1)
            object_idx = index // self.num_images_per_object
            image_idx = index % self.num_images_per_object
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx]
        
        # Average & Not Random: Loop through all subjects and images
        elif self.average and not self.random:
            subject_idx = index // (self.num_objects * self.num_images_per_object)
            object_idx = (index % (self.num_objects * self.num_images_per_object)) // self.num_images_per_object
            image_idx = index % self.num_images_per_object
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx]
        
        # Not Average & Random: Loop through objects and images, random subject and repetition
        elif not self.average and self.random:
            subject_idx = random.randint(0, self.num_subjects - 1)
            repetition_idx = random.randint(0, self.num_repetitions - 1)
            object_idx = index // self.num_images_per_object
            image_idx = index % self.num_images_per_object
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx][repetition_idx]
        
        # Not Average & Not Random: Complete loop through all EEG data
        else:
            subject_idx = index // (self.num_objects * self.num_images_per_object * self.num_repetitions)
            object_idx = (index % (self.num_objects * self.num_images_per_object * self.num_repetitions)) // (self.num_images_per_object * self.num_repetitions)
            image_idx = (index % (self.num_images_per_object * self.num_repetitions)) // self.num_repetitions
            repetition_idx = index % self.num_repetitions
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx][repetition_idx]
        
        # If it's the training set and a transform is specified, apply the EEG data transformation
        if not self.frozen_eeg_prior:
            if self.eeg_transform is not None and (self.train or self.eeg_test_aug):
                eeg_data = self.eeg_transform(eeg_data)
        
        if self.image_aug:
            if (self.train or self.image_test_aug) and len(self.high_level_aug_image_features) > 0 and len(self.low_level_aug_image_features) > 0:
                high_level_aug_idx = random.randint(0, len(self.high_level_aug_image_features) - 1)
                high_level_rep_idx = random.randint(0, self.high_level_aug_image_features[0].shape[0] - 1)
                high_level_image_feature = self.high_level_aug_image_features[high_level_aug_idx][high_level_rep_idx][object_idx][image_idx]

                low_level_aug_idx = random.randint(0, len(self.low_level_aug_image_features) - 1)
                low_level_rep_idx = random.randint(0, self.low_level_aug_image_features[0].shape[0] - 1)
                low_level_image_feature = self.low_level_aug_image_features[low_level_aug_idx][low_level_rep_idx][object_idx][image_idx]
            else:
                high_level_image_feature = self.high_level_image_features[object_idx][image_idx]
                low_level_image_feature = self.low_level_image_features[object_idx][image_idx]
        else:
            high_level_image_feature = self.high_level_image_features[object_idx][image_idx]
            low_level_image_feature = self.low_level_image_features[object_idx][image_idx]

        if self.text_feature_dir is not None and self.text_feature_dir != '':
            text_feature = self.text_features[object_idx][image_idx]
        else:
            text_feature = np.zeros((self.text_feature_dim,))
        
        return (
            torch.tensor(eeg_data, dtype=torch.float32), 
            torch.tensor(high_level_image_feature, dtype=torch.float32),
            torch.tensor(text_feature, dtype=torch.float32),
            self.subject_ids[subject_idx], 
            object_idx, 
            image_idx, 
            repetition_idx,
            torch.tensor(low_level_image_feature, dtype=torch.float32)
        )

# Test code
if __name__ == '__main__':

    subject_ids = [8]
    eeg_data_dir = './data/things_eeg/preprocessed_eeg'
    selected_channels = []
    time_window = [0, 250]
    high_level_image_feature_dir = './data/things_eeg/image_feature/RN50'
    low_level_image_feature_dir = './data/things_eeg/image_feature/RN50-LOW'
    text_feature_dir = ''
    image_aug = True
    high_level_aug_image_feature_dirs = ['./data/things_eeg/image_feature/RN50/GaussianBlur-GaussianNoise-LowResolution-Mosaic']
    low_level_aug_image_feature_dirs = \
        ['data/things_eeg/image_feature/RN50-LOW/GaborMaxResponse-GradientX-PatchShuffling-LBPTexture']
    train = True
    data_average = True
    data_random = False
    sample_index = 0
    save_path = './data_sample.png'  # e.g. './analysis/dataset_sample.png'

    dataset = EEGPreImageDataset(
        subject_ids = subject_ids,
        eeg_data_dir = eeg_data_dir,
        selected_channels = selected_channels,
        time_window = time_window,
        high_level_image_feature_dir = high_level_image_feature_dir,
        low_level_image_feature_dir = low_level_image_feature_dir,
        text_feature_dir = text_feature_dir,
        image_aug = image_aug,
        high_level_aug_image_feature_dirs = high_level_aug_image_feature_dirs,
        low_level_aug_image_feature_dirs = low_level_aug_image_feature_dirs,
        average = data_average,
        _random = data_random,
        eeg_transform = None,
        train = train,
        image_test_aug = False,
        eeg_test_aug = False,
        frozen_eeg_prior = False,
    )

    # Print dimensions
    print(f"Dataset created with {len(dataset)} samples.")
    print(f"EEG feature dimension: {dataset.eeg_feature_dim}")
    print(f"High-level image feature dimension: {dataset.high_level_image_feature_dim}")
    print(f"Low-level image feature dimension: {dataset.low_level_image_feature_dim}")
    print(f"Text feature dimension: {dataset.text_feature_dim}")

    max_index = len(dataset) - 1
    if sample_index < 0 or sample_index > max_index:
        raise ValueError(f"sample_index must be in [0, {max_index}], got {sample_index}.")

    eeg_data, high_level_image_feature, text_feature, subject_id, object_idx, image_idx, repetition_idx, low_level_image_feature = dataset[sample_index]
    eeg_np = eeg_data.numpy()
    high_np = high_level_image_feature.numpy()
    low_np = low_level_image_feature.numpy()
    text_np = text_feature.numpy()

    print(f"Dataset length = {len(dataset)}")
    print(f"Sample index = {sample_index}")
    print(f"Subject/Object/Image/Rep = {subject_id}/{object_idx}/{image_idx}/{repetition_idx}")
    print(f"EEG shape = {eeg_np.shape}, high feature shape = {high_np.shape}, low feature shape = {low_np.shape}, text shape = {text_np.shape}")

    # Print mean and std of features
    print(f"EEG mean = {eeg_np.mean():.4f}, std = {eeg_np.std():.4f}")
    print(f"High-level image feature mean = {high_np.mean():.4f}, std = {high_np.std():.4f}")
    print(f"Low-level image feature mean = {low_np.mean():.4f}, std = {low_np.std():.4f}")
    print(f"Text feature mean = {text_np.mean():.4f}, std = {text_np.std():.4f}")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize = (12, 8))
    im = axes[0, 0].imshow(eeg_np, aspect = 'auto', cmap = 'viridis')
    axes[0, 0].set_title('EEG sample (channels x time)')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Channel')
    fig.colorbar(im, ax = axes[0, 0], fraction = 0.046, pad = 0.04)

    axes[0, 1].plot(np.mean(eeg_np, axis = 0))
    axes[0, 1].set_title('EEG channel-mean waveform')
    axes[0, 1].set_xlabel('Time')
    axes[0, 1].set_ylabel('Amplitude')

    axes[1, 0].hist(high_np.flatten(), bins = 50, alpha = 0.7, label = 'High-level')
    axes[1, 0].hist(low_np.flatten(), bins = 50, alpha = 0.7, label = 'Low-level')
    axes[1, 0].set_title('Feature value distribution')
    axes[1, 0].set_xlabel('Value')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].legend()

    axes[1, 1].bar(
        ['High L2', 'Low L2', 'Text L2'],
        [np.linalg.norm(high_np), np.linalg.norm(low_np), np.linalg.norm(text_np)]
    )
    axes[1, 1].set_title('Feature vector norms')

    fig.tight_layout()
    if save_path != '':
        save_dir = os.path.dirname(save_path)
        if save_dir != '':
            os.makedirs(save_dir, exist_ok = True)
        fig.savefig(save_path, dpi = 200)
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()