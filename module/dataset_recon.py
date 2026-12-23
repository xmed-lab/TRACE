"""
EEGImageReconDataset: Dataset for full TRACE reconstruction training.
"""

import os
import json

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


def collate_recon_batch(batch):
    """
    Collate a batch of EEGImageReconDataset samples.

    The default collate would transpose the per-sample `identity` tuple into a
    list of per-field columns (and tensorise the int fields), destroying the
    tuple grouping.  This collate keeps eeg / image / subject_id batching as
    usual, but gathers the identity tuples into a plain list of tuples so each
    entry stays in the canonical (subject_id, object_index, image_index,
    repetition_index, split) form.

    Args:
        batch: list of (eeg_tensor, image_tensor, subject_id, identity) samples.

    Returns:
        eeg:        (B, channels, time_points) float32 tensor.
        images:     (B, 3, H, W) float32 tensor.
        subject_id: (B,) long tensor.
        identities: list of B identity tuples (int, int, int, int, str).
    """
    eeg = torch.stack([b[0] for b in batch], dim = 0)
    images = torch.stack([b[1] for b in batch], dim = 0)
    subject_id = torch.tensor([b[2] for b in batch], dtype = torch.long)
    identities = [b[3] for b in batch]
    return eeg, images, subject_id, identities


def build_train_transform(image_size: int = 256) -> transforms.Compose:
    """
    Build training image transform matching Brain2Image exactly:
    Resize to 1.125*image_size (LANCZOS) → RandomCrop → ToTensor → Normalize to [-1,1]
    """
    mid_reso = round(1.125 * image_size)  # 288 for image_size=256
    return transforms.Compose([
        transforms.Resize(mid_reso, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.RandomCrop((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # → [-1, 1]
    ])


def build_val_transform(image_size: int = 256) -> transforms.Compose:
    """
    Build validation/test image transform matching Brain2Image exactly:
    Resize to image_size (BILINEAR) → CenterCrop → ToTensor → Normalize to [-1,1]
    """
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # → [-1, 1]
    ])


class EEGImageReconDataset(Dataset):
    """
    Dataset for EEG-to-image reconstruction training.

    Each sample returns:
        eeg_tensor:   (channels, time_points) float32
        image_tensor: (3, image_size, image_size) float32 in [-1, 1]
        subject_id:   int
        identity:     (subject_id, object_index, image_index, repetition_index, split)
                      tuple with types (int, int, int, int, str) — uniquely locates
                      the trial in the raw .npy data (see module docstring).

    Use `collate_recon_batch` as the DataLoader collate_fn so the per-sample
    identity tuples are gathered into a list of tuples rather than transposed.
    """

    def __init__(
        self,
        subject_ids: list,
        eeg_data_dir: str,
        selected_channels: list,
        time_window: list,
        image_set_dir: str,
        average: bool = True,
        train: bool = True,
        eeg_transform=None,
        image_size: int = 256,
    ):
        """
        Args:
            subject_ids: List of subject IDs (ints) to include.
            eeg_data_dir: Path to preprocessed EEG data directory (contains info.json
                          and sub-XX/ subdirs with train.npy / test.npy).
            selected_channels: List of channel names to select (empty = all channels).
            time_window: [start, end] sample points for EEG windowing.
            image_set_dir: Path to THINGS-EEG's image dataset directory (contains
                           training_images/ and test_images/).
            average: If True, average repetitions (axis=2) of the EEG data.
            train: If True, use training split; otherwise use test split.
            eeg_transform: Optional EEG augmentation callable applied per sample.
            image_size: Target image size (default: 256).
        """
        super().__init__()
        self.subject_ids = subject_ids
        self.average = average
        self.train = train
        # Split string stored in the identity tuple (matches create_RAG_database.py).
        self.split = 'train' if train else 'test'
        self.eeg_transform = eeg_transform

        # Image transforms (exactly matching Brain2Image)
        if train:
            self.image_transform = build_train_transform(image_size)
        else:
            self.image_transform = build_val_transform(image_size)

        # Load channel info
        info = json.load(open(os.path.join(eeg_data_dir, 'info.json'), 'r'))
        self.all_channels = info['ch_names']

        # Load EEG data for all requested subjects
        self.eeg_data_list = []
        for subject_id in tqdm(subject_ids, desc='Subjects', position=0):
            subject_dir = os.path.join(eeg_data_dir, f'sub-{subject_id:02d}')
            npy_file = 'train.npy' if train else 'test.npy'
            eeg_data = np.load(os.path.join(subject_dir, npy_file))
            # shape: (num_objects, num_images_per_object, num_repetitions, channels, time)
            #    or: (num_objects, num_images_per_object, channels, time)  if already averaged
            if self.average and eeg_data.ndim == 5:
                # Average over repetitions axis (axis=2)
                # shape: (1654, 10, 4, 63, 250) → (1654, 10, 63, 250)
                eeg_data = np.mean(eeg_data, axis=2)

            # Select channels
            if len(selected_channels) > 0:
                selected_idx = [self.all_channels.index(ch) for ch in selected_channels]
                eeg_data = np.take(eeg_data, selected_idx, axis=-2)

            # Apply time window
            start, end = time_window
            end = min(end, eeg_data.shape[-1])
            eeg_data = eeg_data[..., start:end]

            self.eeg_data_list.append(eeg_data)

        self.num_subjects = len(self.eeg_data_list)
        eeg_data = self.eeg_data_list[0]
        self.num_objects = eeg_data.shape[0]
        self.num_images_per_object = eeg_data.shape[1]
        if not self.average and eeg_data.ndim == 5:
            self.num_repetitions = eeg_data.shape[2]
        else:
            self.num_repetitions = 1  # already averaged or not used
        self.num_channels = eeg_data.shape[-2]
        self.num_sample_points = eeg_data.shape[-1]

        # Build sorted list of image file paths (matches feature extraction order)
        if train:
            images_root = os.path.join(image_set_dir, 'training_images')
        else:
            images_root = os.path.join(image_set_dir, 'test_images')

        # Sorted class folders → sorted image files → flat list of paths
        # Structure: images_root/class_folder/image.jpg
        self.image_paths = []   # shape: (num_objects, num_images_per_object)
        class_folders = sorted(os.listdir(images_root))
        assert len(class_folders) == self.num_objects, (
            f"Mismatch: {len(class_folders)} class folders in {images_root} "
            f"but EEG data has {self.num_objects} objects"
        )
        for class_folder in class_folders:
            class_path = os.path.join(images_root, class_folder)
            image_files = sorted([
                f for f in os.listdir(class_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])
            assert len(image_files) == self.num_images_per_object, (
                f"Mismatch: {len(image_files)} images in {class_path} "
                f"but EEG data has {self.num_images_per_object} images per object"
            )
            self.image_paths.append([
                os.path.join(class_path, f) for f in image_files
            ])

    def __len__(self) -> int:
        if self.average:
            return self.num_objects * self.num_images_per_object * self.num_subjects
        else:
            return (self.num_objects * self.num_images_per_object
                    * self.num_repetitions * self.num_subjects)

    def __getitem__(self, index):
        """
        Returns:
            eeg_tensor:   (channels, time_points) float32
            image_tensor: (3, H, W) float32 in [-1, 1]
            subject_id:   int
            identity:     (subject_id, object_index, image_index, repetition_index, split)
                          tuple of (int, int, int, int, str)
        """
        # When averaging, repetitions are collapsed → repetition index is 0
        # (matching the convention in module/dataset.py and create_RAG_database.py).
        repetition_idx = 0

        if self.average:
            subject_idx = index // (self.num_objects * self.num_images_per_object)
            remainder = index % (self.num_objects * self.num_images_per_object)
            object_idx = remainder // self.num_images_per_object
            image_idx = remainder % self.num_images_per_object
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx]
        else:
            subject_idx = index // (self.num_objects * self.num_images_per_object * self.num_repetitions)
            remainder = index % (self.num_objects * self.num_images_per_object * self.num_repetitions)
            object_idx = remainder // (self.num_images_per_object * self.num_repetitions)
            remainder2 = remainder % (self.num_images_per_object * self.num_repetitions)
            image_idx = remainder2 // self.num_repetitions
            repetition_idx = remainder2 % self.num_repetitions
            eeg_data = self.eeg_data_list[subject_idx][object_idx][image_idx][repetition_idx]

        # Optionally apply EEG augmentation
        if self.eeg_transform is not None and self.train:
            eeg_data = self.eeg_transform(eeg_data)

        # Load and transform image
        image_path = self.image_paths[object_idx][image_idx]
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transform(image)

        eeg_tensor = torch.tensor(eeg_data, dtype=torch.float32)
        subject_id = self.subject_ids[subject_idx]

        # Canonical trial-identity tuple — types (int, int, int, int, str) so its
        # hash matches the same tuple rebuilt from a RAG database entry.
        identity = (
            int(subject_id),
            int(object_idx),
            int(image_idx),
            int(repetition_idx),
            self.split,
        )

        return eeg_tensor, image_tensor, subject_id, identity


if __name__ == '__main__':
    pass
