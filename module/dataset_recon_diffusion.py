"""
EEGImageReconDataset for the Stage 2 diffusion baseline (adds the OpenCLIP target transform).

Loads preprocessed EEG data + raw .jpg images for image generation.
The primary image transform produces [-1, 1] tensors (matching Brain2Image).
An optional clip_transform produces 224x224 OpenCLIP-normalised tensors used
as CLIP embedding targets by FrozenOpenCLIPImageEmbedder during diffusion
prior training.  When clip_transform is enabled each sample returns a 4-tuple
(eeg, image, clip_image, subject_id) instead of the usual 3-tuple.

Image-EEG index alignment:
- training_images/: 1654 class folders, sorted alphabetically (00001_aardvark, ...)
  Each class has 10 .jpg images, sorted alphabetically.
  → maps to eeg_data[object_idx][image_idx] where object_idx in [0, 1654),
    image_idx in [0, 10)
- test_images/: 200 class folders, sorted alphabetically, each with 1 image.
  → maps to eeg_data[object_idx][0]
"""

import os
import json

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


# OpenCLIP ViT-bigG-14 normalisation constants (same values as clip_embedder.py)
_OPENCLIP_MEAN = (0.48145466, 0.4578275,  0.40821073)
_OPENCLIP_STD  = (0.26862954, 0.26130258, 0.27577711)
_CLIP_INPUT_SIZE = 224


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


def build_clip_transform() -> transforms.Compose:
    """
    Build the OpenCLIP ViT-bigG-14 image transform.
    Produces 224x224 tensors in the OpenCLIP normalised range, used as
    ground-truth targets for FrozenOpenCLIPImageEmbedder during diffusion
    prior training.
    """
    return transforms.Compose([
        transforms.Resize(_CLIP_INPUT_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(_CLIP_INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(_OPENCLIP_MEAN, _OPENCLIP_STD),
    ])


class EEGImageReconDataset(Dataset):
    """
    Dataset for EEG-to-image reconstruction training.

    Each sample returns a 3-tuple by default:
        eeg_tensor:   (channels, time_points) float32
        image_tensor: (3, image_size, image_size) float32 in [-1, 1]
        subject_id:   int

    When clip_transform=True a 4-tuple is returned instead:
        eeg_tensor:    (channels, time_points) float32
        image_tensor:  0 tensor
        clip_image:    (3, 224, 224) float32 in OpenCLIP normalised range
        subject_id:    int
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
        clip_transform: bool = False,
    ):
        """
        Args:
            subject_ids: List of subject IDs (ints) to include.
            eeg_data_dir: Path to preprocessed EEG data directory (contains info.json
                          and sub-XX/ subdirs with train.npy / test.npy).
            selected_channels: List of channel names to select (empty = all channels).
            time_window: [start, end] sample points for EEG windowing.
            image_set_dir: Path to THINGS-EEG/Image_set/ directory (contains
                           training_images/ and test_images/).
            average: If True, average repetitions (axis=2) of the EEG data.
            train: If True, use training split; otherwise use test split.
            eeg_transform: Optional EEG augmentation callable applied per sample.
            image_size: Target image size (default: 256).
            clip_transform: If True, returns a 224x224 OpenCLIP-normalised image
                            as the third element, shifting subject_id to fourth position.
                            [NOTE] the second position will be 0 tensor
        """
        super().__init__()
        self.subject_ids = subject_ids
        self.average = average
        self.train = train
        self.eeg_transform = eeg_transform
        self.clip_transform = clip_transform

        # ONLY choose ONE
        # Primary image transforms ([-1, 1], matching Brain2Image)
        if not clip_transform:
            if train:
                self.image_transform = build_train_transform(image_size)
            else:
                self.image_transform = build_val_transform(image_size)

        # OpenCLIP transform (224x224, OpenCLIP mean/std)
        if clip_transform:
            self.clip_image_transform = build_clip_transform()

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
            clip_image:   (3, 224, 224) float32 in OpenCLIP range — only when clip_transform=True
            subject_id:   int
        """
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

        if self.eeg_transform is not None and self.train:
            eeg_data = self.eeg_transform(eeg_data)

        # Load image once, apply both transforms from the same PIL image
        image_path = self.image_paths[object_idx][image_idx]
        image = Image.open(image_path).convert('RGB')

        eeg_tensor = torch.tensor(eeg_data, dtype = torch.float32)
        subject_id = self.subject_ids[subject_idx]

        if not self.clip_transform:
            image_tensor = self.image_transform(image)
            return eeg_tensor, image_tensor, subject_id

        if self.clip_transform:
            clip_image = self.clip_image_transform(image)
            return eeg_tensor, torch.zeros(1), clip_image, subject_id


if __name__ == '__main__':
    pass
