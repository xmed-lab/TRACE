from __future__ import annotations

import os
from PIL import Image
import argparse
import sys

import numpy as np
from torchvision import transforms
import open_clip
from transformers import CLIPProcessor, CLIPModel
from transformers import AutoImageProcessor, AutoModel
import torch
from tqdm import tqdm

from module.image_augmentation import (
    ColorJitter, HorizontalFlip, Mosaic, GrayScale, GaussianBlur, GaussianNoise,
    RandomCrop, LowResolution, FourierPhaseOnly, GaborMaxResponse, GradientX,
    LBPTexture, PatchShuffling, HighPassLaplacian, ColorSegmentSLIC,
    CannyEdgeMap, HOGVisualization, BilateralFilter, ColorBlockSLIC,
    CoarseAveragePooling, CoarseMaxPooling, CoarseSLIC
)


def extract_clip(image: str, processor, model, device):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
    feature = image_features.detach().cpu().numpy()
    # shape: (1, D)
    return feature


def extract_open_clip(image, processor, model, augmentation, device):
    if augmentation is not None:
        image = augmentation(image)
    image = processor(image).unsqueeze(0).to(device)  # shape: (1, 3, H, W)
    with torch.no_grad():
        image_features = model.encode_image(image)
    feature = image_features.detach().cpu().numpy()  # shape: (1, D)
    return feature


def extract_open_clip_low_level(image, processor, model, augmentation, device):
    """
    Extract low-level features from ResNet50 layer2 and layer3 via Global Average Pooling.

    Runs the image through the RN50 stem -> layer1 -> layer2 -> layer3, then applies
    GAP (mean over spatial dims) to layer2 and layer3 outputs independently, and
    concatenates them. Final embedding: 512 (layer2) + 1024 (layer3) = 1536-dim.
    """
    if augmentation is not None:
        image = augmentation(image)
    image = processor(image).unsqueeze(0).to(device)  # (1, 3, H, W)
    v = model.visual
    with torch.no_grad():
        x = v.act1(v.bn1(v.conv1(image)))
        x = v.act2(v.bn2(v.conv2(x)))
        x = v.act3(v.bn3(v.conv3(x)))
        x = v.avgpool(x)
        x = v.layer1(x)
        feat2 = v.layer2(x)           # (1, 512, H2, W2)
        feat3 = v.layer3(feat2)       # (1, 1024, H3, W3)
    gap2 = feat2.mean(dim=[2, 3])     # (1, 512)
    gap3 = feat3.mean(dim=[2, 3])     # (1, 1024)
    combined = torch.cat([gap2, gap3], dim=1)  # (1, 1536)
    return combined.detach().cpu().numpy()


# NOTE: this code is obsolete (extracts stem + layer1 + layer2 of RN50)
# def extract_rn50_shallow_features(image, processor, model, augmentation, device):
#     """
#     Extract shallow low-level features from RN50 stem, layer1, and layer2 via GAP.

#     Runs the image through: stem (conv1 -> conv2 -> conv3 -> avgpool) -> layer1 -> layer2,
#     then applies GAP (mean over spatial dims) to each stage's output independently
#     and concatenates them.
#     Final embedding: 64 (stem) + 256 (layer1) + 512 (layer2) = 832-dim.

#     Compared to the previous layer2+layer3 approach (1536-dim), this stays shallower
#     and captures more low-level visual structure (edges, textures, basic shapes).
#     """
#     if augmentation is not None:
#         image = augmentation(image)
#     image = processor(image).unsqueeze(0).to(device)  # (1, 3, H, W)
#     v = model.visual
#     with torch.no_grad():
#         x = v.act1(v.bn1(v.conv1(image)))
#         x = v.act2(v.bn2(v.conv2(x)))
#         x = v.act3(v.bn3(v.conv3(x)))
#         feat_stem = v.avgpool(x)       # (1, 64, H0, W0)
#         feat1 = v.layer1(feat_stem)    # (1, 256, H1, W1)
#         feat2 = v.layer2(feat1)        # (1, 512, H2, W2)
#     gap_stem = feat_stem.mean(dim = [2, 3])              # (1, 64)
#     gap1 = feat1.mean(dim = [2, 3])                      # (1, 256)
#     gap2 = feat2.mean(dim = [2, 3])                      # (1, 512)
#     combined = torch.cat([gap_stem, gap1, gap2], dim = 1)  # (1, 832)
#     return combined.detach().cpu().numpy()


def extract_dinov2_shallow_features(image, processor, model, augmentation, device, num_shallow_blocks = 4):
    """
    Extract shallow low-level features from early DINOv2 transformer blocks.

    Runs the image through the patch embedding and the first `num_shallow_blocks`
    transformer blocks, then averages patch tokens (excluding the CLS token) to
    produce a single spatial-mean embedding.

    For ViT-G/14 (1536-dim hidden): default 4 blocks gives a 1536-dim embedding
    from early layers that still encode low-level spatial structure.

    Args:
        num_shallow_blocks: how many transformer blocks to pass through (default 4).
    """
    if augmentation is not None:
        image = augmentation(image)
    inputs = processor(images = image, return_tensors = "pt").to(device)
    with torch.no_grad():
        # Run only the first num_shallow_blocks blocks manually
        x = model.embeddings(inputs["pixel_values"])  # (1, N+1, D)
        for block in model.encoder.layer[:num_shallow_blocks]:
            x = block(x)[0]
        # Average patch tokens only (skip CLS at position 0)
        patch_mean = x[:, 1:, :].mean(dim = 1)  # (1, D)
    return patch_mean.detach().cpu().numpy()


def extract_dinov2(image:str, processor, model, device):
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        cls_embedding = outputs.last_hidden_state[:, 0]  # [batch_size, hidden_dim]
    feature = cls_embedding.detach().cpu().numpy()
    return feature


def extract_image_features(image_dir, num_images_per_object, processor, model, model_type, augmentation, device,
                           low_level_settings: tuple[str, int | None] | None = None,
                           ):
    """
    Extract image features from all images in image_dir.

    Args:
        low_level_settings: a tuple of (low_level_backbone, dinov2_shallow_blocks) where:
                            - low_level_backbone: if 'rn50', use shallow RN50 features;
                                              if 'dinov2', use early DINOv2 block features;
                                              if None, use the standard full-model feature.
                            - dinov2_shallow_blocks: number of early DINOv2 blocks to use when low_level_backbone='dinov2'.
                             NOTE: ignored if low_level_backbone is not 'dinov2'.
    """
    image_classes = sorted(os.listdir(image_dir))
    image_list = []
    for image_class in image_classes:
        image_class_path = os.path.join(image_dir, image_class)
        image_files = sorted(os.listdir(image_class_path))
        for image_file in image_files:
            image_file_path = os.path.join(image_class_path, image_file)
            image_list.append(image_file_path)

    all_features = []
    for image in tqdm(image_list):
        image = Image.open(image).convert('RGB')
        image = image.resize((224, 224))
        if model_type == 'clip':
            feature = extract_clip(image, processor, model, device)
        elif model_type == 'open_clip':
            if low_level_settings and low_level_settings[0] == 'rn50':
                feature = extract_open_clip_low_level(image, processor, model, augmentation, device)
            else:
                feature = extract_open_clip(image, processor, model, augmentation, device)
        elif model_type == 'dinov2':
            if low_level_settings and low_level_settings[0] == 'dinov2':
                feature = extract_dinov2_shallow_features(image, processor, model, augmentation, device, num_shallow_blocks = low_level_settings[1])
            else:
                feature = extract_dinov2(image, processor, model, device)
        all_features.append(feature)
    
    all_features = np.concatenate(all_features, axis=0)
    print(all_features.shape)
    
    assert all_features.shape[0] % num_images_per_object == 0
    
    reshaped_features = all_features.reshape(-1, num_images_per_object, all_features.shape[-1])
    return reshaped_features


def preprocess(image:Image.Image, augmentation=None):
    transform_resize = transforms.Resize((224, 224))
    image = transform_resize(image)
    if augmentation is not None:
        image = augmentation(image)
    # Convert the image to a tensor and normalize
    transform_norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))])
    image = transform_norm(image)
    return image


# ViT-B-16: laion2b_s34b_b88k
# ViT-B-32: laion2b_s34b_b79k
# ViT-L-14: laion2b_s32b_b82k
# ViT-H-14: laion2b_s32b_b79k
# ViT-g-14: laion2b_s34b_b88k
# ViT-bigG-14: laion2b_s39b_b160k
# RN50: openai
# RN101: openai
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0", type=str, help="training device")
    parser.add_argument("--model_type", type=str, choices=["clip", "open_clip", "dinov2"], default="open_clip")
    parser.add_argument("--backbone", type=str, choices=["ViT-B-16", "ViT-B-32", "ViT-L-14", "ViT-H-14", "ViT-g-14", "ViT-bigG-14", "RN50", "RN101"], default="RN50")
    parser.add_argument("--pretrained", type=str, choices=["laion2b_s32b_b79k", "laion2b_s32b_b82k", "laion2b_s34b_b79k", "laion2b_s34b_b88k", "laion2b_s39b_b160k", "openai"], default="openai")
    parser.add_argument("--repeat_times", type=int, default=1)
    # change the default path to our own Image_set path
    parser.add_argument("--image_set_dir", type=str, required = True)
    parser.add_argument("--output_dir", type=str, required = True)
    parser.add_argument("--aug_type", type = str, default = "None",
                        choices = ["GaussianBlur", "GaussianNoise", "Mosaic", "RandomCrop",
                                   "LowResolution", "ColorJitter", "HorizontalFlip",
                                   "GrayScale", "FourierPhaseOnly", "GaborMaxResponse",
                                   "GradientX", "LBPTexture", "PatchShuffling",
                                   "HighPassLaplacian", "ColorSegmentSLIC", "CannyEdgeMap",
                                   "HOGVisualization", "BilateralFilter", "ColorBlockSLIC",
                                   "CoarseAveragePooling", "CoarseMaxPooling", "CoarseSLIC",
                                   "None"])
    parser.add_argument("--num_images_per_object_train", type=int, default=10)
    parser.add_argument("--num_images_per_object_test", type=int, default=1)
    parser.add_argument(
        "--low_level_backbone",
        type = str,
        default = None,
        choices = ["rn50", "dinov2"],
        help = (
            "Extract shallow low-level features instead of full-model features. "
            "'rn50': RN50 layer2+layer3 concat, 1536-dim; "
            "'dinov2': early DINOv2 block patch-mean features. "
            "Requires --model_type=open_clip for 'rn50' or --model_type=dinov2 for 'dinov2'."
        ),
    )
    parser.add_argument(
        "--dinov2_shallow_blocks",
        type = int,
        default = 4,
        help = "Number of early DINOv2 transformer blocks to use when --low_level_backbone=dinov2 (default: 4).",
    )
    args = parser.parse_args()
    print('Input arguments:')
    for key, val in vars(args).items():
        print(f'{key:22} {val}')

    # prepare low_level_settings tuple for convenience
    if args.low_level_backbone == 'rn50':
        low_level_settings = ('rn50', None)
    elif args.low_level_backbone == 'dinov2':
        low_level_settings = ('dinov2', args.dinov2_shallow_blocks)
    else:
        low_level_settings = None
    
    # Check if output directory exists
    if os.path.exists(args.output_dir):
       print(f"Output directory {args.output_dir} already exists, skipping feature extraction...")
       sys.exit(0) 

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    if args.model_type == "clip":
        model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    elif args.model_type == "open_clip":
        model, _ , processor = open_clip.create_model_and_transforms(args.backbone, pretrained = args.pretrained, precision = 'fp32', device = device)
    elif args.model_type == "dinov2":
        # variant choices: dinov2-small / -base / -large / -giant
        processor = AutoImageProcessor.from_pretrained("facebook/dinov2-giant")
        model = AutoModel.from_pretrained("facebook/dinov2-giant").to(device)
    model.eval()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    if args.aug_type == "GaussianBlur":
        augmentation = GaussianBlur(blur_kernel_size = 15, fluctuation_range = 0)
    elif args.aug_type == "GaussianNoise":
        augmentation = GaussianNoise(mean = 0.0, std = 25.0, fluctuation_range = 0)
    elif args.aug_type == "Mosaic":
        augmentation = Mosaic(mosaic_level = 5)
    elif args.aug_type == "RandomCrop":
        augmentation = RandomCrop(size = (224, 224))
    elif args.aug_type == "LowResolution":
        augmentation = LowResolution(scale = 0.1)
    elif args.aug_type == "ColorJitter":
        augmentation = ColorJitter(s = 0.5, p = 1.0)
    elif args.aug_type == "GrayScale":
        augmentation = GrayScale(p = 1.0)
    elif args.aug_type == "HorizontalFlip":
        augmentation = HorizontalFlip(p = 1.0)
    elif args.aug_type == "FourierPhaseOnly":
        augmentation = FourierPhaseOnly()
    elif args.aug_type == "GaborMaxResponse":
        augmentation = GaborMaxResponse()
    elif args.aug_type == "GradientX":
        augmentation = GradientX()
    elif args.aug_type == "LBPTexture":
        augmentation = LBPTexture()
    elif args.aug_type == "PatchShuffling":
        augmentation = PatchShuffling(patch_size = 32)
    elif args.aug_type == "HighPassLaplacian":
        augmentation = HighPassLaplacian()
    elif args.aug_type == "ColorSegmentSLIC":
        augmentation = ColorSegmentSLIC(n_segments = 800, compactness = 15, sigma = 1)
    elif args.aug_type == "CannyEdgeMap":
        augmentation = CannyEdgeMap(threshold1 = 50, threshold2 = 150)
    elif args.aug_type == "HOGVisualization":
        augmentation = HOGVisualization(orientations = 9, pixels_per_cell = 16, cells_per_block = 2)
    elif args.aug_type == "BilateralFilter":
        augmentation = BilateralFilter(diameter = 9, sigma_color = 75, sigma_space = 75)
    elif args.aug_type == "ColorBlockSLIC":
        augmentation = ColorBlockSLIC(n_segments = 2000, compactness = 15, sigma = 1)
    elif args.aug_type == "CoarseAveragePooling":
        augmentation = CoarseAveragePooling(pool_factor = 16)
    elif args.aug_type == "CoarseMaxPooling":
        augmentation = CoarseMaxPooling(pool_factor = 16)
    elif args.aug_type == "CoarseSLIC":
        augmentation = CoarseSLIC(n_segments = 50, compactness = 15, sigma = 1)
    else:
        augmentation = None
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if augmentation is None:
        train_image_features = extract_image_features(os.path.join(args.image_set_dir, "training_images"), args.num_images_per_object_train, processor, model, args.model_type, augmentation, device, low_level_settings = low_level_settings)
        print(f"Train image feature shape: {train_image_features.shape}")
        np.save(os.path.join(args.output_dir, "image_train.npy"), train_image_features)
    else:
        train_image_features_list = []
        for i in range(args.repeat_times):
            train_image_features = extract_image_features(os.path.join(args.image_set_dir, "training_images"), args.num_images_per_object_train, processor, model, args.model_type, augmentation, device, low_level_settings = low_level_settings)
            train_image_features_list.append(train_image_features)
        train_image_features = np.stack(train_image_features_list, axis=0)
        print(f"Train image feature shape: {train_image_features.shape}")
        np.save(os.path.join(args.output_dir, "train.npy"), train_image_features)
    
    if augmentation is None:
        test_image_features = extract_image_features(os.path.join(args.image_set_dir, "test_images"), args.num_images_per_object_test, processor, model, args.model_type, augmentation, device, low_level_settings = low_level_settings)
        print(f"Test image feature shape: {test_image_features.shape}")
        np.save(os.path.join(args.output_dir, "image_test.npy"), test_image_features)
    else:
        test_image_features_list = []
        for i in range(args.repeat_times):
            test_image_features = extract_image_features(os.path.join(args.image_set_dir, "test_images"), args.num_images_per_object_test, processor, model, args.model_type, augmentation, device, low_level_settings = low_level_settings)
            test_image_features_list.append(test_image_features)
        test_image_features = np.stack(test_image_features_list, axis = 0)
        print(f"Test image feature shape: {test_image_features.shape}")
        np.save(os.path.join(args.output_dir, "test.npy"), test_image_features)
        