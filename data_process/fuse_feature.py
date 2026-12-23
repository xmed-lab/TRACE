import os
import argparse

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--image_feature_dir", type=str, default="./data/things_eeg/image_feature/RN50")
# Keep in sync with --aug_type choices in data_process/extract_feature.py
AUG_CHOICES = ["GaussianBlur", "GaussianNoise", "Mosaic", "RandomCrop",
               "LowResolution", "ColorJitter", "HorizontalFlip",
               "GrayScale", "FourierPhaseOnly", "GaborMaxResponse",
               "GradientX", "LBPTexture", "PatchShuffling",
               "HighPassLaplacian", "ColorSegmentSLIC", "CannyEdgeMap",
               "HOGVisualization", "BilateralFilter", "ColorBlockSLIC",
               "CoarseAveragePooling", "CoarseMaxPooling", "CoarseSLIC",
               "None"]
parser.add_argument("--aug_type", type=str, nargs='+', default=["GaussianBlur", "GaussianNoise", "LowResolution", "Mosaic"], choices=AUG_CHOICES)

# NEW: weighted fusion
# weight for each augmentation type, should be the same length as aug_type
# if not specified, we use the old average pooling
parser.add_argument("--aug_weight", type = float, nargs = '+', default = None, 
                    help = "weight for each augmentation type")

args = parser.parse_args()

# NEW: assert the length of aug_weight should be the same as aug_type
# if we use weighted fusion
if args.aug_weight is not None:
    assert len(args.aug_weight) == len(args.aug_type),\
    "The length of aug_weight should be the same as aug_type"

image_feature_dir = args.image_feature_dir
output_dir = "" if args.aug_weight is None else "weighted_"
output_dir = output_dir + "-".join(args.aug_type)
aug_list = args.aug_type
train_feature = []
test_feature = []

for aug in aug_list:
    aug_feature_dir = os.path.join(image_feature_dir, aug)
    train_feature_path = os.path.join(aug_feature_dir, "train.npy")
    test_feature_path = os.path.join(aug_feature_dir, "test.npy")
    train_feature.append(np.load(train_feature_path))
    test_feature.append(np.load(test_feature_path))

# NOTE: dimension (num_of_augmentations, num_samples, num_class, feature_dim)
train_feature = np.concatenate(train_feature, axis=0)
test_feature = np.concatenate(test_feature, axis=0)
print("train_feature before fuse:", train_feature.shape)
print("test_feature before fuse:", test_feature.shape)

# NEW: weighted fusion
if args.aug_weight is not None:
    # broadcast the weight to match the shape of train_feature and test_feature
    aug_weight = np.array(args.aug_weight).reshape(-1, 1, 1, 1) # reshape to (num_of_augmentations, 1, 1, 1)
    train_feature = np.sum(train_feature * aug_weight, axis = 0, keepdims = True) / np.sum(aug_weight) # weighted average
    test_feature = np.sum(test_feature * aug_weight, axis = 0, keepdims = True) / np.sum(aug_weight) # weighted average
else:
    # original average pooling
    # keep first dimension
    train_feature = np.mean(train_feature, axis = 0, keepdims = True)
    test_feature = np.mean(test_feature, axis = 0, keepdims = True)

print("train_feature after fuse:", train_feature.shape)
print("test_feature after fuse:", test_feature.shape)

os.makedirs(os.path.join(image_feature_dir, output_dir), exist_ok=True)
np.save(os.path.join(image_feature_dir, output_dir, "train.npy"), train_feature)
np.save(os.path.join(image_feature_dir, output_dir, "test.npy"), test_feature)
