# stage1_retrieval_analysis.py

import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

# import PCA analysis package
from sklearn.decomposition import PCA
# import t-SNE package
from sklearn.manifold import TSNE

from module.dataset import EEGPreImageDataset
from module.eeg_encoder.atm.atm import ATMS
from module.eeg_encoder.model import EEGLinear, EEGNet, EEGProject, EEGProjectWidth, TSConv, EEGTransformer
from module.projector import ProjectorDirect, ProjectorLinear, ProjectorMLP


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# L2 normalize features for cosine similarity
def l2_normalize(features: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(features, axis = 1, keepdims = True)
    return features / np.clip(norms, eps, None)

# Compute cosine similarity matrix between query and gallery features
def cosine_similarity_matrix(query_features: np.ndarray, gallery_features: np.ndarray) -> np.ndarray:
    query_norm = l2_normalize(query_features)
    gallery_norm = l2_normalize(gallery_features)
    return query_norm @ gallery_norm.T

# Build a mapping from (object_idx, image_idx) to image file path for easy retrieval during visualization
def build_image_path_map(
    image_set_dir: str,
    split: str,
    num_objects: int,
    num_images_per_object: int
) -> dict[tuple[int, int], str]:

    # Find the root directory containing images based on the split (train/test)
    if split == "train":
        images_root = os.path.join(image_set_dir, "training_images")
    else:
        images_root = os.path.join(image_set_dir, "test_images")

    # collect class folders
    class_folders = sorted(os.listdir(images_root))
    if len(class_folders) != num_objects:
        raise ValueError(
            f"Expected {num_objects} classes in {images_root}, got {len(class_folders)}."
        )

    # build mapping dictionary
    image_path_map = {}
    for object_idx, class_name in enumerate(class_folders):
        class_dir = os.path.join(images_root, class_name)
        image_files = sorted(
            [
                name for name in os.listdir(class_dir)
                if name.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
        )
        if len(image_files) != num_images_per_object:
            raise ValueError(
                f"Expected {num_images_per_object} images in {class_dir}, got {len(image_files)}."
            )
        for image_idx, image_name in enumerate(image_files):
            image_path_map[(object_idx, image_idx)] = os.path.join(class_dir, image_name)
    return image_path_map

# build the model to test
def build_models(
    train_config: dict,
    eeg_sample_points: int,
    channels_num: int,
    high_level_image_feature_dim: int,
    low_level_image_feature_dim: int,
    device: torch.device,
    channel_names: list[str] | None = None,
):
    eeg_encoder_high_level_feature_dim_out = high_level_image_feature_dim
    eeg_encoder_low_level_feature_dim_out = low_level_image_feature_dim
    eeg_encoder_type = train_config["eeg_encoder_type"]
    projector_type = train_config["projector"]
    feature_dim = train_config["feature_dim"]

    if eeg_encoder_type == "ATM":
        model_high_level = ATMS(
            feature_dim = eeg_encoder_high_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
        model_low_level = ATMS(
            feature_dim = eeg_encoder_low_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
    elif eeg_encoder_type == "EEGNet":
        model_high_level = EEGNet(
            feature_dim = eeg_encoder_high_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
        model_low_level = EEGNet(
            feature_dim = eeg_encoder_low_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
    elif eeg_encoder_type == "EEGProject":
        model_high_level = EEGProject(
            feature_dim = eeg_encoder_high_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
        model_low_level = EEGProject(
            feature_dim = eeg_encoder_low_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
    elif eeg_encoder_type in ("Linear", "ProjectWidth"):
        encoder_class = EEGLinear if eeg_encoder_type == "Linear" else EEGProjectWidth
        encoder_kwargs = dict(eeg_sample_points=eeg_sample_points, channels_num=channels_num)
        if eeg_encoder_type == "ProjectWidth":
            encoder_kwargs["hidden_dim"] = train_config["mlp_hidden_dim"]
        model_high_level = encoder_class(feature_dim=eeg_encoder_high_level_feature_dim_out, **encoder_kwargs)
        model_low_level = encoder_class(feature_dim=eeg_encoder_low_level_feature_dim_out, **encoder_kwargs)
    elif eeg_encoder_type == "LaBraM":
        from module.eeg_encoder.labram import LaBraMEncoder

        encoder_kwargs = dict(
            eeg_sample_points=eeg_sample_points,
            channels_num=channels_num,
            channel_names=channel_names,
            model_size=train_config["labram_model_size"],
        )
        model_high_level = LaBraMEncoder(feature_dim=eeg_encoder_high_level_feature_dim_out, **encoder_kwargs)
        model_low_level = LaBraMEncoder(feature_dim=eeg_encoder_low_level_feature_dim_out, **encoder_kwargs)
        # The complete trained state is loaded below; no second pretrained load is needed.
    elif eeg_encoder_type == "TSConv":
        model_high_level = TSConv(
            feature_dim = eeg_encoder_high_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
        model_low_level = TSConv(
            feature_dim = eeg_encoder_low_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
    elif eeg_encoder_type == "EEGTransformer":
        model_high_level = EEGTransformer(
            feature_dim = eeg_encoder_high_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
        model_low_level = EEGTransformer(
            feature_dim = eeg_encoder_low_level_feature_dim_out,
            eeg_sample_points = eeg_sample_points,
            channels_num = channels_num
        )
    else:
        raise ValueError(f"Unsupported eeg_encoder_type: {eeg_encoder_type}")

    if projector_type == "direct":
        high_level_eeg_projector = ProjectorDirect()
        low_level_eeg_projector = ProjectorDirect()
        high_level_img_projector = ProjectorDirect()
        low_level_img_projector = ProjectorDirect()
    elif projector_type == "linear":
        high_level_eeg_projector = ProjectorLinear(eeg_encoder_high_level_feature_dim_out, feature_dim)
        low_level_eeg_projector = ProjectorLinear(eeg_encoder_low_level_feature_dim_out, feature_dim)
        high_level_img_projector = ProjectorLinear(high_level_image_feature_dim, feature_dim)
        low_level_img_projector = ProjectorLinear(low_level_image_feature_dim, feature_dim)
    elif projector_type == "mlp":
        high_level_eeg_projector = ProjectorMLP(eeg_encoder_high_level_feature_dim_out, feature_dim)
        low_level_eeg_projector = ProjectorMLP(eeg_encoder_low_level_feature_dim_out, feature_dim)
        high_level_img_projector = ProjectorMLP(high_level_image_feature_dim, feature_dim)
        low_level_img_projector = ProjectorMLP(low_level_image_feature_dim, feature_dim)
    else:
        raise ValueError(f"Unsupported projector type: {projector_type}")

    return (
        model_high_level.to(device),
        model_low_level.to(device),
        high_level_eeg_projector.to(device),
        low_level_eeg_projector.to(device),
        high_level_img_projector.to(device),
        low_level_img_projector.to(device),
    )

# Collect projected and raw features for EEG and images from the dataloader using the model and projectors
def collect_embeddings(
    dataloader: DataLoader,
    model_high_level,
    model_low_level,
    high_level_eeg_projector,
    low_level_eeg_projector,
    high_level_img_projector,
    low_level_img_projector,
    eeg_encoder_type: str,
    device: torch.device
) -> dict[str, np.ndarray]:
    model_high_level.eval()
    model_low_level.eval()
    high_level_eeg_projector.eval()
    low_level_eeg_projector.eval()
    high_level_img_projector.eval()
    low_level_img_projector.eval()

    high_level_eeg_list = []
    low_level_eeg_list = []
    high_level_img_list = []
    low_level_img_list = []
    high_level_img_raw_list = []
    low_level_img_raw_list = []
    object_idx_list = []
    image_idx_list = []

    with torch.no_grad():
        for batch in dataloader:
            eeg_batch = batch[0].to(device)
            high_level_image_feature_batch = batch[1].to(device)
            subject_id_batch = batch[3].to(device)
            object_idx_batch = batch[4].cpu().numpy()
            image_idx_batch = batch[5].cpu().numpy()
            low_level_image_feature_batch = batch[7].to(device)

            if eeg_encoder_type == "ATM":
                eeg_feature_high_level_batch = model_high_level(eeg_batch, subject_id_batch)
                eeg_feature_low_level_batch = model_low_level(eeg_batch, subject_id_batch)
            else:
                eeg_feature_high_level_batch = model_high_level(eeg_batch)
                eeg_feature_low_level_batch = model_low_level(eeg_batch)

            high_level_eeg_feature_batch = high_level_eeg_projector(eeg_feature_high_level_batch)
            low_level_eeg_feature_batch = low_level_eeg_projector(eeg_feature_low_level_batch)
            high_level_image_feature_proj_batch = high_level_img_projector(high_level_image_feature_batch)
            low_level_image_feature_proj_batch = low_level_img_projector(low_level_image_feature_batch)

            high_level_eeg_list.append(high_level_eeg_feature_batch.cpu().numpy())
            low_level_eeg_list.append(low_level_eeg_feature_batch.cpu().numpy())
            high_level_img_list.append(high_level_image_feature_proj_batch.cpu().numpy())
            low_level_img_list.append(low_level_image_feature_proj_batch.cpu().numpy())
            high_level_img_raw_list.append(high_level_image_feature_batch.cpu().numpy())
            low_level_img_raw_list.append(low_level_image_feature_batch.cpu().numpy())
            object_idx_list.append(object_idx_batch)
            image_idx_list.append(image_idx_batch)

    return {
        "high_level_eeg": np.concatenate(high_level_eeg_list, axis = 0),
        "low_level_eeg": np.concatenate(low_level_eeg_list, axis = 0),
        "high_level_img": np.concatenate(high_level_img_list, axis = 0),
        "low_level_img": np.concatenate(low_level_img_list, axis = 0),
        "high_level_img_raw": np.concatenate(high_level_img_raw_list, axis = 0),
        "low_level_img_raw": np.concatenate(low_level_img_raw_list, axis = 0),
        "object_idx": np.concatenate(object_idx_list, axis = 0),
        "image_idx": np.concatenate(image_idx_list, axis = 0),
    }

# Retrieve top-k indices and similarity scores for each query based on the similarity matrix
def retrieve_topk(similarity_matrix: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    top_k = min(top_k, similarity_matrix.shape[1])
    topk_indices = np.argsort(similarity_matrix, axis = 1)[:, -top_k:][:, ::-1]
    topk_scores = np.take_along_axis(similarity_matrix, topk_indices, axis = 1)
    return topk_indices, topk_scores

# Render retrieval grids with similarity maps and raw captions under retrieved images
def plot_branch_retrieval(
    branch_name: str,
    image_path_map: dict[tuple[int, int], str],
    object_idx_all: np.ndarray,
    image_idx_all: np.ndarray,
    sim_matrix: np.ndarray,
    projected_features: np.ndarray,
    raw_features: np.ndarray,
    sample_indices: list[int],
    top_k: int,
    out_path: str
) -> None:
    rows = len(sample_indices)
    cols = 3 + top_k
    fig, axes = plt.subplots(rows, cols, figsize = (2.2 * cols, 2.2 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis = 0)

    topk_indices, topk_scores = retrieve_topk(sim_matrix, top_k)

    for row_i, q_i in enumerate(sample_indices):
        query_key = (int(object_idx_all[q_i]), int(image_idx_all[q_i]))
        query_path = image_path_map.get(query_key)
        query_proj_feature = projected_features[q_i]
        query_raw_feature = raw_features[q_i]
        retrieved_indices = topk_indices[q_i]
        retrieved_scores = topk_scores[q_i]

        ax_gt = axes[row_i, 0]
        if query_path is not None and os.path.isfile(query_path):
            with Image.open(query_path) as gt_img:
                ax_gt.imshow(gt_img.convert("RGB"))
            ax_gt.set_title("GT Image")
        else:
            ax_gt.text(0.5, 0.5, "No GT image", ha = "center", va = "center", fontsize = 10)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])

        proj_stack = np.vstack([query_proj_feature, projected_features[retrieved_indices]])
        raw_stack = np.vstack([query_raw_feature, raw_features[retrieved_indices]])
        proj_heatmap = cosine_similarity_matrix(proj_stack, proj_stack)
        raw_heatmap = cosine_similarity_matrix(raw_stack, raw_stack)

        ax_proj = axes[row_i, 1]
        im_proj = ax_proj.imshow(proj_heatmap, aspect = "auto", cmap = "viridis")
        ax_proj.set_title("Projected Similarity")
        ax_proj.set_xlabel("GT + Top-k")
        ax_proj.set_ylabel("GT + Top-k")
        fig.colorbar(im_proj, ax = ax_proj, fraction = 0.046, pad = 0.04)

        ax_raw = axes[row_i, 2]
        im_raw = ax_raw.imshow(raw_heatmap, aspect = "auto", cmap = "viridis")
        ax_raw.set_title("Raw Similarity")
        ax_raw.set_xlabel("GT + Top-k")
        ax_raw.set_ylabel("GT + Top-k")
        fig.colorbar(im_raw, ax = ax_raw, fraction = 0.046, pad = 0.04)

        for col_i in range(top_k):
            ax = axes[row_i, col_i + 3]
            rec_idx = int(retrieved_indices[col_i])
            rec_key = (int(object_idx_all[rec_idx]), int(image_idx_all[rec_idx]))
            rec_path = image_path_map.get(rec_key)

            if rec_path is not None and os.path.isfile(rec_path):
                with Image.open(rec_path) as rec_img:
                    ax.imshow(rec_img.convert("RGB"))
                ax.set_title(f"Top-{col_i + 1}")
            else:
                ax.text(0.5, 0.5, "No image", ha = "center", va = "center", fontsize = 10)

            ax.set_xlabel(f"Sim = {retrieved_scores[col_i]:.4f}", fontsize = 8)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.suptitle(f"Stage1 {branch_name} Retrieval", fontsize = 14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok = True)
    plt.savefig(out_path, dpi = 300, bbox_inches = "tight")
    plt.close(fig)

# Render PCA visualization
def plot_pca_visualization(
    branch_name: str,
    projected_eeg_features: np.ndarray,
    projected_gt_features: np.ndarray,
    out_path: str
) -> None:

    # NOTE: projected_eeg and projected_gt are matched row by row,
    #       We plot them together with differnent markers and connect
    #       matched pairs.
    assert projected_eeg_features.shape[0] == projected_gt_features.shape[0], \
        "Number of EEG samples and GT samples must be the same for PCA visualization."

    # Perform PCA on the combined features to reduce to 2D
    combined_features = np.vstack([projected_eeg_features, projected_gt_features])
    pca = PCA(n_components = 2)
    pca_result = pca.fit_transform(combined_features)

    # Split back the projected EEG and GT features after PCA
    num_samples: int = projected_eeg_features.shape[0]
    eeg_pca = pca_result[:num_samples]
    gt_pca = pca_result[num_samples:]

    # Create a scatter plot with lines connecting matched pairs
    plt.figure(figsize = (8, 8))
    plt.scatter(eeg_pca[:, 0], eeg_pca[:, 1], c = "blue", label = "Projected EEG", alpha = 0.6)
    plt.scatter(gt_pca[:, 0], gt_pca[:, 1], c = "orange", label = "Projected GT", alpha = 0.6)
    for i in range(num_samples):
        plt.plot([eeg_pca[i, 0], gt_pca[i, 0]], [eeg_pca[i, 1], gt_pca[i, 1]], c = "gray", alpha = 0.5)
    plt.title(f"Stage1 {branch_name} PCA Visualization", fontsize = 14)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)

    # Save the PCA plot
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok = True)
    plt.savefig(out_path, dpi = 300, bbox_inches = "tight")
    plt.close()

# Render t-SNE visualization
def plot_tsne_visualization(
    branch_name: str,
    projected_eeg_features: np.ndarray,
    projected_gt_features: np.ndarray,
    out_path: str
) -> None:
    
    # NOTE: projected_eeg and projected_gt are matched row by row,
    #       We plot them together with differnent markers and connect
    #       matched pairs.
    assert projected_eeg_features.shape[0] == projected_gt_features.shape[0], \
        "Number of EEG samples and GT samples must be the same for t-SNE visualization."
    
    # Perform t-SNE on the combined features to reduce to 2D
    combined_features = np.vstack([projected_eeg_features, projected_gt_features])
    tsne = TSNE(n_components = 2, random_state = 42)
    tsne_result = tsne.fit_transform(combined_features)

    # Split back the projected EEG and GT features after t-SNE
    num_samples: int = projected_eeg_features.shape[0]
    eeg_tsne = tsne_result[:num_samples]
    gt_tsne = tsne_result[num_samples:]

    # Create a scatter plot with lines connecting matched pairs
    plt.figure(figsize = (8, 8))
    plt.scatter(eeg_tsne[:, 0], eeg_tsne[:, 1], c = "blue", label = "Projected EEG", alpha = 0.6)
    plt.scatter(gt_tsne[:, 0], gt_tsne[:, 1], c = "orange", label = "Projected GT", alpha = 0.6)
    for i in range(num_samples):
        plt.plot([eeg_tsne[i, 0], gt_tsne[i, 0]], [eeg_tsne[i, 1], gt_tsne[i, 1]], c = "gray", alpha = 0.5)
    plt.title(f"Stage1 {branch_name} t-SNE Visualization", fontsize = 14)
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend()
    plt.grid(True)

    # Save the t-SNE plot
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok = True)
    plt.savefig(out_path, dpi = 300, bbox_inches = "tight")
    plt.close()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = "Stage1 retrieval analysis for high-level and low-level features."
    )
    parser.add_argument("--checkpoint_path", type = str, required = True)
    parser.add_argument("--train_config_path", type = str, default = None)
    parser.add_argument("--image_set_dir", type = str, required = True)
    parser.add_argument("--split", type = str, choices = ["train", "test"], default = "test")
    parser.add_argument("--batch_size", type = int, default = 200)
    parser.add_argument("--top_k", type = int, default = 5)
    parser.add_argument("--num_samples", type = int, default = 5)
    parser.add_argument("--seed", type = int, default = 42)
    parser.add_argument("--device", type = str, default = "cuda:0")
    parser.add_argument("--out_dir", type = str, default = "./analysis")
    parser.add_argument(
        "--retrieval_feature",
        type = str,
        choices = ["high_level", "low_level", "all"],
        default = "all",
        help = "Feature branch to visualize."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.train_config_path is None:
        args.train_config_path = os.path.join(
            os.path.dirname(args.checkpoint_path),
            "train_config.json"
        )

    with open(args.train_config_path, "r", encoding = "utf-8") as f:
        train_config = json.load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dataset = EEGPreImageDataset(
        subject_ids = train_config["test_subject_ids"],
        eeg_data_dir = train_config["eeg_data_dir"],
        selected_channels = train_config["selected_channels"],
        time_window = train_config["time_window"],
        high_level_image_feature_dir = train_config["high_level_image_feature_dir"],
        low_level_image_feature_dir = train_config["low_level_image_feature_dir"],
        text_feature_dir = None,
        image_aug = train_config["image_aug"],
        high_level_aug_image_feature_dirs = train_config["high_level_aug_image_feature_dirs"],
        low_level_aug_image_feature_dirs = train_config["low_level_aug_image_feature_dirs"],
        average = True,
        _random = False,
        eeg_transform = None,
        train = args.split == "train",
        image_test_aug = train_config["image_test_aug"],
        eeg_test_aug = train_config["eeg_test_aug"],
        frozen_eeg_prior = train_config["frozen_eeg_prior"],
    )
    dataloader = DataLoader(dataset, batch_size = args.batch_size, shuffle = False)

    (
        model_high_level,
        model_low_level,
        high_level_eeg_projector,
        low_level_eeg_projector,
        high_level_img_projector,
        low_level_img_projector,
    ) = build_models(
        train_config = train_config,
        eeg_sample_points = dataset.num_sample_points,
        channels_num = dataset.channels_num,
        high_level_image_feature_dim = dataset.high_level_image_feature_dim,
        low_level_image_feature_dim = dataset.low_level_image_feature_dim,
        device = device,
        channel_names = train_config["selected_channels"] or dataset.all_channels,
    )

    checkpoint = torch.load(args.checkpoint_path, map_location = device)
    model_high_level.load_state_dict(checkpoint["model_high_level_state_dict"])
    model_low_level.load_state_dict(checkpoint["model_low_level_state_dict"])
    high_level_eeg_projector.load_state_dict(checkpoint["high_level_eeg_projector_state_dict"])
    low_level_eeg_projector.load_state_dict(checkpoint["low_level_eeg_projector_state_dict"])
    high_level_img_projector.load_state_dict(checkpoint["high_level_img_projector_state_dict"])
    low_level_img_projector.load_state_dict(checkpoint["low_level_img_projector_state_dict"])

    features = collect_embeddings(
        dataloader = dataloader,
        model_high_level = model_high_level,
        model_low_level = model_low_level,
        high_level_eeg_projector = high_level_eeg_projector,
        low_level_eeg_projector = low_level_eeg_projector,
        high_level_img_projector = high_level_img_projector,
        low_level_img_projector = low_level_img_projector,
        eeg_encoder_type = train_config["eeg_encoder_type"],
        device = device
    )

    high_sim_matrix = cosine_similarity_matrix(features["high_level_eeg"], features["high_level_img"])
    low_sim_matrix = cosine_similarity_matrix(features["low_level_eeg"], features["low_level_img"])

    image_path_map = build_image_path_map(
        image_set_dir = args.image_set_dir,
        split = args.split,
        num_objects = dataset.num_objects,
        num_images_per_object = dataset.num_images_per_object
    )

    num_samples = min(args.num_samples, high_sim_matrix.shape[0])
    sample_indices = random.sample(range(high_sim_matrix.shape[0]), num_samples)

    # Basically, you just do all
    retrieval_jobs = []
    if args.retrieval_feature in ["high_level", "all"]:
        retrieval_jobs.append((
            "High-level",
            high_sim_matrix,
            features["high_level_img"],
            features["high_level_img_raw"],
            os.path.join(args.out_dir, "stage1_high_level_retrieval.png"),
            features["high_level_eeg"],
            os.path.join(args.out_dir, "stage1_high_level_tsne.png")
        ))
    if args.retrieval_feature in ["low_level", "all"]:
        retrieval_jobs.append((
            "Low-level",
            low_sim_matrix,
            features["low_level_img"],
            features["low_level_img_raw"],
            os.path.join(args.out_dir, "stage1_low_level_retrieval.png"),
            features["low_level_eeg"],
            os.path.join(args.out_dir, "stage1_low_level_tsne.png")
        ))
    for branch_name, sim_matrix, projected_features,\
        raw_features, out_path, eeg_features, tsne_path\
        in retrieval_jobs:

        plot_branch_retrieval(
            branch_name = branch_name,
            image_path_map = image_path_map,
            object_idx_all = features["object_idx"],
            image_idx_all = features["image_idx"],
            sim_matrix = sim_matrix,
            projected_features = projected_features,
            raw_features = raw_features,
            sample_indices = sample_indices,
            top_k = args.top_k,
            out_path = out_path
        )
        print(f"[Done] Saved {branch_name.lower()} retrieval plot to: {out_path}")

        plot_tsne_visualization(
            branch_name = branch_name,
            projected_eeg_features = eeg_features,
            projected_gt_features = projected_features,
            out_path = tsne_path
        )
        print(f"[Done] Saved {branch_name.lower()} t-SNE plot to: {tsne_path}")


if __name__ == "__main__":
    main()
