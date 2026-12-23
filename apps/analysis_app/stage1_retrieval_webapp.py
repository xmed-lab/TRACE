# WEBAPP FOR RETRIEVAL ANALYSIS OF STAGE1 MODELS

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_file
from torch.utils.data import DataLoader

from module.dataset import EEGPreImageDataset
from apps.analysis_app.stage1_retrieval_analysis import (
    build_image_path_map,
    build_models,
    collect_embeddings,
    cosine_similarity_matrix,
    seed_everything,
)

# State class to hold all necessary data for the web app
class RetrievalWebAppState:
    def __init__(self) -> None:
        self.image_items: list[dict[str, Any]] = []
        self.key_to_query_index: dict[str, int] = {}
        self.gallery_index_to_key: dict[int, str] = {}
        self.key_to_gallery_index: dict[str, int] = {}
        self.key_to_path: dict[str, str] = {}
        self.high_sim_matrix: np.ndarray | None = None
        self.low_sim_matrix: np.ndarray | None = None

# Utility function to create a unique key for each (object_idx, image_idx) pair
def make_key(object_idx: int, image_idx: int) -> str:
    return f"{object_idx}-{image_idx}"

# Utility function to get top-k indices and scores from a similarity row
def topk_with_scores(similarity_row: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    top_k = min(top_k, similarity_row.shape[0])
    topk_indices = np.argsort(similarity_row)[-top_k:][::-1]
    topk_scores = similarity_row[topk_indices]
    return topk_indices, topk_scores

# Function to build the state by loading models, datasets,
# and precomputing similarity matrices
def build_state(args: argparse.Namespace) -> RetrievalWebAppState:

    # set random seed for reproducibility
    seed_everything(args.seed)

    # read training configuration
    with open(args.train_config_path, "r", encoding = "utf-8") as file:
        train_config = json.load(file)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -> build dataset and dataloader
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

    # -> build models and load checkpoint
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

    # -> collect features and compute similarity matrices
    features = collect_embeddings(
        dataloader = dataloader,
        model_high_level = model_high_level,
        model_low_level = model_low_level,
        high_level_eeg_projector = high_level_eeg_projector,
        low_level_eeg_projector = low_level_eeg_projector,
        high_level_img_projector = high_level_img_projector,
        low_level_img_projector = low_level_img_projector,
        eeg_encoder_type = train_config["eeg_encoder_type"],
        device = device,
    )

    # [OPTIONAL] Save features to a file for later use
    if args.save_features_path is not None:
        # Numeric NPZ is consumed by scripts/evaluate_cached_retrieval.py.
        os.makedirs(os.path.dirname(os.path.abspath(args.save_features_path)), exist_ok = True)
        with open(args.save_features_path, "wb") as f:
            np.savez_compressed(f, **features)
        print(f"Features saved to {args.save_features_path}")

    high_sim_matrix = cosine_similarity_matrix(features["high_level_eeg"], features["high_level_img"])
    low_sim_matrix = cosine_similarity_matrix(features["low_level_eeg"], features["low_level_img"])

    # -> build image path mapping
    image_path_map = build_image_path_map(
        image_set_dir = args.image_set_dir,
        split = args.split,
        num_objects = dataset.num_objects,
        num_images_per_object = dataset.num_images_per_object,
    )

    # -> build the web app state
    state = RetrievalWebAppState()
    # set similarity matrices in state for later retrieval
    state.high_sim_matrix = high_sim_matrix
    state.low_sim_matrix = low_sim_matrix

    # build query index mapping based on the order of features
    for gallery_index, (object_idx, image_idx) in enumerate(zip(features["object_idx"], features["image_idx"])):
        key = make_key(int(object_idx), int(image_idx))
        if key not in state.key_to_query_index:
            state.key_to_query_index[key] = gallery_index
            state.gallery_index_to_key[gallery_index] = key
            state.key_to_gallery_index[key] = gallery_index

    # randomly sample a subset of images to display in the gallery
    image_keys = list(image_path_map.keys())

    # build image items for the web app gallery
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for object_idx, image_idx in image_keys:
        key = make_key(object_idx, image_idx)
        image_path = image_path_map[(object_idx, image_idx)]
        if not os.path.isabs(image_path):
            image_path = os.path.abspath(os.path.join(project_root, image_path))
        state.key_to_path[key] = image_path
        state.image_items.append({
            "key": key,
            "url": f"/image/{key}",
        })

    return state

# Function to create the Flask app and define routes
def create_app(args: argparse.Namespace) -> Flask:

    # get necessary data/states
    state = build_state(args)
    app = Flask(__name__, template_folder = "templates", static_folder = "static")

    @app.route("/")
    def home() -> str:
        return render_template(
            "stage1_retrieval_webapp.html",
            default_top_k = args.default_top_k,
            default_w_high = args.default_w_high,
            default_w_low = args.default_w_low,
        )

    @app.route("/api/images")
    def get_images() -> Any:
        offset = int(request.args.get("offset", 0))
        limit = int(request.args.get("limit", 200))
        end = min(offset + limit, len(state.image_items))
        return jsonify({
            "items": state.image_items[offset:end],
            "total": len(state.image_items),
        })

    @app.route("/image/<key>")
    def get_image(key: str) -> Any:
        image_path = state.key_to_path.get(key)
        if image_path is None:
            return jsonify({"error": "unknown key"}), 404
        if not os.path.isfile(image_path):
            return jsonify({"error": f"missing file: {image_path}"}), 404
        return send_file(image_path)

    @app.route("/api/retrieve", methods = ["POST"])
    def retrieve() -> Any:
        payload = request.get_json(force = True)
        key = payload["key"]
        top_k = int(payload.get("top_k", args.default_top_k))
        w_high = float(payload.get("w_high", args.default_w_high))
        w_low = float(payload.get("w_low", args.default_w_low))

        if key not in state.key_to_query_index:
            return jsonify({"error": f"key not found in query index: {key}"}), 404

        query_index = state.key_to_query_index[key]
        high_indices, high_scores = topk_with_scores(state.high_sim_matrix[query_index], top_k)
        low_indices, low_scores = topk_with_scores(state.low_sim_matrix[query_index], top_k)

        mixed_scores: dict[int, float] = {}

        for idx, score in zip(high_indices, high_scores):
            mixed_scores[int(idx)] = mixed_scores.get(int(idx), 0.0) + w_high * float(score)
        for idx, score in zip(low_indices, low_scores):
            mixed_scores[int(idx)] = mixed_scores.get(int(idx), 0.0) + w_low * float(score)

        sorted_items = sorted(mixed_scores.items(), key = lambda kv: kv[1], reverse = True)

        results = []
        for gallery_index, score in sorted_items:
            gallery_key = state.gallery_index_to_key.get(gallery_index)
            if gallery_key is None:
                continue
            results.append({
                "key": gallery_key,
                "score": float(score),
                "url": f"/image/{gallery_key}",
            })

        return jsonify({
            "query_key": key,
            "top_k": top_k,
            "weights": {
                "high": w_high,
                "low": w_low,
            },
            "results": results,
        })

    @app.route("/api/retrieve_topk_accuracy", methods = ["POST"])
    def retrieve_topk_accuracy() -> Any:
        payload = request.get_json(force = True)
        w_high = float(payload.get("w_high", args.default_w_high))
        w_low = float(payload.get("w_low", args.default_w_low))

        weighted_sim_matrix = (
            w_high * state.high_sim_matrix
            + w_low * state.low_sim_matrix
        )

        top1_hits = 0
        top5_hits = 0
        total = len(state.key_to_query_index)
        top5_k = min(5, weighted_sim_matrix.shape[1])

        for key, query_index in state.key_to_query_index.items():
            gallery_index = state.key_to_gallery_index.get(key)
            if gallery_index is None:
                continue
            weighted_ordering = np.argsort(weighted_sim_matrix[query_index])[::-1]
            if weighted_ordering[0] == gallery_index:
                top1_hits += 1
            if np.any(weighted_ordering[:top5_k] == gallery_index):
                top5_hits += 1

        if total == 0:
            return jsonify({"error": "no query samples available"}), 400

        top1_acc = top1_hits / total
        top5_acc = top5_hits / total
        return jsonify({
            "top1_acc": float(top1_acc),
            "top5_acc": float(top5_acc),
            "total": total,
            "weights": {
                "high": w_high,
                "low": w_low,
            },
        })

    return app

# Argument parser
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = "Flask web app for stage1 mixed retrieval analysis.")
    parser.add_argument("--checkpoint_path", type = str, required = True)
    parser.add_argument("--train_config_path", type = str, default = None)
    parser.add_argument("--image_set_dir", type = str, required = True)
    parser.add_argument("--split", type = str, choices = ["train", "test"], default = "test")
    parser.add_argument("--batch_size", type = int, default = 200)
    parser.add_argument("--seed", type = int, default = 42)
    parser.add_argument("--device", type = str, default = "cuda:0")

    parser.add_argument("--default_top_k", type = int, default = 10)
    parser.add_argument("--default_w_high", type = float, default = 1.0)
    parser.add_argument("--default_w_low", type = float, default = 1.0)

    parser.add_argument("--host", type = str, default = "0.0.0.0")
    parser.add_argument("--port", type = int, default = 6480)
    parser.add_argument("--debug", action = "store_true")

    # NEW: save 'features' to a file for later use
    # should save a [pickle] with a dict containing:
    # 'high_level_eeg', 'low_level_eeg', 'high_level_img', 'low_level_img',
    # 'high_level_img_raw', 'low_level_img_raw', 'object_idx', 'image_idx'
    parser.add_argument("--save_features_path", type = str, default = None, help = "Path to save numeric NPZ features for CPU retrieval evaluation")

    # if train_config_path is not provided,
    # assume it's in the same directory as checkpoint_path
    args = parser.parse_args()
    if args.train_config_path is None:
        args.train_config_path = os.path.join(os.path.dirname(args.checkpoint_path), "train_config.json")
    
    return args

# Main function to run the app
def main() -> None:
    args = parse_args()
    app = create_app(args)
    app.run(host = args.host, port = args.port, debug = args.debug)

# Entry
if __name__ == "__main__":
    main()
