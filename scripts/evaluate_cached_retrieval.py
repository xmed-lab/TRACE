#!/usr/bin/env python3
"""Re-evaluate cached embeddings for one subject; no model or GPU is required.

Each NPZ must contain high_level_eeg, high_level_img, low_level_eeg and
low_level_img: real, finite matrices with queries/gallery items in their rows.
Use the aligned features after the learned projectors; this tool does not run
encoders or projectors and applies only the requested score normalization.
Without target_index, query row i is paired with gallery row i. An optional
integer target_index vector explicitly maps queries to gallery rows. Across
seeds the query/gallery order and evaluation examples must be identical; shape
and target mapping are checked, but semantic row identity cannot be inferred.

Example:
  python scripts/evaluate_cached_retrieval.py --subject sub-08 \
      --run 2025 cache_seed2025.npz --run 42 cache_seed42.npz \
      --score_rule cosine --high_weight 1 --low_weight 1 --output results.json

NPZ files are loaded with allow_pickle=False. No PyTorch dependency is used.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone
import zipfile

import numpy as np


MATRIX_KEYS = (
    "high_level_eeg", "high_level_img", "low_level_eeg", "low_level_img"
)
BRANCHES = ("high", "low", "fusion")
METRICS = ("top1", "top5")


def validate_weights(high_weight, low_weight):
    weights = np.asarray([high_weight, low_weight], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
        raise ValueError("weights must be finite, nonnegative, and not both zero")


def _matrix(value, name):
    if value.ndim != 2 or 0 in value.shape or value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty, real numeric 2-D matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains nonfinite or float64-unrepresentable values")
    return result


def load_cache(path):
    """Load numeric arrays only and validate within-run shape/target contracts."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"{path}: expected an NPZ archive, not an NPY array")
    with archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError(f"{path}: duplicate array names in NPZ archive")
        missing = set(MATRIX_KEYS).difference(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays: {', '.join(sorted(missing))}")
        arrays = {key: _matrix(archive[key], key) for key in MATRIX_KEYS}
        high_eeg, high_img, low_eeg, low_img = (arrays[key] for key in MATRIX_KEYS)
        if high_eeg.shape[1] != high_img.shape[1] or low_eeg.shape[1] != low_img.shape[1]:
            raise ValueError("EEG and image feature dimensions must match within each branch")
        if high_eeg.shape[0] != low_eeg.shape[0] or high_img.shape[0] != low_img.shape[0]:
            raise ValueError("high/low branches must have the same query and gallery counts")
        num_queries, num_candidates = high_eeg.shape[0], high_img.shape[0]
        if "target_index" in archive.files:
            target = archive["target_index"]
            if target.ndim != 1 or target.shape[0] != num_queries or target.dtype.kind not in "iu":
                raise ValueError("target_index must be a 1-D integer array with one entry per query")
            if (target < 0).any() or (target >= num_candidates).any():
                raise ValueError("target_index contains an out-of-range gallery index")
            target = np.asarray(target, dtype=np.int64)
            target_source = "target_index"
        else:
            if num_queries != num_candidates:
                raise ValueError("paired-row ground truth requires equal query/gallery counts; supply target_index")
            target = np.arange(num_queries, dtype=np.int64)
            target_source = "paired_rows"
    return arrays, target, target_source


def _unit_rows(matrix, name):
    # Scale before squaring to avoid overflow for large finite embeddings.
    scale = np.max(np.abs(matrix), axis=1, keepdims=True)
    if (scale == 0).any():
        raise ValueError(f"{name} contains a zero row, whose normalized direction is undefined")
    scaled = matrix / scale
    return scaled / np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))


def branch_scores(eeg, images, score_rule, name):
    if score_rule not in ("cosine", "image_only"):
        raise ValueError("score_rule must be cosine or image_only")
    image_unit = _unit_rows(images, f"{name}_img")
    query = _unit_rows(eeg, f"{name}_eeg") if score_rule == "cosine" else eeg
    with np.errstate(over="ignore", invalid="ignore"):
        scores = query @ image_unit.T
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} score matrix is nonfinite; check embedding magnitudes")
    return scores


def retrieval_metrics(scores, target):
    """Percent accuracy; exact ties prefer the lower gallery row index."""
    order = np.argsort(-scores, axis=1, kind="stable")
    top1_count = int(np.count_nonzero(order[:, 0] == target))
    k = min(5, scores.shape[1])
    top5_count = int(np.count_nonzero(np.any(order[:, :k] == target[:, None], axis=1)))
    return {
        "top1": 100.0 * top1_count / len(target),
        "top5": 100.0 * top5_count / len(target),
        "top1_correct": top1_count,
        "top5_correct": top5_count,
    }


def evaluate_arrays(arrays, target, score_rule, high_weight=1.0, low_weight=1.0):
    validate_weights(high_weight, low_weight)
    high = branch_scores(arrays["high_level_eeg"], arrays["high_level_img"], score_rule, "high")
    low = branch_scores(arrays["low_level_eeg"], arrays["low_level_img"], score_rule, "low")
    with np.errstate(over="ignore", invalid="ignore"):
        fusion = high_weight * high + low_weight * low
    if not np.isfinite(fusion).all():
        raise ValueError("fused score matrix is nonfinite; check weights and embedding magnitudes")
    return {name: retrieval_metrics(scores, target)
            for name, scores in zip(BRANCHES, (high, low, fusion))}


def summarize_runs(runs):
    """Aggregate unrounded per-seed percentages; sample SD uses ddof=1."""
    if not runs:
        raise ValueError("at least one run is required")
    summary = {}
    for branch in BRANCHES:
        summary[branch] = {}
        for metric in METRICS:
            values = np.asarray([run["metrics"][branch][metric] for run in runs], dtype=np.float64)
            summary[branch][metric] = {
                "mean": float(np.mean(values)),
                "sample_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n": len(values),
            }
    return summary


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_runs(subject, run_specs, score_rule, high_weight=1.0, low_weight=1.0):
    validate_weights(high_weight, low_weight)
    if score_rule not in ("cosine", "image_only"):
        raise ValueError("score_rule must be cosine or image_only")
    if not subject.strip():
        raise ValueError("subject must not be empty")
    if not run_specs:
        raise ValueError("at least one --run SEED PATH is required")
    seen_seeds, seen_files, runs = set(), set(), []
    reference_shapes = reference_target = None
    for seed_label, filename in run_specs:
        try:
            seed = int(seed_label)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"seed must be an integer: {seed_label}") from exc
        if seed < 0 or seed in seen_seeds:
            raise ValueError(f"seed must be nonnegative and unique: {seed_label}")
        seen_seeds.add(seed)
        path = Path(filename).expanduser().resolve(strict=True)
        stat = path.stat()
        file_identity = (stat.st_dev, stat.st_ino)
        if not path.is_file() or file_identity in seen_files:
            raise ValueError(f"each run must use a different regular input file: {path}")
        seen_files.add(file_identity)
        arrays, target, target_source = load_cache(path)
        shapes = {key: list(value.shape) for key, value in arrays.items()}
        if reference_shapes is None:
            reference_shapes, reference_target = shapes, target
        elif shapes != reference_shapes or not np.array_equal(target, reference_target):
            raise ValueError("all seeds must have identical array shapes and target_index mappings")
        runs.append({
            "seed": seed,
            "input_path": str(path),
            "input_sha256": _sha256(path),
            "input_size_bytes": stat.st_size,
            "array_shapes": shapes,
            "num_queries": len(target),
            "num_candidates": arrays["high_level_img"].shape[0],
            "ground_truth_source": target_source,
            "target_index": target.tolist(),
            "metrics": evaluate_arrays(arrays, target, score_rule, high_weight, low_weight),
        })
    return {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Cached-embedding retrieval evaluation.",
        "subject": subject.strip(),
        "score_rule": score_rule,
        "branch_formula": "cosine(eeg, image)" if score_rule == "cosine" else "eeg @ L2_normalize(image).T",
        "fusion_formula": "high_weight * high_score + low_weight * low_score",
        "weights": {"high": high_weight, "low": low_weight},
        "metric_unit": "percent",
        "top5_k": min(5, runs[0]["num_candidates"]),
        "tie_policy": "Equal scores are ordered by ascending gallery row index.",
        "normalization_policy": "Float64; zero rows on normalized sides are rejected.",
        "evaluation_assumption": "All runs represent one subject and identical ordered query/gallery examples; semantic row identity is not verified.",
        "std_definition": "Sample standard deviation across seeds (ddof=1); null for n<2; no rounding before aggregation.",
        "seed_count": len(runs),
        "runs": runs,
        "summary": summarize_runs(runs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="One subject identifier shared by all runs")
    parser.add_argument("--run", action="append", nargs=2, metavar=("SEED", "PATH"), required=True,
                        help="Integer training seed and NPZ path; repeat for each seed")
    parser.add_argument("--score_rule", choices=("cosine", "image_only"), required=True)
    parser.add_argument("--high_weight", type=float, default=1.0)
    parser.add_argument("--low_weight", type=float, default=1.0)
    parser.add_argument("--output", required=True, type=Path, help="Output JSON path")
    args = parser.parse_args(argv)
    temporary_path = None
    try:
        report = evaluate_runs(args.subject, args.run, args.score_rule, args.high_weight, args.low_weight)
        output = args.output.expanduser().resolve()
        if any(output == Path(run["input_path"]) or
               (output.exists() and output.samefile(run["input_path"])) for run in report["runs"]):
            raise ValueError("output must not overwrite an input NPZ")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary_path, output)
        temporary_path = None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"Saved {report['seed_count']} seed(s) for {report['subject']} to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
