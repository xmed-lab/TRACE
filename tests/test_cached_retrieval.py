"""CPU tests with synthetic embeddings; these are not experiment results."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_cached_retrieval.py"
SPEC = importlib.util.spec_from_file_location("cached_retrieval", SCRIPT)
retrieval = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(retrieval)


def identity_cache(n=3):
    return {key: np.eye(n) for key in retrieval.MATRIX_KEYS}


class CachedRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def save_cache(self, name="cache.npz", **arrays):
        path = self.root / name
        np.savez(path, **(arrays or identity_cache()))
        return path

    def test_fusion_changes_but_individual_rankings_do_not(self):
        # The high branch's larger query norm outweighs the low branch only
        # under image_only scoring. Both rules preserve each branch's ranking.
        arrays = {
            "high_level_eeg": np.array([[10.0, 0.0]]),
            "high_level_img": np.array([[0.6, 0.8], [0.0, 1.0]]),
            "low_level_eeg": np.array([[1.0, 0.0]]),
            "low_level_img": np.array([[0.0, 1.0], [1.0, 0.0]]),
        }
        target = np.array([0])
        cosine = retrieval.evaluate_arrays(arrays, target, "cosine")
        image_only = retrieval.evaluate_arrays(arrays, target, "image_only")
        self.assertEqual(cosine["high"], image_only["high"])
        self.assertEqual(cosine["low"], image_only["low"])
        self.assertEqual(cosine["fusion"]["top1"], 0.0)
        self.assertEqual(image_only["fusion"]["top1"], 100.0)
        self.assertEqual(cosine["fusion"]["top5"], 100.0)

    def test_known_sample_standard_deviation(self):
        # Statistical fixture only: verify n-1, not a population SD or SEM.
        values = [84.5, 84.0, 85.5, 83.0, 84.0]
        runs = [{"metrics": {branch: {"top1": value, "top5": 100.0}
                              for branch in retrieval.BRANCHES}} for value in values]
        summary = retrieval.summarize_runs(runs)["fusion"]["top1"]
        self.assertAlmostEqual(summary["mean"], 84.2)
        self.assertAlmostEqual(summary["sample_std"], np.sqrt(0.825))
        self.assertEqual(round(summary["sample_std"], 2), 0.91)
        self.assertEqual(summary["n"], 5)

    def test_cli_writes_provenance_and_single_seed_null_std(self):
        path = self.save_cache()
        output = self.root / "results.json"
        with contextlib.redirect_stdout(io.StringIO()):
            result = retrieval.main(["--subject", "sub-08", "--run", "42", str(path),
                                     "--score_rule", "cosine", "--output", str(output)])
        self.assertEqual(result, 0)
        report = json.loads(output.read_text())
        self.assertEqual(report["subject"], "sub-08")
        self.assertEqual(report["weights"], {"high": 1.0, "low": 1.0})
        self.assertEqual(report["top5_k"], 3)
        self.assertEqual(report["runs"][0]["ground_truth_source"], "paired_rows")
        self.assertEqual(report["runs"][0]["target_index"], [0, 1, 2])
        self.assertEqual(report["runs"][0]["input_path"], str(path.resolve()))
        self.assertEqual(len(report["runs"][0]["input_sha256"]), 64)
        self.assertIsNone(report["summary"]["fusion"]["top1"]["sample_std"])
        self.assertEqual(report["summary"]["fusion"]["top1"]["mean"], 100.0)

    def test_multiple_seeds_and_explicit_targets(self):
        arrays = identity_cache()
        arrays["target_index"] = np.array([2, 1, 0], dtype=np.int64)
        first = self.save_cache("first.npz", **arrays)
        second = self.save_cache("second.npz", **arrays)
        report = retrieval.evaluate_runs("sub-08", [(42, first), (2025, second)], "image_only", 0, 2)
        self.assertEqual(report["seed_count"], 2)
        self.assertEqual(report["runs"][0]["ground_truth_source"], "target_index")
        self.assertAlmostEqual(report["summary"]["fusion"]["top1"]["mean"], 100 / 3)
        self.assertEqual(report["summary"]["fusion"]["top1"]["sample_std"], 0.0)

    def test_cli_requires_explicit_score_rule(self):
        path = self.save_cache()
        output = self.root / "missing-rule.json"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            retrieval.main(["--subject", "sub-08", "--run", "42", str(path), "--output", str(output)])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(output.exists())

    def test_invalid_weights_and_duplicate_runs(self):
        first, second = self.save_cache("first.npz"), self.save_cache("second.npz")
        for weights in [(float("nan"), 1), (1, float("inf")), (-1, 1), (0, 0)]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                retrieval.evaluate_runs("s", [(42, first)], "cosine", *weights)
        for specs in [[("1", first), ("01", second)], [(1, first), (2, first)]]:
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                retrieval.evaluate_runs("s", specs, "cosine")
        alias = self.root / "alias.npz"
        alias.symlink_to(first)
        with self.assertRaises(ValueError):
            retrieval.evaluate_runs("s", [(1, first), (2, alias)], "cosine")

    def test_rejects_invalid_arrays_and_targets(self):
        cases = []
        missing = identity_cache()
        del missing["low_level_img"]
        cases.append(missing)
        for bad in [np.ones((2, 3)), np.ones((3, 4)), np.ones((3,)),
                    np.empty((0, 3)), np.full((3, 3), np.nan),
                    np.full((3, 3), np.inf), np.ones((3, 3), dtype=complex),
                    np.ones((3, 3), dtype=object)]:
            case = identity_cache()
            case["high_level_eeg"] = bad
            cases.append(case)
        for bad_target in [np.array([0, 1]), np.array([0.0, 1.0, 2.0]),
                           np.array([0, 1, 3]), np.array([0, -1, 2])]:
            cases.append({**identity_cache(), "target_index": bad_target})
        for i, arrays in enumerate(cases):
            with self.subTest(case=i), self.assertRaises(ValueError):
                retrieval.load_cache(self.save_cache(f"invalid_{i}.npz", **arrays))

    def test_non_square_gallery_requires_explicit_target(self):
        arrays = identity_cache()
        arrays["high_level_eeg"] = arrays["high_level_eeg"][:1]
        arrays["low_level_eeg"] = arrays["low_level_eeg"][:1]
        with self.assertRaises(ValueError):
            retrieval.load_cache(self.save_cache("no-target.npz", **arrays))
        arrays["target_index"] = np.array([0])
        loaded, target, _ = retrieval.load_cache(self.save_cache("with-target.npz", **arrays))
        self.assertEqual(retrieval.evaluate_arrays(loaded, target, "cosine")["fusion"]["top1"], 100)

    def test_rejects_inconsistent_seed_shapes_or_mapping(self):
        first = self.save_cache("first.npz")
        different_shape = self.save_cache("shape.npz", **identity_cache(4))
        different_target = self.save_cache("target.npz", **identity_cache(), target_index=np.array([2, 1, 0]))
        for second in (different_shape, different_target):
            with self.subTest(path=second), self.assertRaises(ValueError):
                retrieval.evaluate_runs("s", [(1, first), (2, second)], "cosine")

    def test_rejects_duplicate_archive_keys_and_npy_input(self):
        path = self.save_cache()
        with zipfile.ZipFile(path, "r") as archive:
            duplicate = archive.read("high_level_eeg.npy")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("high_level_eeg.npy", duplicate)
        with self.assertRaises(ValueError):
            retrieval.load_cache(path)
        npy = self.root / "array.npy"
        np.save(npy, np.eye(3))
        with self.assertRaises(ValueError):
            retrieval.load_cache(npy)

    def test_zero_normalized_rows_and_score_overflow_are_rejected(self):
        with self.assertRaises(ValueError):
            retrieval.branch_scores(np.zeros((1, 2)), np.ones((2, 2)), "cosine", "high")
        with self.assertRaises(ValueError):
            retrieval.branch_scores(np.ones((1, 2)), np.zeros((2, 2)), "image_only", "high")
        large = np.full((1, 4), np.finfo(np.float64).max)
        self.assertTrue(np.isfinite(retrieval.branch_scores(large, large, "cosine", "high")).all())
        with self.assertRaises(ValueError):
            retrieval.branch_scores(large, large, "image_only", "high")

    def test_ties_use_gallery_order(self):
        scores = np.ones((1, 6))
        self.assertEqual(retrieval.retrieval_metrics(scores, np.array([5]))["top5"], 0)
        self.assertEqual(retrieval.retrieval_metrics(scores, np.array([0]))["top1"], 100)


if __name__ == "__main__":
    unittest.main()
