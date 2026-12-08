"""Synthetic and mocked-input tests; no HST metrics are produced by these tests."""

import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts import evaluate_hst_ransac as evaluation
from src.pnp import solve_pnp
from src.pnp_ransac import RansacConfig, refine_ransac, solve_ransac


class PoseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.model = rng.uniform(-2, 2, (37, 3))
        self.K = np.array([[512., 0, 512], [0, 512, 512], [0, 0, 1]])
        self.rvec = np.array([0.13, -0.24, 0.2])
        self.tvec = np.array([0.3, -0.2, 10.])
        self.rotation = cv2.Rodrigues(self.rvec)[0]
        self.xy = cv2.projectPoints(self.model, self.rvec, self.tvec, self.K, None)[0].reshape(37, 2)
        self.config = RansacConfig(4.0, 300, 0.99)

    def test_exact_correspondences(self):
        base = solve_pnp(self.xy, self.model, self.K)
        robust = solve_ransac(self.xy, self.model, self.K, self.config)
        lm = refine_ransac(self.xy, self.model, self.K, robust)
        self.assertEqual(len(robust.inliers), 37)
        for R, t in (base, robust.pose(), lm.pose()):
            np.testing.assert_allclose(R, self.rotation, atol=1e-5)
            np.testing.assert_allclose(t, self.tvec, atol=1e-5)

    def test_ransac_rejects_outliers_and_lm_keeps_seed(self):
        xy = self.xy.copy()
        xy[:9] += [80, -110]
        cv2.setRNGSeed(42)
        robust = solve_ransac(xy, self.model, self.K, self.config)
        self.assertIsNotNone(robust)
        np.testing.assert_array_equal(np.sort(robust.inliers), np.arange(9, 37))
        rvec, tvec = robust.rvec.copy(), robust.tvec.copy()
        lm = refine_ransac(xy, self.model, self.K, robust)
        np.testing.assert_array_equal(rvec, robust.rvec)
        np.testing.assert_array_equal(tvec, robust.tvec)
        baseline_error = np.linalg.norm(solve_pnp(xy, self.model, self.K)[1] - self.tvec)
        self.assertLess(np.linalg.norm(lm.pose()[1] - self.tvec), baseline_error)

    def test_no_consensus_and_bad_input(self):
        with patch.object(cv2, "solvePnPRansac", return_value=(False, None, None, None)):
            self.assertIsNone(solve_ransac(self.xy, self.model, self.K, self.config))
        with self.assertRaises(ValueError):
            solve_ransac(self.xy[:-1], self.model, self.K, self.config)
        with self.assertRaises(ValueError):
            RansacConfig(4, 100, 1)

    def test_failures_count_against_coverage(self):
        cache = evaluation.Cache(
            np.array(["good", "missed", "invalid"]), np.array(["v:0", "v:1", "v:2"]),
            np.stack([self.xy] * 3), np.array(["ok", "no_detection", "invalid_keypoints"]),
            np.stack([self.rotation] * 3), np.stack([self.tvec] * 3), self.model, self.K, {},
        )
        rows = evaluation.compare(cache, self.config)
        for method in evaluation.METHODS:
            cohort = [r for r in rows if r["method"] == method]
            stats = evaluation.summary(cohort)
            self.assertEqual(stats["success_rate"], 1 / 3)
            self.assertEqual(stats["failed_or_over_1m_10deg"], 2)
            self.assertTrue(all(r["runtime_ms"] is None for r in cohort[1:]))

    def test_cache_tune_and_test_with_mock_detector(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            raw = base / "raw"
            raw.mkdir()
            dataset = base / "processed"
            weights = base / "best.pt"
            weights.write_bytes(b"fixture, not a checkpoint")
            evaluation.write_json(raw / "_CameraIntrinsicMatrix.json", self.K.tolist())
            evaluation.write_json(raw / "_HST_Keypoints.json",
                                  [dict(zip("XYZ", row.tolist())) for row in self.model])
            flip = np.diag([1., -1., -1.])
            relative = np.eye(4)
            relative[:3, :3] = (flip @ self.rotation).T
            relative[3, :3] = flip @ self.tvec

            def metadata_matrix(m):
                return {f"M{i+1}{j+1}": m[i, j] for i in range(4) for j in range(4)}
            frames = [
                {"ImagePath": f"folder/fixture{i}.png",
                 "CameraTransform": metadata_matrix(np.eye(4)),
                 "TargetTransform": metadata_matrix(relative),
                 "TargetKeypoints": [dict(X=x, Y=y) for x, y in self.xy]}
                for i in range(4)
            ]
            evaluation.write_json(raw / "source_metadata.json", {"Frames": frames})
            for split, names in (("val", ["fixture0", "fixture1"]),
                                 ("test", ["fixture2", "renamed"])):
                folder = dataset / "images" / split
                folder.mkdir(parents=True)
                for name in names:
                    (folder / f"{name}.png").touch()
            evaluation.write_json(dataset / "filename_map.json",
                                  {"renamed": {"metadata": "source_metadata.json", "frame_index": 3}})

            def mock_predict(source, **kwargs):
                for path in sorted(Path(source).glob("*.png")):
                    coord = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: self.xy))
                    yield SimpleNamespace(path=str(path), keypoints=None if path.stem == "renamed"
                                          else SimpleNamespace(xy=[coord]))
            fake_ultralytics = SimpleNamespace(__version__="fixture",
                                               YOLO=lambda _: SimpleNamespace(predict=mock_predict))

            def cli(*args):
                with patch.object(sys, "argv", ["evaluate_hst_ransac", *map(str, args)]):
                    evaluation.main()

            with (patch.dict(sys.modules, {"ultralytics": fake_ultralytics}),
                  patch.object(evaluation, "COUNT", 2),
                  contextlib.redirect_stdout(io.StringIO())):
                for split in ("val", "test"):
                    cli("cache", "--split", split, "--raw", raw, "--dataset", dataset,
                        "--weights", weights, "--output", base / f"{split}.npz")
                choice = base / "selection.json"
                cli("tune", "--cache", base / "val.npz", "--output", choice)
                with self.assertRaisesRegex(ValueError, "Invalid val cache"):
                    cli("tune", "--cache", base / "test.npz", "--output", base / "wrong.json")
                output = base / "results"
                cli("evaluate", "--cache", base / "test.npz", "--selection", choice, "--output", output)
                report = evaluation.read_json(output / "report.json")
                self.assertEqual(len(evaluation.read_json(choice)["sweep"]), 45)
                self.assertEqual(len(report["comparisons"]), 3)
                for stats in report["metrics"].values():
                    self.assertEqual(stats["success_rate"], 0.5)
                    self.assertLess(stats["p90_translation_m"], 1e-5)
                with (output / "per_image.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 6)
                selected = evaluation.read_json(choice)
                selected["validation_source_ids"][0] = "source_metadata.json:3"
                evaluation.write_json(choice, selected)
                with self.assertRaisesRegex(ValueError, "must not share"):
                    cli("evaluate", "--cache", base / "test.npz", "--selection", choice,
                        "--output", base / "overlap")


if __name__ == "__main__":
    unittest.main()
