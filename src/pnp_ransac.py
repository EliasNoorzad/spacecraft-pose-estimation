"""Optional RANSAC and inlier-only refinement for the HST pose experiment."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RansacConfig:
    reprojection_px: float
    iterations: int
    confidence: float

    def __post_init__(self):
        if not np.isfinite(self.reprojection_px) or self.reprojection_px <= 0:
            raise ValueError("Reprojection threshold must be positive and finite")
        if type(self.iterations) is not int or self.iterations < 1:
            raise ValueError("Iterations must be a positive integer")
        if not 0 < self.confidence < 1:
            raise ValueError("Confidence must lie strictly between zero and one")


@dataclass(frozen=True)
class RansacPose:
    rvec: np.ndarray
    tvec: np.ndarray
    inliers: np.ndarray

    def pose(self):
        rotation, _ = cv2.Rodrigues(self.rvec)
        return rotation, self.tvec.reshape(3)


def _inputs(points_2d, points_3d, camera_matrix):
    arrays = tuple(np.ascontiguousarray(a, dtype=np.float64)
                   for a in (points_2d, points_3d, camera_matrix))
    if tuple(a.shape for a in arrays) != ((37, 2), (37, 3), (3, 3)):
        raise ValueError("Expected 37 matched points and a 3×3 camera matrix")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("PnP inputs must be finite")
    return arrays


def solve_ransac(points_2d, points_3d, camera_matrix, config):
    """Fit on all 37 predicted correspondences, with EPnP as the RANSAC solver."""
    image, model, K = _inputs(points_2d, points_3d, camera_matrix)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        model, image, K, None,
        iterationsCount=config.iterations,
        reprojectionError=config.reprojection_px,
        confidence=config.confidence,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 4:
        return None
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    return RansacPose(rvec, tvec, inliers.reshape(-1))


def refine_ransac(points_2d, points_3d, camera_matrix, estimate):
    """Refine the same RANSAC fit on its inliers, leaving the seed pose intact."""
    image, model, K = _inputs(points_2d, points_3d, camera_matrix)
    ids = estimate.inliers
    rvec, tvec = cv2.solvePnPRefineLM(
        model[ids], image[ids], K, None,
        estimate.rvec.copy(), estimate.tvec.copy(),
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1e-6),
    )
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return None
    return RansacPose(rvec, tvec, ids)
