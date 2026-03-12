import cv2
import numpy as np


def estimate_pose(pts1, pts2, K):
    """
    Estimate relative camera pose between two frames.

    Args:
        pts1, pts2  : matched keypoint coordinates (Nx2 float32)
        K           : camera intrinsic matrix (3x3)

    Returns:
        R (3x3), t (3x1)  — rotation and translation of frame 2 w.r.t. frame 1
        Returns (None, None) if estimation fails.
    """
    if pts1 is None or len(pts1) < 8:
        return None, None

    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0
    )

    if E is None:
        return None, None

    inliers, R, t, _ = cv2.recoverPose(E, pts1, pts2, K, mask=mask)

    if inliers < 8:
        return None, None

    return R, t
