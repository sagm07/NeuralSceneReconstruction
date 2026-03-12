import cv2
import numpy as np


def build_projection(K, R, t):
    """Build a 3x4 camera projection matrix  P = K [ R | t ]."""
    Rt = np.hstack((R, t))
    return K @ Rt


def triangulate(P1, P2, pts1, pts2):
    """
    Triangulate 3D points from two projection matrices and 2D correspondences.

    Args:
        P1, P2      : 3x4 projection matrices
        pts1, pts2  : Nx2 matched points

    Returns:
        Nx3 array of 3D world points (points behind the camera filtered out)
    """
    points_4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)

    # Convert from homogeneous
    points_3d = (points_4d[:3] / points_4d[3]).T

    # Keep only points in front of both cameras (positive Z)
    valid = points_3d[:, 2] > 0
    return points_3d[valid]
