"""
main.py — Visual SLAM reconstruction pipeline

Flow:
    Camera → Feature Extraction → Feature Matching
    → Pose Estimation → Triangulation → Point Cloud → Viewer
"""

import time
import logging
import numpy as np

from sensors.camera           import Camera
from vision.features          import FeatureExtractor
from vision.matching          import Matcher
from vision.pose              import estimate_pose
from vision.triangulation     import build_projection, triangulate
from mapping.pointcloud       import PointCloud
from viewer.viewer            import Viewer
from utils.config             import K, CAMERA_ID, FRAME_DELAY, IMG_WIDTH, IMG_HEIGHT

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("HybridSLAM")

# ── Initialise components ONCE ────────────────────────────────────────────────
camera    = Camera(CAMERA_ID)
extractor = FeatureExtractor()
matcher   = Matcher()
cloud     = PointCloud()
viewer    = Viewer()

# Reference frame — stored from previous iteration
prev_kp   = None
prev_desc = None

# Cumulative camera pose (starts at identity)
R_total = np.eye(3)
t_total = np.zeros((3, 1))

# First projection matrix P0 = K [ I | 0 ]
P0 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))

logger.info("Pipeline started — press Ctrl+C to stop.")

try:
    while True:
        frame = camera.get_frame()
        if frame is None:
            logger.warning("No frame received — stopping.")
            break

        # ── 1. Extract features ───────────────────────────────────────────────
        kp, desc = extractor.extract(frame)

        # ── 2. Match against previous frame ──────────────────────────────────
        if prev_kp is not None and prev_desc is not None:
            pts1, pts2 = matcher.match(prev_kp, prev_desc, kp, desc)

            if pts1 is not None:
                # ── 3. Pose estimation ────────────────────────────────────────
                R, t = estimate_pose(pts1, pts2, K)

                if R is not None:
                    # ── 4. Update cumulative pose ─────────────────────────────
                    R_total = R @ R_total
                    t_total = t_total + R_total.T @ t

                    # ── 5. Build projection matrices for this pair ────────────
                    P1 = P0                                        # reference
                    P2 = build_projection(K, R, t)                # current

                    # ── 6. Triangulate real 3D points ─────────────────────────
                    pts3d = triangulate(P1, P2, pts1, pts2)

                    # ── 7. Accumulate into the map ────────────────────────────
                    cloud.add(pts3d)
                    logger.info(
                        "Points in map: %d  |  new this frame: %d",
                        cloud.size(), len(pts3d)
                    )

        # ── 8. Render ─────────────────────────────────────────────────────────
        viewer.update(cloud.get())

        # Advance reference frame
        prev_kp   = kp
        prev_desc = desc

        time.sleep(FRAME_DELAY)

except KeyboardInterrupt:
    logger.info("Interrupted by user.")

finally:
    camera.release()
    viewer.close()
    logger.info("Pipeline stopped cleanly.")
