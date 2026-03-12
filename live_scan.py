import time
import logging

from sensors.camera_capture import CameraCapture
from slam.orb_slam import ORBSLAM
from geometry.point_cloud import PointCloudManager
from viewer.viewer import Viewer

logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("HybridNeRF")

# ── Initialise all components ONCE outside the loop ──────────────────────────
camera = CameraCapture()
slam = ORBSLAM()
pointcloud = PointCloudManager()
viewer = Viewer()          # Window created here — NOT inside the loop

logger.info("Pipeline started. Press Ctrl+C to stop.")

try:
    while True:
        frame = camera.get_frame()

        if frame is None:
            logger.warning("No frame received — stopping.")
            break

        result = slam.process_frame(frame)

        if result is not None:
            pts1, pts2 = result
            pointcloud.update(pts1, pts2)

        points = pointcloud.get_points()

        if len(points):
            logger.info("Point cloud updated with %d points", len(points))

        # ── Viewer updated, NOT recreated ─────────────────────────────────────
        viewer.update(points)

        time.sleep(0.03)

except KeyboardInterrupt:
    logger.info("Interrupted by user.")

finally:
    camera.release()
    viewer.close()
    logger.info("Pipeline stopped cleanly.")
