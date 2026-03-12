import numpy as np

# ── Camera intrinsics ─────────────────────────────────────────────────────────
# Approximate values for a typical webcam (640×480).
# For best results calibrate your camera with cv2.calibrateCamera()
# and replace these numbers.

IMG_WIDTH  = 640
IMG_HEIGHT = 480

FOCAL_LENGTH = 525.0          # pixels  (≈ 0.8 × max(W, H) as rough estimate)
CX = IMG_WIDTH  / 2.0         # principal point x
CY = IMG_HEIGHT / 2.0         # principal point y

K = np.array([
    [FOCAL_LENGTH,  0,  CX],
    [ 0, FOCAL_LENGTH,  CY],
    [ 0,            0,   1],
], dtype=np.float64)

# ── Pipeline settings ─────────────────────────────────────────────────────────
CAMERA_ID    = 0              # webcam index
FRAME_DELAY  = 0.03           # seconds between frames (~33 fps cap)
MAX_POINTS   = 200_000        # point cloud size limit
