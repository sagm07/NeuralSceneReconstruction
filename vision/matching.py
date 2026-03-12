import cv2
import numpy as np


class Matcher:

    def __init__(self):
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def match(self, kp1, desc1, kp2, desc2):
        """Return matched point arrays (pts1, pts2) as float32."""
        if desc1 is None or desc2 is None:
            return None, None

        matches = self.matcher.match(desc1, desc2)
        if len(matches) < 8:
            return None, None

        matches = sorted(matches, key=lambda x: x.distance)

        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        return pts1, pts2
