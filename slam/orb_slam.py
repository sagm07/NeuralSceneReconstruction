import cv2
import numpy as np


class ORBSLAM:

    def __init__(self):
        self.orb = cv2.ORB_create(2000)

        self.prev_kp = None
        self.prev_desc = None

    def process_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        kp, desc = self.orb.detectAndCompute(gray, None)

        if self.prev_desc is None:
            self.prev_kp = kp
            self.prev_desc = desc
            return None

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        matches = matcher.match(self.prev_desc, desc)

        matches = sorted(matches, key=lambda x: x.distance)

        pts1 = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp[m.trainIdx].pt for m in matches])

        self.prev_kp = kp
        self.prev_desc = desc

        return pts1, pts2
