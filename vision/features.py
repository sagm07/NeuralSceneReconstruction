import cv2


class FeatureExtractor:

    def __init__(self):
        self.orb = cv2.ORB_create(2000)

    def extract(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, desc = self.orb.detectAndCompute(gray, None)
        return kp, desc
