import numpy as np


class PointCloudManager:

    def __init__(self):
        self.points = []

    def update(self, pts1, pts2):
        if pts1 is None:
            return

        for p in pts2:
            x, y = p
            z = np.random.uniform(0, 1)
            self.points.append([x, y, z])

    def get_points(self):
        return np.array(self.points)
