import numpy as np


class PointCloud:

    def __init__(self, max_points=200_000):
        self._points = []
        self.max_points = max_points

    def add(self, new_points):
        """Append Nx3 array of 3D points."""
        if new_points is None or len(new_points) == 0:
            return
        self._points.extend(new_points.tolist())
        # Keep memory bounded
        if len(self._points) > self.max_points:
            self._points = self._points[-self.max_points:]

    def get(self):
        if not self._points:
            return np.empty((0, 3))
        return np.array(self._points, dtype=np.float64)

    def size(self):
        return len(self._points)
