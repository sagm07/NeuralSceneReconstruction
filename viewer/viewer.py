import open3d as o3d
import numpy as np


class Viewer:

    def __init__(self):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="Hybrid SLAM Viewer")

        self.pcd = o3d.geometry.PointCloud()

        self.vis.add_geometry(self.pcd)

    def update(self, points):
        if len(points) == 0:
            self.vis.poll_events()
            self.vis.update_renderer()
            return

        self.pcd.points = o3d.utility.Vector3dVector(points)

        self.vis.update_geometry(self.pcd)
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        self.vis.destroy_window()
