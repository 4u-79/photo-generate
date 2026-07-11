"""
Module 1: 6D Pose Calculator
Converts spherical coordinates (azimuth, elevation, distance) to 6D pose
for MuJoCo alignment.
"""

import numpy as np

try:
    from scipy.spatial.transform import Rotation as R
except ImportError:
    raise ImportError("scipy is required for spatial calculations. Please install it using `pip install scipy`.")

class SpatialEngine:
    def __init__(self):
        # OpenCV to MuJoCo coordinate system conversion matrix
        # OpenCV: Z is Forward, Y is Down, X is Right
        # MuJoCo: Z is Up, X is Forward, Y is Left
        # Mapping:
        # X_mujoco = Z_opencv
        # Y_mujoco = -X_opencv
        # Z_mujoco = -Y_opencv
        
        self.T_cv_to_mujoco = np.array([
            [ 0.0,  0.0,  1.0],
            [-1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0]
        ], dtype=float)

    def calculate_pose(self, azimuth_deg, elevation_deg, distance):
        """
        Calculates the 6D pose (Translation and Rotation) of the object relative to the camera
        or the camera relative to the object, ensuring MuJoCo alignment.
        
        Formula: X_camera = R * X_object + T
        
        Args:
            azimuth_deg (float): Azimuth angle in degrees.
            elevation_deg (float): Elevation angle in degrees.
            distance (float): Camera distance from the object.
            
        Returns:
            T_mujoco (np.ndarray): 3x1 translation vector.
            quat_mujoco (np.ndarray): [W, X, Y, Z] quaternion for MuJoCo compatibility.
        """
        az = np.radians(azimuth_deg)
        el = np.radians(elevation_deg)
        r = distance
        
        # Calculate camera position in World Frame (where object is at origin)
        # World Frame definition based on the standard spherical coords:
        # Z is Up, X is Forward, Y is Left (MuJoCo world frame)
        cam_x = r * np.cos(el) * np.cos(az) # Forward
        cam_y = r * np.cos(el) * np.sin(az) # Left
        cam_z = r * np.sin(el)              # Up
        cam_pos_world = np.array([cam_x, cam_y, cam_z])
        
        # Determine Camera's axes in the World Frame (OpenCV camera convention)
        forward = -cam_pos_world / np.linalg.norm(cam_pos_world) # Z_cv is Forward
        
        # World Up vector
        up_world = np.array([0.0, 0.0, 1.0])
        
        # Handle singularity if looking straight down or up
        if np.abs(np.dot(forward, up_world)) > 0.999:
            up_world = np.array([1.0, 0.0, 0.0])
            
        # OpenCV camera axes in World Frame
        x_cv = np.cross(forward, up_world) # Right
        x_cv /= np.linalg.norm(x_cv)
        
        y_cv = np.cross(forward, x_cv)     # Down
        y_cv /= np.linalg.norm(y_cv)
        
        z_cv = forward                     # Forward
        
        # R_world2cv: Rotation matrix that transforms vectors from World to OpenCV Camera frame
        # The rows of this matrix are the axes of the camera in the world frame
        R_world2cv = np.vstack((x_cv, y_cv, z_cv))
        
        # T_cv: Translation vector in OpenCV camera frame
        T_cv = -R_world2cv @ cam_pos_world
        
        # We need the Object's pose in the MuJoCo camera frame,
        # which means applying the OpenCV -> MuJoCo coordinate transformation
        R_mujoco = self.T_cv_to_mujoco @ R_world2cv
        T_mujoco = self.T_cv_to_mujoco @ T_cv
        
        # Convert Rotation matrix to MuJoCo quaternion (W, X, Y, Z)
        rot = R.from_matrix(R_mujoco)
        qx, qy, qz, qw = rot.as_quat()
        quat_mujoco = np.array([qw, qx, qy, qz])
        
        return T_mujoco, quat_mujoco

if __name__ == "__main__":
    engine = SpatialEngine()
    T, quat = engine.calculate_pose(azimuth_deg=30, elevation_deg=20, distance=2.0)
    print("Translation Vector (X, Y, Z):", T)
    print("Quaternion (W, X, Y, Z):", quat)
