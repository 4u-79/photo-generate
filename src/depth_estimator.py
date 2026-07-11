"""
Module 2: Metric Z-Buffer Synthesis
Uses Depth Anything V2 via Hugging Face to process generated RGB views
and converts relative depth to a metric depth map.
"""

import os
import numpy as np
import cv2
import torch
from PIL import Image

try:
    from transformers import pipeline
except ImportError:
    raise ImportError("transformers is required. Please install it using `pip install transformers`.")

class DepthEstimator:
    def __init__(self, model_id="depth-anything/Depth-Anything-V2-Small-hf", device=None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"Loading {model_id} on {self.device}...")
        self.pipe = pipeline(task="depth-estimation", model=model_id, device=self.device)
        
    def estimate_metric_depth(self, image_path, physical_scale_meters, z_near=0.1, z_far=10.0):
        """
        Estimates depth from an image and converts the relative depth to a metric Z-buffer.
        Formula: z_metric = (z_near * z_far) / (z_far - d * (z_far - z_near))
        
        Args:
            image_path (str): Path to the input RGB image.
            physical_scale_meters (float): Scaling factor to align depth with real-world units.
            z_near (float): Virtual camera near clipping plane.
            z_far (float): Virtual camera far clipping plane.
            
        Returns:
            z_metric (np.ndarray): Metric depth map as a 2D numpy array.
        """
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Run Depth Anything V2 inference
        result = self.pipe(image)
        depth_pil = result["depth"]
        
        # Convert PIL depth map to numpy array (float32 for precision)
        d_np = np.array(depth_pil).astype(np.float32)
        
        # Normalize depth (d) to [0, 1] range to represent relative depth
        d_min = d_np.min()
        d_max = d_np.max()
        if d_max - d_min > 0:
            d_norm = (d_np - d_min) / (d_max - d_min)
        else:
            d_norm = np.zeros_like(d_np)
            
        # Apply standard non-linear depth conversion formula
        z_metric_raw = (z_near * z_far) / (z_far - d_norm * (z_far - z_near))
        
        # Apply physical scale
        z_metric = z_metric_raw * physical_scale_meters
        
        return z_metric
        
    def save_depth_map(self, z_metric, output_png_path=None, output_npy_path=None):
        """
        Saves the metric depth map as a 16-bit grayscale PNG and/or a .npy array.
        Raises IOError if either write operation fails so the caller can handle it.
        """
        if output_npy_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_npy_path)), exist_ok=True)
            np.save(output_npy_path, z_metric)
            # np.save does not raise on permission errors on some platforms -- verify.
            if not os.path.isfile(output_npy_path):
                raise IOError(f"np.save produced no file at: {output_npy_path}")
            print(f"Saved numpy depth map to {output_npy_path}")
            
        if output_png_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
            # For 16-bit PNG, map the depth map to millimeters
            # Assuming depth is in meters, multiplying by 1000 preserves precision 
            # and allows storing it correctly up to ~65.5 meters in uint16.
            depth_mm = (z_metric * 1000).astype(np.uint16)
            success = cv2.imwrite(output_png_path, depth_mm)
            # cv2.imwrite returns False (not an exception) on failure -- make it loud.
            if not success:
                raise IOError(
                    f"cv2.imwrite failed for 16-bit PNG at: {output_png_path}  "
                    f"(check path length, encoding, and write permissions)"
                )
            print(f"Saved 16-bit PNG depth map to {output_png_path}")

if __name__ == "__main__":
    # Example initialization test
    estimator = DepthEstimator()
    print("Depth Estimator initialized successfully.")
