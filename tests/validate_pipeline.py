import unittest
import numpy as np
import os
import sys
import cv2
from PIL import Image
from unittest.mock import patch, MagicMock

# Dynamically add the src directory to Python PATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.spatial_engine import SpatialEngine
from src.depth_estimator import DepthEstimator
from src.mujoco_bridge import MuJoCoBridge
from src.post_process import extract_strict_binary_mask
from scipy.spatial.transform import Rotation as R

try:
    import mujoco
    MUJOCO_AVAILABLE = True
except ImportError:
    MUJOCO_AVAILABLE = False

class TerminalColors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_test_header(name):
    print(f"\n{TerminalColors.OKCYAN}{TerminalColors.BOLD}=====================================================")
    print(f"TEST: {name}")
    print(f"====================================================={TerminalColors.ENDC}")

def print_result(msg, passed=True):
    if passed:
        print(f"  {TerminalColors.OKGREEN}[PASS]{TerminalColors.ENDC} {msg}")
    else:
        print(f"  {TerminalColors.FAIL}[FAIL]{TerminalColors.ENDC} {msg}")

class TestSim2RealPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print(f"\n{TerminalColors.HEADER}>>> INITIALIZING PIPELINE VALIDATION GATES <<<{TerminalColors.ENDC}")
        cls.temp_dir = os.path.join(os.path.dirname(__file__), "temp_validation_artifacts")
        os.makedirs(cls.temp_dir, exist_ok=True)
        
    @classmethod
    def tearDownClass(cls):
        import shutil
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)
        print(f"\n{TerminalColors.HEADER}>>> ALL VALIDATION TESTS CONCLUDED <<<{TerminalColors.ENDC}\n")

    def test_01_spatial_engine_orthogonality(self):
        print_test_header("6D Pose Matrix Orthogonality & Transformation Check")
        engine = SpatialEngine()
        T, quat = engine.calculate_pose(azimuth_deg=45, elevation_deg=30, distance=1.5)
        
        # Scipy uses [x,y,z,w], MuJoCo output is [w,x,y,z]
        qw, qx, qy, qz = quat
        rot = R.from_quat([qx, qy, qz, qw])
        R_mat = rot.as_matrix()
        
        # 1. Check strict Orthogonality (R * R^T = I)
        identity = np.eye(3)
        R_RT = R_mat @ R_mat.T
        max_err = np.max(np.abs(R_RT - identity))
        is_orthogonal = np.allclose(R_RT, identity, atol=1e-6)
        
        # 2. Check proper rotation (det(R) == 1)
        det = np.linalg.det(R_mat)
        is_proper_rotation = np.isclose(det, 1.0, atol=1e-6)
        
        print_result(f"Matrix Orthogonality Check (R*R^T ~= I) | Max Error: {max_err:.2e}", is_orthogonal)
        print_result(f"Determinant Check (det(R) == 1)      | Calculated: {det:.6f}", is_proper_rotation)
        
        self.assertTrue(is_orthogonal, "Rotation matrix is not strictly orthogonal (shearing or scale leak detected).")
        self.assertTrue(is_proper_rotation, "Rotation matrix determinant is not exactly +1 (reflection detected).")

    @patch('src.depth_estimator.pipeline')
    def test_02_depth_mae_calibration(self, mock_pipeline):
        print_test_header("Metric Depth Map Calibration & MAE Verification")
        
        # Mock depth estimator inference
        mock_pipe_instance = MagicMock()
        mock_pipeline.return_value = mock_pipe_instance
        
        # We generate a linear gradient from 0 to 255 to simulate the relative depth map
        gradient = np.linspace(0, 255, 64 * 64).reshape((64, 64)).astype(np.uint8)
        mock_pipe_instance.return_value = {"depth": Image.fromarray(gradient)}
        
        # Write dummy reference image
        img_path = os.path.join(self.temp_dir, "mock_depth_input.png")
        Image.new('RGB', (64, 64), color='blue').save(img_path)
        
        estimator = DepthEstimator(device="cpu")
        
        z_near, z_far = 0.1, 10.0
        z_metric = estimator.estimate_metric_depth(img_path, physical_scale_meters=1.0, z_near=z_near, z_far=z_far)
        
        # Calculate theoretical Absolute Ground Truth
        d_norm = gradient.astype(np.float32) / 255.0
        z_gt = (z_near * z_far) / (z_far - d_norm * (z_far - z_near))
        
        mae = np.mean(np.abs(z_metric - z_gt))
        
        print_result(f"Depth Calibration MAE Verification   | Calculated MAE: {mae*1000:.4f} mm", mae < 0.01)
        self.assertLess(mae, 0.01, f"Metric Depth MAE {mae} exceeds the 0.01m (10mm) validation threshold.")

    def test_03_semantic_mask_iou(self):
        print_test_header("Semantic Mask Intersection over Union (IoU) Check")
        
        # Mock gray background with a white square and an anti-aliased gray halo
        bg_color = (127, 127, 127)
        img = np.full((120, 120, 3), bg_color, dtype=np.uint8)
        
        # Ground Truth Object bounds (20,20) -> (100,100)
        gt_mask = np.zeros((120, 120), dtype=np.uint8)
        cv2.rectangle(gt_mask, (20, 20), (100, 100), 255, -1)
        
        # Paint true object on the mock image
        cv2.rectangle(img, (20, 20), (100, 100), (255, 255, 255), -1)
        # Add 1-pixel anti-aliased gray halo (simulate rendering artifact)
        cv2.rectangle(img, (19, 19), (101, 101), (180, 180, 180), 1)
        
        img_path = os.path.join(self.temp_dir, "sim_render_artifact.png")
        mask_path = os.path.join(self.temp_dir, "sim_strict_mask.png")
        
        cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Run pipeline post-processing component
        pipeline_mask = extract_strict_binary_mask(img_path, output_path=mask_path, bg_color=bg_color, tolerance=15)
        
        # Calculate IoU
        pipeline_bool = pipeline_mask > 127
        gt_bool = gt_mask > 127
        
        intersection = np.logical_and(pipeline_bool, gt_bool).sum()
        union = np.logical_or(pipeline_bool, gt_bool).sum()
        iou = intersection / union if union > 0 else 0.0
        
        print_result(f"Semantic Extraction Accuracy Check   | Calculated IoU: {iou*100:.2f}%", iou >= 0.95)
        self.assertGreaterEqual(iou, 0.95, f"Mask IoU {iou:.3f} failed strict 0.95 pass/fail threshold.")

    @unittest.skipIf(not MUJOCO_AVAILABLE, "MuJoCo library is not installed.")
    def test_04_mujoco_headless_smoke_test(self):
        print_test_header("End-to-End Headless MuJoCo Smoke Test")
        
        bridge = MuJoCoBridge(model_name="validation_test_scene")
        xml_path = os.path.join(self.temp_dir, "test_validation_scene.xml")
        
        # Inject standard validation values
        bridge.generate_mjcf(xml_path, T_mujoco=[0.5, 0.2, 1.0], quat_mujoco=[1.0, 0.0, 0.0, 0.0], camera_pos=[2.0, 0.0, 1.0])
        
        try:
            model = mujoco.MjModel.from_xml_path(xml_path)
            data = mujoco.MjData(model)
            
            # Forward simulation step validation (10 physics frames)
            for _ in range(10):
                mujoco.mj_step(model, data)
                
            sim_passed = True
            msg = "MJCF parsed perfectly; Sim stepped 10 frames without fault."
        except Exception as e:
            sim_passed = False
            msg = f"MuJoCo System Fault: {str(e)}"
            
        print_result(f"MuJoCo Simulation Engine Stability   | Status: {msg}", sim_passed)
        self.assertTrue(sim_passed, "Validation script crashed simulating the dynamic MJCF configuration.")

if __name__ == '__main__':
    # Force text runner with minimum verbosity, as our custom prints format the output
    runner = unittest.TextTestRunner(stream=open(os.devnull, 'w'), verbosity=0)
    result = runner.run(unittest.defaultTestLoader.loadTestsFromTestCase(TestSim2RealPipeline))
    sys.exit(not result.wasSuccessful())
