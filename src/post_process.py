"""
Post-Processing & Data Augmentation Module

1. Alpha-Mask Extractor: Removes the pure gray background from Zero123++ generated views.
2. Domain Randomization Loop: Composites transparent objects onto random backgrounds and calculates YOLO bounding boxes.
"""

import os
import glob
import cv2
import numpy as np
from PIL import Image
import random
import hashlib

def extract_strict_binary_mask(image_path, output_path=None, bg_color=(127, 127, 127), tolerance=15):
    """
    Creates a strict binary mask from Zero123++ outputs.
    Object is perfectly white (255), background is perfectly black (0).
    Uses OpenCV morphological erosion to eliminate anti-aliased gray halos.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load {image_path}")
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    lower_bound = np.array([max(0, c - tolerance) for c in bg_color], dtype=np.uint8)
    upper_bound = np.array([min(255, c + tolerance) for c in bg_color], dtype=np.uint8)
    
    # Background is white in this mask, object is black
    bg_mask = cv2.inRange(img_rgb, lower_bound, upper_bound)
    
    # Invert so object is white (255) and background is black (0)
    obj_mask = cv2.bitwise_not(bg_mask)
    
    # Morphological erosion to remove anti-aliased gray halos around the edges
    kernel = np.ones((3,3), np.uint8)
    strict_mask = cv2.erode(obj_mask, kernel, iterations=1)
    
    # Ensure it's strictly binary (0 or 255)
    _, strict_mask = cv2.threshold(strict_mask, 127, 255, cv2.THRESH_BINARY)
    
    if output_path:
        cv2.imwrite(output_path, strict_mask)
        
    return strict_mask

def get_bbox_from_alpha(alpha_channel):
    ys, xs = np.where(alpha_channel > 10)
    if len(ys) == 0: return None
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    
    h, w = alpha_channel.shape
    bw = (x_max - x_min) / float(w)
    bh = (y_max - y_min) / float(h)
    xc = (x_min + x_max) / 2.0 / float(w)
    yc = (y_min + y_max) / 2.0 / float(h)
    return [xc, yc, bw, bh]

def composite_on_background(obj_rgba, bg_dir, output_size=(512, 512)):
    """
    Composites the transparent object onto a random background at a random scale and position.
    Returns the composited RGB image and the YOLO bounding box [xc, yc, w, h].
    """
    bg_files = []
    if os.path.exists(bg_dir):
        for ext in ["jpg", "jpeg", "png", "webp", "JPG", "JPEG", "PNG", "WEBP"]:
            bg_files += glob.glob(os.path.join(bg_dir, f"*.{ext}"))
        
    if bg_files:
        bg_path = random.choice(bg_files)
        bg = Image.open(bg_path).convert('RGBA')
        bg = bg.resize(output_size, Image.Resampling.LANCZOS)
    else:
        bg = Image.new('RGBA', output_size, (random.randint(50,200), random.randint(50,200), random.randint(50,200), 255))
        
    scale = random.uniform(0.6, 0.9)
    new_w = int(output_size[0] * scale)
    new_h = int(output_size[1] * scale)
    obj_resized = obj_rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    max_x = output_size[0] - new_w
    max_y = output_size[1] - new_h
    paste_x = random.randint(0, max(0, max_x))
    paste_y = random.randint(0, max(0, max_y))
    
    # Create an empty alpha canvas to track exact pixel placement for accurate bbox
    alpha_canvas = Image.new('L', output_size, 0)
    alpha_canvas.paste(obj_resized.split()[3], (paste_x, paste_y))
    
    bbox = get_bbox_from_alpha(np.array(alpha_canvas))
    
    bg.paste(obj_resized, (paste_x, paste_y), obj_resized)
    return bg.convert('RGB'), bbox

def run_post_processing_loop(input_dir, bg_dir, output_dir, class_id=0, class_name="object"):
    """
    Main loop to process all generated views and export strict binary masks.
    """
    images_out = os.path.join(output_dir, "images", "train")
    masks_out = os.path.join(output_dir, "masks", "train")
    os.makedirs(images_out, exist_ok=True)
    os.makedirs(masks_out, exist_ok=True)
    
    images = sorted(glob.glob(os.path.join(input_dir, '**', '*.png'), recursive=True))
    
    if not images:
        print("  [WARN] No generated views found.")
        return
        
    print(f"  Starting OpenCV post-processing on {len(images)} images...")
    ok = 0
    failed = 0
    
    for idx, img_path in enumerate(images):
        try:
            digest = hashlib.md5(img_path.encode()).hexdigest()[:8]
            fname = f"gen_{idx:05d}_{digest}"
            img_out  = os.path.join(images_out, f"{fname}.png")
            mask_out = os.path.join(masks_out,  f"{fname}_mask.png")

            # Extract and write strict binary mask
            strict_mask = extract_strict_binary_mask(img_path, output_path=mask_out)
            if not os.path.isfile(mask_out):
                raise RuntimeError(f"cv2.imwrite produced no mask file at: {mask_out}")

            # Copy original generated view
            img = cv2.imread(img_path)
            if img is None:
                raise RuntimeError(f"cv2.imread returned None for: {img_path}")
            ok_write = cv2.imwrite(img_out, img)
            if not ok_write:
                raise RuntimeError(
                    f"cv2.imwrite failed writing image to: {img_out}  "
                    f"(check path length, encoding, and write permissions)"
                )

            ok += 1
        except Exception as e:
            print(f"  [ERROR] Processing {img_path}: {e}")
            failed += 1
            
    print(f"  Done — {ok} exported / {failed} failed.")
    
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    abs_path  = os.path.abspath(output_dir).replace("\\", "/")
    with open(yaml_path, "w") as f:
        f.write(f"path: {abs_path}\n")
        f.write("train: images/train\n")
        f.write("val:   images/train\n\n")
        f.write("nc: 1\n")
        f.write("names:\n")
        f.write(f"  {class_id}: {class_name}\n")
