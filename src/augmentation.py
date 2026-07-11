"""
Phase 3 & 4 -- Domain Randomisation & YOLO Export
Composites generated objects onto backgrounds, applies robotics-grade
domain randomisation (perspective warp, directional shadow, photometric
augmentation), calculates pixel-perfect bounding boxes, and exports a
YOLO-ready dataset folder.

Design intent: outputs should match the distribution a robot camera
encounters -- varied lighting direction, viewing angle, and surface context --
to support sim-to-real transfer in co-training pipelines (GR00T N1 / OKAMI).
"""

import os
import glob
import random
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageFilter
from rembg import remove, new_session
import albumentations as A

# Alpha pixels below this value are treated as empty (0–255).
ALPHA_THRESHOLD = 10

# JPEG quality for exported training images.
JPEG_QUALITY = 92

# Re-use the same rembg session to avoid reloading U2-Net on every call.
_SESSION = None


def _get_session():
    global _SESSION
    if _SESSION is None:
        _SESSION = new_session("u2net")
    return _SESSION


# ──────────────────────────────────────────────────────────────────────────────
# Procedural robotics-context backgrounds
# When the user provides no real background images, generate synthetic ones
# that approximate the environments a robot typically operates in:
#   - neutral lab/industrial surfaces
#   - textured gradient floors
#   - gradient sky-type (for top-down views)
# ──────────────────────────────────────────────────────────────────────────────

def _gradient_background(width, height):
    """Two-colour gradient that simulates a lit surface."""
    c1 = np.array([random.randint(40, 160)] * 3, dtype=np.float32)
    c2 = np.array([random.randint(120, 240)] * 3, dtype=np.float32)
    direction = random.choice(["vertical", "horizontal", "diagonal"])
    canvas = np.zeros((height, width, 3), dtype=np.float32)
    for y in range(height):
        for x in range(width):
            if direction == "vertical":
                t = y / height
            elif direction == "horizontal":
                t = x / width
            else:
                t = (x + y) / (width + height)
            canvas[y, x] = c1 * (1 - t) + c2 * t
    # Add subtle noise to break the uniformity
    noise = np.random.normal(0, 6, canvas.shape)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(canvas)


def _solid_background(width, height):
    colour = (
        random.randint(50, 220),
        random.randint(50, 220),
        random.randint(50, 220),
    )
    canvas = np.full((height, width, 3), colour, dtype=np.uint8)
    return Image.fromarray(canvas)


def _make_background(width, height):
    """Returns either a gradient or solid background at random."""
    return _gradient_background(width, height) if random.random() < 0.6 else _solid_background(width, height)


# ──────────────────────────────────────────────────────────────────────────────
# Geometric augmentations (robotics-specific)
# These are applied to the isolated object BEFORE compositing so that bounding
# boxes can be re-derived from the resulting alpha mask.
# ──────────────────────────────────────────────────────────────────────────────

def _perspective_warp(rgba_img: Image.Image, max_skew: float = 0.15) -> Image.Image:
    """
    Applies a random mild perspective transform to simulate the object being
    viewed from slightly different camera angles (tilt, pitch, yaw).
    Stays within max_skew fraction of width/height so the object stays in frame.
    """
    arr = np.array(rgba_img)
    h, w = arr.shape[:2]
    m = max_skew
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    # Each corner gets an independent random nudge
    dst = src + np.float32([
        [random.uniform(-m, m) * w, random.uniform(-m, m) * h],
        [random.uniform(-m, m) * w, random.uniform(-m, m) * h],
        [random.uniform(-m, m) * w, random.uniform(-m, m) * h],
        [random.uniform(-m, m) * w, random.uniform(-m, m) * h],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(arr, M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return Image.fromarray(warped)


def _scale_object(rgba_img: Image.Image, scale_range=(0.55, 0.95),
                  canvas_size=(512, 512)) -> Image.Image:
    """
    Resizes the object to a random fraction of the canvas size and centres it.
    This simulates the robot being at different distances from the object.
    """
    scale = random.uniform(*scale_range)
    new_w = int(canvas_size[0] * scale)
    new_h = int(canvas_size[1] * scale)
    resized = rgba_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    x_off = (canvas_size[0] - new_w) // 2 + random.randint(-20, 20)
    y_off = (canvas_size[1] - new_h) // 2 + random.randint(-20, 20)
    # Clamp so object stays on canvas
    x_off = max(0, min(canvas_size[0] - new_w, x_off))
    y_off = max(0, min(canvas_size[1] - new_h, y_off))
    canvas.paste(resized, (x_off, y_off), resized)
    return canvas


def _add_shadow(bg: Image.Image, obj_rgba: Image.Image,
                obj_box: tuple) -> Image.Image:
    """
    Composites a soft directional drop-shadow under the object onto the background.
    obj_box: (x, y) paste position of the object on the background.
    """
    alpha = obj_rgba.split()[3]          # object's alpha channel
    shadow_alpha = alpha.point(lambda p: int(p * random.uniform(0.35, 0.65)))

    # Random shadow direction (simulate light coming from top-left, top, or top-right)
    sx = random.randint(-20, 20)
    sy = random.randint(8, 30)

    # Blur the shadow
    blur_r = random.randint(8, 20)
    shadow_alpha = shadow_alpha.filter(ImageFilter.GaussianBlur(radius=blur_r))

    shadow_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    shadow_px = Image.new("RGBA", obj_rgba.size, (0, 0, 0, 255))
    shadow_px.putalpha(shadow_alpha)

    paste_x = obj_box[0] + sx
    paste_y = obj_box[1] + sy
    shadow_layer.paste(shadow_px, (paste_x, paste_y), shadow_px)

    return Image.alpha_composite(bg.convert("RGBA"), shadow_layer)


# ──────────────────────────────────────────────────────────────────────────────
# Photometric augmentation
# ──────────────────────────────────────────────────────────────────────────────

def _build_augmentation_pipeline():
    return A.Compose([
        A.GaussNoise(p=0.4),
        A.MotionBlur(blur_limit=(3, 7), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=15, p=0.5),
        A.RandomGamma(p=0.3),
        A.CLAHE(p=0.2),
        A.ImageCompression(p=0.2),
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _bbox_from_alpha(alpha, img_w, img_h):
    """
    Returns normalised YOLO bbox [xc, yc, w, h] from an alpha mask.
    All values are in [0, 1]. Returns None when the mask is empty.
    """
    ys, xs = np.where(alpha > ALPHA_THRESHOLD)
    if ys.size == 0:
        return None
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bw = (x_max - x_min) / img_w
    bh = (y_max - y_min) / img_h
    xc = (x_min + (x_max - x_min) / 2) / img_w
    yc = (y_min + (y_max - y_min) / 2) / img_h
    return [
        max(0.0, min(1.0, xc)),
        max(0.0, min(1.0, yc)),
        max(0.0, min(1.0, bw)),
        max(0.0, min(1.0, bh)),
    ]


def _stable_filename(view_path, idx):
    """MD5-based deterministic filename -- prevents collisions on re-runs."""
    digest = hashlib.md5(view_path.encode()).hexdigest()[:8]
    return f"gen_{idx:05d}_{digest}"


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class DomainRandomizer:
    def __init__(self, bg_dir=None):
        self.backgrounds = []
        if bg_dir and os.path.exists(bg_dir):
            for ext in ["jpg", "jpeg", "png", "webp", "JPG", "JPEG", "PNG", "WEBP"]:
                self.backgrounds += glob.glob(os.path.join(bg_dir, f"*.{ext}"))
        if self.backgrounds:
            print(f"  Loaded {len(self.backgrounds)} background image(s).")
        else:
            print("  No backgrounds found -- using procedural gradient fills.")

        self.transform = _build_augmentation_pipeline()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_and_export(self, generated_views_dir, output_yolo_dir,
                           class_id=0, class_name="object",
                           skip_existing=True):
        """
        For each generated view:
          1. Removes background with rembg
          2. Scales to random size (simulates distance)
          3. Applies random perspective warp (simulates camera tilt/angle)
          4. Composites a directional drop-shadow
          5. Pastes onto a background
          6. Applies photometric augmentation
          7. Computes YOLO bbox from the final alpha mask
          8. Writes image (.jpg) + label (.txt)
        """
        images_out = os.path.join(output_yolo_dir, "images", "train")
        labels_out = os.path.join(output_yolo_dir, "labels", "train")
        os.makedirs(images_out, exist_ok=True)
        os.makedirs(labels_out, exist_ok=True)

        views = sorted(glob.glob(os.path.join(generated_views_dir, "**", "*.png"), recursive=True))
        if not views:
            print("  [WARN] No generated views found. Run generation first.")
            self._write_yaml(output_yolo_dir, class_id, class_name)
            return

        print(f"  Processing {len(views)} generated view(s)...")
        ok = skipped = failed = 0

        for idx, vpath in enumerate(views):
            fname = _stable_filename(vpath, idx)
            img_out = os.path.join(images_out, f"{fname}.jpg")
            lbl_out = os.path.join(labels_out, f"{fname}.txt")

            if skip_existing and os.path.exists(img_out) and os.path.exists(lbl_out):
                skipped += 1
                ok += 1
                continue

            try:
                # 1. Load and isolate
                gen_img  = Image.open(vpath).convert("RGBA")
                obj_rgba = remove(gen_img, session=_get_session())

                # 2. Scale (simulate distance)
                obj_rgba = _scale_object(obj_rgba, canvas_size=(512, 512))

                # 3. Perspective warp (simulate camera angle)
                if random.random() < 0.6:
                    obj_rgba = _perspective_warp(obj_rgba, max_skew=0.05)

                # 4. Derive bbox from alpha AFTER geometric transforms
                alpha = np.array(obj_rgba, dtype=np.uint8)[:, :, 3]
                bbox  = _bbox_from_alpha(alpha, obj_rgba.width, obj_rgba.height)
                if bbox is None:
                    print(f"  [WARN] Empty mask in {os.path.basename(vpath)} — skipped.")
                    failed += 1
                    continue

                # 5. Shadow + background composite
                bg = self._get_background(obj_rgba.width, obj_rgba.height)
                bg_with_shadow = _add_shadow(bg, obj_rgba, (0, 0))
                bg_with_shadow.paste(obj_rgba, (0, 0), obj_rgba)
                final_rgb = np.array(bg_with_shadow.convert("RGB"), dtype=np.uint8)

                # 6. Photometric augmentation
                augmented = self.transform(image=final_rgb)
                aug_img   = augmented["image"]

                # 7. Write image
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                cv2.imwrite(img_out, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR), encode_params)

                # 8. Write YOLO label
                with open(lbl_out, "w") as f:
                    f.write(
                        f"{class_id} "
                        f"{bbox[0]:.6f} {bbox[1]:.6f} "
                        f"{bbox[2]:.6f} {bbox[3]:.6f}\n"
                    )
                ok += 1

            except Exception as exc:
                print(f"  [ERROR] {os.path.basename(vpath)}: {exc}")
                failed += 1

        print(f"  Done — {ok} exported / {skipped} cached / {failed} failed.")
        self._write_yaml(output_yolo_dir, class_id, class_name)
        print(f"  dataset.yaml written to {os.path.abspath(output_yolo_dir)}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_background(self, width, height):
        if self.backgrounds:
            try:
                bg_path = random.choice(self.backgrounds)
                bg = Image.open(bg_path).convert("RGB")
                bg_w, bg_h = bg.size
                if bg_w >= width and bg_h >= height:
                    x0 = random.randint(0, bg_w - width)
                    y0 = random.randint(0, bg_h - height)
                    bg = bg.crop((x0, y0, x0 + width, y0 + height))
                else:
                    bg = bg.resize((width, height), Image.Resampling.LANCZOS)
                return bg.convert("RGBA")
            except Exception:
                pass
        return _make_background(width, height).convert("RGBA")

    def _write_yaml(self, out_dir, class_id, class_name):
        yaml_path = os.path.join(out_dir, "dataset.yaml")
        abs_path  = os.path.abspath(out_dir).replace("\\", "/")
        with open(yaml_path, "w") as f:
            f.write(f"path: {abs_path}\n")
            f.write("train: images/train\n")
            f.write("val:   images/train  # Replace with a real val split before final training\n")
            f.write("\n")
            f.write(f"nc: 1\n")
            f.write("names:\n")
            f.write(f"  {class_id}: {class_name}\n")


if __name__ == "__main__":
    dr = DomainRandomizer()
    dr.process_and_export("data/generated_views", "data/yolo_dataset")
