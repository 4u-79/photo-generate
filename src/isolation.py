"""
Phase 1 — Pre-Processing & Isolation
Removes backgrounds, crops tightly, and centres objects on a 512x512 canvas.
"""

import os
import glob
from PIL import Image
from rembg import remove, new_session
import numpy as np

# Alpha pixels below this value are treated as background (0–255).
ALPHA_THRESHOLD = 10

# Shared rembg session — loads the model only once across all images.
_SESSION = None

def _get_session():
    global _SESSION
    if _SESSION is None:
        _SESSION = new_session("u2net")   # lightweight, works offline after first download
    return _SESSION


def process_and_isolate_image(input_path, output_path, target_size=(512, 512)):
    """
    Removes background, crops tightly, centres on canvas.
    Returns True on success, False on any failure (never raises).
    """
    try:
        img = Image.open(input_path).convert("RGBA")

        img_no_bg = remove(img, session=_get_session())

        alpha = np.array(img_no_bg, dtype=np.uint8)[:, :, 3]
        ys, xs = np.where(alpha > ALPHA_THRESHOLD)

        if ys.size == 0:
            print(f"  [WARN] No foreground found in {os.path.basename(input_path)} — skipped.")
            return False

        cropped = img_no_bg.crop((xs.min(), ys.min(), xs.max(), ys.max()))

        # Guard: if crop collapsed to zero size, skip
        if cropped.width == 0 or cropped.height == 0:
            print(f"  [WARN] Zero-size crop in {os.path.basename(input_path)} — skipped.")
            return False

        # Scale to fit within canvas, keeping a 5 % margin
        margin = int(target_size[0] * 0.05)
        max_w = target_size[0] - 2 * margin
        max_h = target_size[1] - 2 * margin
        ratio = min(max_w / cropped.width, max_h / cropped.height)
        new_w, new_h = max(1, int(cropped.width * ratio)), max(1, int(cropped.height * ratio))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
        canvas.paste(resized,
                     ((target_size[0] - new_w) // 2, (target_size[1] - new_h) // 2),
                     resized)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        canvas.save(output_path, "PNG")
        return True

    except Exception as exc:
        print(f"  [ERROR] Could not process {os.path.basename(input_path)}: {exc}")
        return False


def isolate_dataset(input_dir, output_dir, target_size=(512, 512), skip_existing=True):
    """
    Isolates all images in *input_dir* and writes results to *output_dir*.

    Args:
        skip_existing: If True, already-isolated images are reused (fast re-runs).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Case-insensitive glob for common formats
    extensions = ["jpg", "jpeg", "png", "webp", "bmp", "tiff"]
    image_paths = []
    for ext in extensions:
        image_paths += glob.glob(os.path.join(input_dir, f"*.{ext}"))
        image_paths += glob.glob(os.path.join(input_dir, f"*.{ext.upper()}"))
    image_paths = sorted(set(image_paths))   # deduplicate

    if not image_paths:
        print(f"  [WARN] No images found in {input_dir}")
        return

    print(f"  Found {len(image_paths)} source image(s).")
    ok = skipped = failed = 0

    for idx, path in enumerate(image_paths, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(output_dir, f"{name}_isolated.png")

        if skip_existing and os.path.exists(out_path):
            print(f"  [{idx}/{len(image_paths)}] Skipping (cached): {os.path.basename(path)}")
            skipped += 1
            ok += 1
            continue

        print(f"  [{idx}/{len(image_paths)}] Isolating: {os.path.basename(path)}")
        if process_and_isolate_image(path, out_path, target_size):
            ok += 1
        else:
            failed += 1

    print(f"  Done — {ok} ok / {skipped} cached / {failed} failed.")


if __name__ == "__main__":
    isolate_dataset("data/raw", "data/isolated")
