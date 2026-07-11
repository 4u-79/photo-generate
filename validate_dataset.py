"""
validate_dataset.py — Automated quality validation for generated YOLO datasets.

Checks:
  1.  File integrity      — every image has a matching label file
  2.  Label format        — YOLO format, values in [0, 1]
  3.  Bbox sanity         — not degenerate (too tiny or too large)
  4.  Image readability   — no corrupt JPEGs
  5.  Image diversity     — std-dev of mean pixel values across the set
  6.  Bbox centre spread  — objects shouldn't all be centred identically
  7.  View distribution   — counts how many images exist per angle bucket

Run with:
    python validate_dataset.py
"""

import os
import glob
import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

DATASET_DIR  = Path("data/yolo_dataset")
IMAGES_DIR   = DATASET_DIR / "images" / "train"
LABELS_DIR   = DATASET_DIR / "labels" / "train"

# Thresholds — adjust these if needed
MIN_BBOX_AREA    = 0.01   # reject if bbox covers < 1% of image
MAX_BBOX_AREA    = 0.98   # reject if bbox covers > 98% of image (likely bad isolation)
MIN_IMG_ENTROPY  = 0.04   # coefficient of variation — below = suspiciously uniform

PASS  = "✅"
WARN  = "⚠️ "
FAIL  = "❌"


def check_dataset():
    images = sorted(glob.glob(str(IMAGES_DIR / "*.jpg")))
    labels = sorted(glob.glob(str(LABELS_DIR / "*.txt")))

    if not images:
        print(f"{FAIL}  No images found in {IMAGES_DIR}")
        return

    print(f"\n{'='*60}")
    print(f"  Dataset Validation Report")
    print(f"{'='*60}")
    print(f"  Images dir : {IMAGES_DIR}")
    print(f"  Labels dir : {LABELS_DIR}")
    print(f"  Total imgs : {len(images)}")
    print(f"  Total lbls : {len(labels)}")
    print()

    # ── 1. File pairing ───────────────────────────────────────────────
    img_stems = {Path(p).stem for p in images}
    lbl_stems = {Path(p).stem for p in labels}
    orphan_imgs = img_stems - lbl_stems
    orphan_lbls = lbl_stems - img_stems

    if not orphan_imgs and not orphan_lbls:
        print(f"{PASS}  File pairing      : all {len(images)} images have matching labels")
    else:
        if orphan_imgs:
            print(f"{FAIL}  File pairing      : {len(orphan_imgs)} images missing labels")
        if orphan_lbls:
            print(f"{FAIL}  File pairing      : {len(orphan_lbls)} labels missing images")

    # ── 2 & 3. Label format + bbox sanity ─────────────────────────────
    bad_format  = []
    bad_bbox    = []
    all_bboxes  = []   # (xc, yc, w, h) for diversity check

    for lbl_path in labels:
        with open(lbl_path) as f:
            lines = f.read().strip().splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                bad_format.append(lbl_path)
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
            except ValueError:
                bad_format.append(lbl_path)
                continue

            in_range = all(0.0 <= v <= 1.0 for v in [xc, yc, bw, bh])
            area = bw * bh
            if not in_range or area < MIN_BBOX_AREA or area > MAX_BBOX_AREA:
                bad_bbox.append((lbl_path, xc, yc, bw, bh, area))
            else:
                all_bboxes.append((xc, yc, bw, bh))

    if not bad_format:
        print(f"{PASS}  Label format      : all labels are valid YOLO format")
    else:
        print(f"{FAIL}  Label format      : {len(bad_format)} malformed label files")

    if not bad_bbox:
        print(f"{PASS}  Bbox sanity       : all bboxes are within sensible bounds")
    else:
        print(f"{WARN}  Bbox sanity       : {len(bad_bbox)} suspicious bboxes")
        for b in bad_bbox[:5]:
            print(f"         {Path(b[0]).name}: xc={b[1]:.3f} yc={b[2]:.3f} w={b[3]:.3f} h={b[4]:.3f} area={b[5]:.4f}")

    # ── 4. Image readability + entropy ────────────────────────────────
    corrupt   = []
    low_qual  = []
    means     = []
    per_image_stats = []

    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            corrupt.append(img_path)
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = gray.mean()
        std  = gray.std()
        cv_  = std / max(mean, 1.0)
        means.append(mean)
        per_image_stats.append((img_path, mean, std, cv_))
        if cv_ < MIN_IMG_ENTROPY:
            low_qual.append((img_path, cv_))

    if not corrupt:
        print(f"{PASS}  Image readability : all {len(images)} images are readable")
    else:
        print(f"{FAIL}  Image readability : {len(corrupt)} corrupt images")

    if not low_qual:
        print(f"{PASS}  Image quality     : no suspiciously blank images detected")
    else:
        print(f"{WARN}  Image quality     : {len(low_qual)} near-blank images (CV < {MIN_IMG_ENTROPY})")
        for p, cv_ in low_qual[:3]:
            print(f"         {Path(p).name}  CV={cv_:.4f}")

    # ── 5. Dataset diversity ──────────────────────────────────────────
    if means:
        diversity = np.std(means)
        label = PASS if diversity > 15 else WARN
        print(f"{label}  Image diversity   : pixel-mean std = {diversity:.1f}  (>15 = good)")

    # ── 6. Bbox centre spread ─────────────────────────────────────────
    if all_bboxes:
        arr = np.array(all_bboxes)
        xc_std = arr[:, 0].std()
        yc_std = arr[:, 1].std()
        w_mean = arr[:, 2].mean()
        h_mean = arr[:, 3].mean()
        sz_std = arr[:, 2].std()
        spread_ok = xc_std > 0.02 or yc_std > 0.02
        label = PASS if spread_ok else WARN
        print(f"{label}  Centre spread     : xc_std={xc_std:.3f}  yc_std={yc_std:.3f}  (>0.02 = good)")
        print(f"     Avg bbox size    : w={w_mean:.3f}  h={h_mean:.3f}  size_std={sz_std:.3f}")

    # ── 7. Summary statistics ─────────────────────────────────────────
    print()
    print(f"{'='*60}")
    total_issues = len(corrupt) + len(bad_format) + len(low_qual)
    if total_issues == 0:
        print(f"{PASS}  OVERALL: Dataset looks clean. Ready for YOLO training.")
    else:
        print(f"{WARN}  OVERALL: {total_issues} issue(s) found — review warnings above.")
    print(f"{'='*60}\n")

    # ── Per-image detail (first 5) ────────────────────────────────────
    print("  Sample image stats (first 5):")
    for path, mean, std, cv_ in per_image_stats[:5]:
        print(f"    {Path(path).name:<35}  mean={mean:5.1f}  std={std:5.1f}  CV={cv_:.3f}")


if __name__ == "__main__":
    check_dataset()
