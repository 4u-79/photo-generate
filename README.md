# Synthetic Dataset Generator
> Training-free, encoder-driven multi-angle dataset generation for robot vision.

Generate a **YOLO-ready annotated dataset** from just ~10 reference photos in minutes.  
No 3D modelling. No LoRA training. No paid APIs.

---

## Hardware Requirements
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM  | 0 GB (CPU mode) | 6–8 GB (NVIDIA) |
| RAM       | 8 GB   | 16 GB |
| Disk      | ~10 GB (model cache) | 20 GB |

Tested on: RTX 5060 / Ryzen 7 — generates ~100 images in under 5 minutes.

---

## Web UI (Recommended)

```powershell
.\venv\Scripts\activate
python app.py
```

This opens a browser tab at `http://localhost:7860` where you can:
- **Drag-and-drop** your photos directly into the interface
- Set your class name and number of views with sliders
- Watch the **live log** stream as the pipeline runs
- Preview the **generated images** when done

---

## Quick Start (CLI)

### 1. Install dependencies
```powershell
python -m venv venv
.\venv\Scripts\activate

# Step 1 — PyTorch with CUDA 12.8 (for NVIDIA RTX 40/50 series)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Step 2 — Everything else
pip install -r requirements.txt
```

> **No GPU?** Skip Step 1. The pipeline will auto-detect CPU and run without CUDA.

### 2. Add your reference images
Place **~10 photos** of your target object inside `data/raw/`.  
Supported formats: `jpg`, `jpeg`, `png`, `webp`.

### 3. (Optional) Add real backgrounds
Drop background photos (factory floors, tables, etc.) into `data/backgrounds/`.  
If omitted, the pipeline uses solid colour backgrounds automatically.

### 4. Run the pipeline
```powershell
# Standard run — 100 views, class "object"
python main.py

# Custom class, 1000 views
python main.py --num_views 1000 --class_name banana

# Resume a crashed run without redoing finished work
python main.py --num_views 1000 --class_name banana --resume

# GPU-less machine
python main.py --cpu

# Re-export only (skip generation, useful after changing backgrounds)
python main.py --skip_generation
```

### 3. Validate the Dataset (Optional)
I have included a robotics-grade validation script that checks the integrity, bounding box accuracy, and image diversity of your generated dataset before you spend hours training.

```powershell
python validate_dataset.py
```

### 4. Train with YOLO
Once generated and validated, your dataset is instantly ready for Ultralytics YOLO:

```powershell
yolo train data=data/yolo_dataset/dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
```

---

## Output Structure
```
data/
├── raw/                  ← your input photos
├── isolated/             ← background-removed PNGs  (cached)
├── generated_views/      ← synthetic variations      (cached)
├── backgrounds/          ← (optional) real backgrounds
└── yolo_dataset/
    ├── dataset.yaml      ← ready for `yolo train`
    ├── images/train/
    └── labels/train/
```

---

## All CLI Options
| Flag | Default | Description |
|------|---------|-------------|
| `--data_dir` | `data` | Root data directory |
| `--num_views` | `100` | Synthetic views to generate |
| `--class_id` | `0` | YOLO integer class ID |
| `--class_name` | `object` | Human-readable label in `dataset.yaml` |
| `--strength` | `0.6` | SD variation strength (0–1). Higher = more diversity |
| `--steps` | `20` | Denoising steps. 20 = fast, 30+ = higher quality |
| `--cpu` | off | Force CPU inference |
| `--resume` | off | Skip already-completed files |
| `--skip_generation` | off | Re-run augmentation/export only |

---

## Known Limitations
- **Multi-view 3D consistency** — SD img2img does not guarantee exact 3D geometry. For strict multi-view consistency, swap the generation backend for [Zero-1-to-3](https://github.com/cvlab-columbia/zero123) when an HF token is available.
- **Transparent/reflective objects** — rembg struggles with glass and mirrors. Manually pre-crop these images before placing them in `data/raw`.
- **First-run download** — Model weights (~4 GB) are downloaded from HuggingFace on first use. Subsequent runs are fully offline.

---

## Project Structure
```
Photo Generator/
├── main.py               ← orchestrator + CLI
├── requirements.txt
└── src/
    ├── isolation.py      ← Phase 1: background removal
    ├── generation.py     ← Phase 2: synthetic view synthesis
    └── augmentation.py   ← Phase 3 & 4: domain randomisation + YOLO export
```

---

## License
MIT — free for personal and commercial use.
