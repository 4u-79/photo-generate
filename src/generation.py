"""
Phase 2 — Encoder-Driven Multi-View Synthesis
Generates novel image variations using Stable Diffusion img2img.
Designed for humanoid robotics datasets — covers all 8 canonical viewpoints
and applies a quality filter to reject nonsensical outputs.
"""

import os
import gc
import glob
import random
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from transformers import CLIPTextModel, pipeline
from diffusers import StableDiffusionImg2ImgPipeline
from huggingface_hub import snapshot_download

# Model used — fully public, no HF token required.
SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# Store model files flat inside the project (avoids HF symlink issues on Windows).
_HERE = Path(__file__).parent.parent
MODEL_LOCAL_DIR = str(_HERE / "models" / "sd15")
_SENTINEL = os.path.join(MODEL_LOCAL_DIR, "unet", "config.json")

# ──────────────────────────────────────────────────────────────────────────────
# Viewpoint-aware prompt system
# Each view category has a primary descriptor + optional base style suffix.
# Views are distributed evenly across ALL 8 angles so the dataset covers
# every perspective a robot camera might encounter.
# ──────────────────────────────────────────────────────────────────────────────

# All canonical view categories with prompts
VIEW_CATEGORIES = {
    "front":        "straight-on front view of a {class_name}",
    "back":         "rear view, back of a {class_name} facing camera",
    "left":         "left side profile view of a {class_name}",
    "right":        "right side profile view of a {class_name}",
    "top":          "top-down aerial bird's-eye view looking directly down at a {class_name}",
    "bottom":       "low angle view from directly below, worm's-eye view of a {class_name}",
    "top_left":     "elevated top-left angle three-quarter view of a {class_name}",
    "top_right":    "elevated top-right angle three-quarter view of a {class_name}",
    "bottom_left":  "low angle view from the bottom-left, looking up at a {class_name}",
    "bottom_right": "low angle view from the bottom-right, looking up at a {class_name}",
    "top_diagonal": "45-degree elevated three-quarter view of a {class_name}",
    "front_tilt":   "slightly tilted front-angle view of a {class_name}",
}

STYLE_SUFFIXES = [
    "photorealistic, studio lighting, white background, sharp focus",
    "product photography, neutral background, highly detailed",
    "HDR photography, soft shadows, clean surface",
    "professional photo, industrial setting, neutral background",
    "sharp image, factory floor context, realistic",
    "clean photograph, laboratory setting, detailed texture",
]

NEGATIVE_PROMPT = (
    "blurry, out of focus, duplicate objects, collage, multiple objects, "
    "text, watermark, signature, abstract, cartoon, illustration, "
    "distorted, deformed, low quality, ugly, oversaturated"
)

_VIEW_KEYS = list(VIEW_CATEGORIES.keys())

# Zero123++ outputs a grid of 6 specific views.
# We hardcode the mapping here: Front, Right, Back, Left, Top, Bottom.
# Any views requested by the UI that are NOT in this list will be ignored.
ZERO123_GRID_VIEWS = [
    "front",
    "right",
    "back",
    "left",
    "top",
    "bottom",
]


def _quality_ok(img: Image.Image, min_cv: float = 0.04) -> bool:
    """
    Rejects nearly-uniform (failed/blank) generations.
    Uses coefficient of variation on grayscale pixels.
    A mostly-white or mostly-grey image is a sign SD produced nothing useful.
    """
    arr = np.array(img.convert("L"), dtype=np.float32)
    mean = arr.mean()
    if mean < 1.0:
        return False
    cv = arr.std() / mean
    return cv > min_cv


def _ensure_model():
    """Downloads the full SD 1.5 model to a flat local directory on first run."""
    if os.path.exists(_SENTINEL):
        return
    print(f"  Downloading model to: {MODEL_LOCAL_DIR}")
    print("  (~4 GB, one-time download — subsequent runs are instant)")
    os.makedirs(MODEL_LOCAL_DIR, exist_ok=True)
    snapshot_download(
        repo_id=SD_MODEL_ID,
        local_dir=MODEL_LOCAL_DIR,
        ignore_patterns=["*.ckpt", "*.msgpack", "*.pt"],
    )
    print("  Download complete.")


class MultiViewGenerator:
    def __init__(self, device="cuda"):
        self.device = self._resolve_device(device)
        print(f"  Loading generation pipeline on [{self.device}] in fp16...")
        self.pipeline = self._load_pipeline()
        
        print("  Loading CLIP semantic validator...")
        try:
            val_device = 0 if self.device == "cuda" else -1
            self.validator = pipeline(
                "zero-shot-image-classification", 
                model="openai/clip-vit-base-patch32", 
                device=val_device
            )
            print("  Semantic validator ready.")
        except Exception as e:
            print(f"  [WARN] Could not load CLIP validator: {e}")
            self.validator = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _resolve_device(self, requested):
        if requested == "cuda" and not torch.cuda.is_available():
            print("  [WARN] CUDA not available — falling back to CPU (slower).")
            return "cpu"
        if requested == "cuda":
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)
            print(f"  GPU detected: {name} ({vram} MB VRAM)")
        return requested

    def _load_pipeline(self):
        try:
            _ensure_model()
        except Exception as exc:
            print(f"  [ERROR] Model download failed: {exc}")
            return None

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            print("  Loading text encoder...")
            text_encoder = CLIPTextModel.from_pretrained(
                MODEL_LOCAL_DIR,
                subfolder="text_encoder",
                ignore_mismatched_sizes=True,
                torch_dtype=dtype,
                local_files_only=True,
            )
            print("  Loading diffusion pipeline...")
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                MODEL_LOCAL_DIR,
                text_encoder=text_encoder,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
                local_files_only=True,
            )
            if self.device == "cuda":
                pipe.enable_model_cpu_offload()
                pipe.enable_attention_slicing()
                try:
                    pipe.enable_xformers_memory_efficient_attention()
                except Exception:
                    pass
            else:
                pipe = pipe.to(self.device)
            print("  Pipeline ready.")
            return pipe
        except Exception as exc:
            print(f"  [ERROR] Could not load generation pipeline: {exc}")
            return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_views(self, reference_images, output_dir,
                       num_views=50, class_name="object", base_name="obj",
                       strength=0.6, steps=20, guidance=7.5,
                       skip_existing=True, selected_views=None):
        """
        Generates *num_views* variations from *reference_images*, cycling
        through the selected viewpoints to ensure complete angular coverage.
        Includes a semantic validator to reject hallucinated outputs.
        """
        # Determine which view keys to cycle through
        if selected_views:
            view_keys = [v for v in selected_views if v in VIEW_CATEGORIES]
        else:
            view_keys = _VIEW_KEYS
        if not view_keys:
            view_keys = _VIEW_KEYS
        if self.pipeline is None:
            print("  [SKIP] Pipeline not loaded — no views will be generated.")
            return

        if not reference_images:
            print("  [SKIP] No reference images provided.")
            return

        os.makedirs(output_dir, exist_ok=True)

        generated = 0
        rejected = 0
        attempts = 0
        i = 0   # successful view counter

        while i < num_views:
            out_path = os.path.join(output_dir, f"{base_name}_view_{i:04d}.png")

            if skip_existing and os.path.exists(out_path):
                i += 1
                generated += 1
                continue

            ref_path = random.choice(reference_images)
            try:
                ref_img = Image.open(ref_path).convert("RGB").resize((512, 512))
            except Exception as exc:
                print(f"  [WARN] Cannot open {ref_path}: {exc}")
                i += 1
                continue

            # Cycle through selected view categories for guaranteed coverage
            view_key   = view_keys[i % len(view_keys)]
            view_desc  = VIEW_CATEGORIES[view_key].format(class_name=class_name)
            style      = random.choice(STYLE_SUFFIXES)
            prompt     = f"{view_desc}, {style}"

            seed      = random.randint(0, 2 ** 31 - 1)
            generator = torch.Generator(device=self.device).manual_seed(seed)

            print(f"  [{i + 1}/{num_views}] angle={view_key:<13} seed={seed}")

            try:
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    image=ref_img,
                    strength=strength,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                ).images[0]

                # Quality gate 1: Reject blank/failed generations
                if not _quality_ok(result):
                    rejected += 1
                    attempts += 1
                    print(f"  [QUALITY] Rejected blank output for view {i} — retrying with new seed.")
                    if attempts > num_views * 2:
                        print("  [WARN] Too many rejections — possible pipeline issue.")
                        i += 1   # advance anyway to avoid infinite loop
                    continue   # retry same view slot with new seed

                # Quality gate 2: Semantic validation (is it still the right object?)
                if self.validator is not None:
                    good_label = f"a clear photo of a {class_name}"
                    bad_labels = [
                        "a chaotic, distorted, or blurry mess",
                        "a photo of a completely different object"
                    ]
                    preds = self.validator(result, candidate_labels=[good_label] + bad_labels)
                    top_label = preds[0]["label"]
                    if top_label != good_label:
                        rejected += 1
                        attempts += 1
                        print(f"  [VALIDATION] Rejected mutation: CLIP flagged as '{top_label}' — retrying.")
                        if attempts > num_views * 2:
                            print("  [WARN] Too many rejections — advancing to next view.")
                            i += 1
                        continue

                result.save(out_path)
                i += 1
                generated += 1
                attempts = 0

            except torch.cuda.OutOfMemoryError:
                print("  [OOM] GPU out of memory — clearing cache and skipping this view.")
                torch.cuda.empty_cache()
                gc.collect()
                i += 1  # skip rather than infinite retry

            except Exception as exc:
                print(f"  [ERROR] view {i}: {exc}")
                i += 1

        print(f"  Done -- {generated}/{num_views} views saved, {rejected} bad outputs rejected.")


class Zero123Generator:
    def __init__(self, device="cuda"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Loading Zero123++ pipeline on [{self.device}]...")
        try:
            import os
            from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
            from transformers import CLIPVisionModelWithProjection
            
            hf_token = os.environ.get("HF_TOKEN")
            if not hf_token:
                print("  [WARN] HF_TOKEN environment variable not set. Using unauthenticated requests.")

            vision_encoder = CLIPVisionModelWithProjection.from_pretrained(
                "sudo-ai/zero123plus-v1.1", subfolder="vision_encoder", ignore_mismatched_sizes=True, token=hf_token
            )

            self.pipeline = DiffusionPipeline.from_pretrained(
                "sudo-ai/zero123plus-v1.1", 
                custom_pipeline="sudo-ai/zero123plus-pipeline",
                vision_encoder=vision_encoder,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True,
                local_files_only=False,
                use_safetensors=False,
                token=hf_token
            )
            
            # --- Phase 1: Weights & Authentication Validation ---
            if self.pipeline.vision_encoder.training:
                raise RuntimeError("Weights failed to load properly (vision_encoder is in training mode). Check HF Token Auth.")
            
            first_param = next(self.pipeline.vision_encoder.parameters())
            std_val = first_param.std().item()
            print(f"  [DEBUG] vision_encoder weights std: {std_val:.6f}")
            if std_val < 1e-4:
                raise RuntimeError("Weights failed to load properly (weights are empty or constant). Check HF Token Auth.")
            # ----------------------------------------------------
            
            self.pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(
                self.pipeline.scheduler.config, timestep_spacing='trailing'
            )
            self.pipeline.to(self.device)
            print("  Zero123++ Pipeline ready.")
        except Exception as exc:
            print(f"  [ERROR] Could not load Zero123++: {exc}")
            self.pipeline = None

    def generate_views(self, reference_images, output_dir,
                       num_views=6, class_name="object", base_name="obj",
                       strength=0.0, steps=50, guidance=0.0,
                       skip_existing=True, selected_views=None):
        """
        Runs Zero123++ on each reference image, slices the 3x2 output grid into
        6 individual view tiles, and only saves those in selected_views.
        """
        if not self.pipeline or not reference_images:
            print("  [SKIP] Zero123++ pipeline not loaded or no reference images.")
            return

        # Determine which of the 6 grid positions to save
        keep_views = set(selected_views) if selected_views else set(ZERO123_GRID_VIEWS)

        os.makedirs(output_dir, exist_ok=True)

        generated = 0
        for idx, ref_path in enumerate(reference_images):
            if generated >= num_views:
                break
                
            try:
                cond_img = Image.open(ref_path).convert("RGBA")
                
                # Preprocessing Padding: Scale object so it only occupies 85% of the frame
                alpha = np.array(cond_img)[:, :, 3]
                ys, xs = np.where(alpha > 10)
                if len(ys) > 0:
                    x_min, x_max = xs.min(), xs.max()
                    y_min, y_max = ys.min(), ys.max()
                    obj_w = x_max - x_min
                    obj_h = y_max - y_min
                    obj_size = max(obj_w, obj_h)
                    
                    # Crop the actual object out of the original canvas
                    cropped_obj = cond_img.crop((x_min, y_min, x_max, y_max))
                    
                    target_size = int(obj_size / 0.85)
                    # Create a new padded RGBA canvas
                    padded_img = Image.new('RGBA', (target_size, target_size), (0, 0, 0, 0))
                    
                    # Paste the tightly cropped object exactly into the center
                    paste_x = (target_size - obj_w) // 2
                    paste_y = (target_size - obj_h) // 2
                    padded_img.paste(cropped_obj, (paste_x, paste_y))
                    
                    # Resize back to model expected size (320 is default for Zero123, but we'll use 512 and let pipeline scale if needed)
                    cond_img = padded_img.resize((512, 512), Image.Resampling.LANCZOS)

                # Zero123++ expects an object on a grey background
                bg = Image.new('RGBA', cond_img.size, (127, 127, 127, 255))
                cond_img_grey_bg = Image.alpha_composite(bg, cond_img).convert("RGB")
                
                # --- Phase 2: Preprocessing & Bounding Box Inspection ---
                debug_preprocessed_path = os.path.join(output_dir, f"debug_preprocessed_input_{idx}.png")
                cond_img_grey_bg.save(debug_preprocessed_path)
                
                alpha_np_padded = np.array(cond_img)[:, :, 3]
                ys_pad, xs_pad = np.where(alpha_np_padded > 10)
                if len(ys_pad) > 0:
                    bbox_area = (xs_pad.max() - xs_pad.min()) * (ys_pad.max() - ys_pad.min())
                    total_area = cond_img.width * cond_img.height
                    coverage_pct = (bbox_area / total_area) * 100
                    print(f"  [DEBUG] Saved preprocessed input: {os.path.basename(debug_preprocessed_path)}")
                    print(f"  [DEBUG] Canvas coverage: {coverage_pct:.2f}% (Target: ~80-85%)")
                # --------------------------------------------------------
            except Exception as e:
                print(f"  [WARN] Cannot process {ref_path}: {e}")
                continue

            print(f"  [Zero123++] Projecting 3D views for {os.path.basename(ref_path)}...")
            try:
                # --- Phase 3: Pipeline Hyperparameter Audit ---
                # Clamp to exact values for production YOLO training runs
                actual_guidance = 3.5
                actual_steps = 50
                
                assert 3.0 <= actual_guidance <= 4.0, f"guidance_scale {actual_guidance} out of bounds (Zero123++ requires 3.0-4.0)"
                assert 35 <= actual_steps <= 50, f"num_inference_steps {actual_steps} out of bounds (Zero123++ requires 35-50)"
                
                print(f"  [DEBUG] Hyperparameter Audit - guidance_scale: {actual_guidance}")
                print(f"  [DEBUG] Hyperparameter Audit - num_inference_steps: {actual_steps}")
                print(f"  [DEBUG] Hyperparameter Audit - Input tensor shape: {cond_img_grey_bg.size} (WxH)")
                # ----------------------------------------------

                # Set explicit CFG scale (guidance_scale) to 3.5 to prevent structural collapse
                result_grid = self.pipeline(
                    cond_img_grey_bg, 
                    num_inference_steps=actual_steps,
                    guidance_scale=actual_guidance
                ).images[0]
            except Exception as e:
                print(f"  [ERROR] Zero123++ generation failed: {e}")
                continue
            
            # --- Phase 4: Raw Output Canvas Capturing ---
            debug_raw_grid_path = os.path.join(output_dir, f"debug_raw_3x2_grid_{idx}.png")
            result_grid.save(debug_raw_grid_path)
            print(f"  [DEBUG] Captured raw 3x2 grid output: {os.path.basename(debug_raw_grid_path)}")
            # --------------------------------------------
            
            w, h = result_grid.size
            # Dynamically determine rows and columns based on aspect ratio
            # Zero123++ v1.1 typically outputs 2 columns x 3 rows (640x960)
            if w > h:
                cols, rows = 3, 2
            else:
                cols, rows = 2, 3
                
            tile_w = w // cols
            tile_h = h // rows
            saved_this = 0

            for i in range(6):
                vname = ZERO123_GRID_VIEWS[i]
                # Only save this tile if the user selected this view
                if vname not in keep_views:
                    continue
                row = i // cols
                col = i % cols
                left = col * tile_w
                top  = row * tile_h
                tile = result_grid.crop((left, top, left + tile_w, top + tile_h))
                out_path = os.path.join(output_dir, f"{base_name}_{idx:02d}_{vname}.png")
                if skip_existing and os.path.exists(out_path):
                    saved_this += 1
                    generated  += 1
                    continue
                tile.save(out_path)
                saved_this += 1
                generated  += 1

            print(f"  [Zero123++] Saved {saved_this} view(s) for image {idx+1}.")
        print(f"  Done -- {generated} true 3D views saved.")


if __name__ == "__main__":
    refs = glob.glob("data/isolated/*.png")
    if refs:
        gen = MultiViewGenerator()
        gen.generate_views(refs, "data/generated_views", num_views=8, class_name="mug")
    else:
        print("No isolated images found. Run isolation.py first.")
