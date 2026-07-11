"""
Synthetic Dataset Generator -- Web UI
Launch with: python app.py
"""

import gc
import sys
import gradio as gr
import subprocess
import os
import glob
import shutil
import re
from pathlib import Path

# Fix Windows cp1252 charmap issues globally
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

ROOT         = Path(__file__).parent
DATA_RAW     = ROOT / "data" / "raw"
DATA_YOLO    = ROOT / "data" / "yolo_dataset" / "images" / "train"
DATA_DIR     = ROOT / "data"
SAVED_DIR    = ROOT / "saved_datasets"

# All available view angles with labels
ALL_VIEWS = [
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "top_diagonal",
    "front_tilt",
]

VIEW_LABELS = {
    "front":        "Front view",
    "back":         "Back view",
    "left":         "Left side view",
    "right":        "Right side view",
    "top":          "Top view (bird's-eye)",
    "bottom":       "Bottom view (worm's-eye)",
    "top_left":     "Top-left diagonal",
    "top_right":    "Top-right diagonal",
    "bottom_left":  "Bottom-left diagonal",
    "bottom_right": "Bottom-right diagonal",
    "top_diagonal": "45-degree elevated view",
    "front_tilt":   "Front slight tilt",
}

DEFAULT_VIEWS = ["front", "back", "left", "right", "top", "bottom", "bottom_left", "bottom_right"]


def _clear_workspace():
    """Wipes isolated/, generated_views/, and yolo_dataset/ but NOT raw/ or saved_datasets/."""
    for subdir in ["isolated", "generated_views", "yolo_dataset"]:
        p = DATA_DIR / subdir
        if p.exists():
            shutil.rmtree(str(p))
    print("  [CLEAR] Previous output cleared.")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape codes and collapse tqdm carriage-return lines."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    lines = []
    for line in text.split("\n"):
        parts = line.split("\r")
        lines.append(parts[-1])
    return "\n".join(lines)


def _safe_str(text: str) -> str:
    """Encode to utf-8 safe string, replacing unencodable characters."""
    return text.encode('utf-8', errors='replace').decode('utf-8')


def run_pipeline(uploaded_files, class_name, hf_token, selected_views, engine,
                 strength, steps, use_cpu, resume, clear_prev, use_opencv_post,
                 generation_mode, upscale_textures, lighting_variants, mask_engine,
                 scrape, scrape_candidates, scrape_keep, scrape_threshold,
                 clip_positive, clip_negative,
                 export_poses, export_masks, export_depth, physical_scale):
    """
    Generator -- yields (log_text, gallery, save_btn_update, run_btn_update) in real-time.
    The button is disabled while running and re-enabled on completion.
    """
    DATA_RAW.mkdir(parents=True, exist_ok=True)

    # -- Inject HF Token if provided
    if hf_token and hf_token.strip():
        os.environ["HF_TOKEN"] = hf_token.strip()

    # -- Clear previous output if requested
    if clear_prev:
        _clear_workspace()
        shutil.rmtree(str(DATA_RAW), ignore_errors=True)
        DATA_RAW.mkdir(parents=True, exist_ok=True)

    # -- Copy uploaded files
    if uploaded_files:
        for f in uploaded_files:
            dest = DATA_RAW / Path(f).name
            if str(f) != str(dest):
                shutil.copy(f, dest)

    raw_imgs = list(DATA_RAW.glob("*.[jJpP][pPnN][gG]*")) + \
               list(DATA_RAW.glob("*.webp")) + list(DATA_RAW.glob("*.WEBP"))
    raw_count = len(raw_imgs)

    if raw_count == 0:
        yield (
            "WARNING: No images found. Please upload photos first.",
            [],
            gr.update(interactive=False, visible=False),
            gr.update(interactive=True, value="Run Pipeline"),
            [],
            [],
        )
        return

    if not selected_views:
        yield (
            "WARNING: No views selected. Please check at least one view angle.",
            [],
            gr.update(interactive=False, visible=False),
            gr.update(interactive=True, value="Run Pipeline"),
            [],
            [],
        )
        return

    views_str = ",".join(selected_views)
    num_views = len(selected_views)

    # -- Build command
    engine_arg = "zero123" if "Zero123++" in engine else "sd15"
    cmd = [
        sys.executable, "main.py",
        "--class_name", class_name.strip() or "object",
        "--num_views",  str(num_views),
        "--views",      views_str,
        "--engine",     engine_arg,
        "--strength",   str(round(float(strength), 2)),
        "--steps",      str(int(steps)),
    ]
    if use_cpu:
        cmd.append("--cpu")
    if resume:
        cmd.append("--resume")
    if use_opencv_post:
        cmd.append("--use_opencv_post")
    if scrape:
        _pos = (clip_positive or "").strip() or "a real-life, physical photo of a genuine {class_name}"
        _neg = (clip_negative or "").strip() or "a cartoon, CGI render, digital drawing, 3D model, or toy version of a {class_name}"
        cmd += [
            "--scrape",
            "--scrape_candidates", str(int(scrape_candidates)),
            "--scrape_keep",       str(int(scrape_keep)),
            "--scrape_threshold",  str(round(float(scrape_threshold), 2)),
            "--clip_positive",     _pos,
            "--clip_negative",     _neg,
        ]
    # -- Enhancement engine flags
    gen_mode_arg = "sv3d" if "SV3D" in generation_mode else "zero123plus"
    cmd.extend(["--generation_mode", gen_mode_arg])
    if upscale_textures:
        cmd.append("--upscale_textures")
    cmd.extend(["--lighting_variants", str(int(lighting_variants))])
    mask_eng_arg = "sam2" if "SAM 2" in mask_engine else "opencv"
    cmd.extend(["--mask_engine", mask_eng_arg])
    if export_poses:
        cmd.append("--export_poses")
    if export_masks:
        cmd.append("--export_masks")
    if export_depth:
        cmd.append("--export_depth")
    cmd.extend(["--physical_scale", str(physical_scale)])

    views_display = ", ".join(VIEW_LABELS.get(v, v) for v in selected_views)
    yield (
        f"Starting -- {raw_count} source image(s)\n"
        f"Selected views: {views_display}\n"
        f"Engine: {engine_arg.upper()}\n\n",
        [],
        gr.update(interactive=False, visible=False),
        gr.update(interactive=False, value="Running..."),
        [],
        [],
    )

    # -- Stream subprocess output
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding='utf-8',
        errors='replace',
        cwd=str(ROOT),
    )

    log = f"Command: {' '.join(cmd)}\n\n"
    for raw_line in proc.stdout:
        clean = _strip_ansi(raw_line)
        log  += clean
        yield log, [], gr.update(interactive=False, visible=False), gr.update(interactive=False, value="Running..."), [], []

    proc.wait()

    # -- Collect sample output images
    # Use absolute ROOT-anchored paths so this works regardless of CWD.
    images = sorted(glob.glob(str(DATA_YOLO / "*.jpg")))[-16:]

    status = "Pipeline complete!" if proc.returncode == 0 \
             else "Finished with warnings -- check the log above."
    log += f"\n{status}\n"

    save_visible = proc.returncode == 0

    # Resolve mask and depth galleries using absolute ROOT-relative paths.
    # Relative glob calls (os.path.join("data", ...)) fail silently when the
    # process CWD differs from the project root -- always anchor to ROOT.
    mask_files  = sorted(glob.glob(str(ROOT / "data" / "masks" / "*.png")))
    depth_files = sorted(glob.glob(str(ROOT / "data" / "depth" / "*_depth.png")))

    yield (
        log,
        images,
        gr.update(interactive=True, visible=save_visible, value="Save Dataset"),
        gr.update(interactive=True, value="Run Pipeline"),
        mask_files,
        depth_files,
    )

    # -- Release gallery path lists from Gradio's generator frame to prevent
    #    RAM bloat when running many consecutive pipeline sessions.
    del images, mask_files, depth_files
    gc.collect()


def clear_raw():
    if DATA_RAW.exists():
        shutil.rmtree(str(DATA_RAW))
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    return "data/raw/ cleared -- ready for new photos.", None


def save_dataset(class_name):
    """Copies the current yolo_dataset to saved_datasets/<class_name>."""
    import datetime
    src = DATA_DIR / "yolo_dataset"
    if not src.exists():
        return "WARNING: Nothing to save -- run the pipeline first."
    name = (class_name.strip() or "dataset").replace(" ", "_")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = SAVED_DIR / f"{name}_{ts}"
    shutil.copytree(str(src), str(dest))
    return f"Dataset saved to:\n  {dest}"


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

DESCRIPTION = """
Upload photos of your object, select the viewing angles you want, then click **Run Pipeline**.
The tool removes backgrounds, generates true-3D synthetic views (Zero123++) or 2D variations,
applies domain randomisation, and outputs a **YOLO-ready annotated dataset**.
"""

with gr.Blocks(title="Synthetic Dataset Generator") as demo:

    gr.Markdown("# Synthetic Dataset Generator")
    gr.Markdown(DESCRIPTION)

    with gr.Row():

        # -- Left: Inputs
        with gr.Column(scale=1, min_width=340):

            gr.Markdown("### Source Images")
            upload = gr.File(
                label="Drag & drop photos of your object here",
                file_count="multiple",
                file_types=["image"],
            )
            with gr.Row():
                clear_btn = gr.Button("Clear data/raw/", variant="secondary", size="sm")
            clear_msg = gr.Textbox(label="", interactive=False, max_lines=1, visible=True)

            gr.Markdown("### Settings")
            class_name = gr.Textbox(
                label="Class name  (what is this object?)",
                value="object",
                placeholder="e.g.  mug   apple   screwdriver",
            )
            hf_token = gr.Textbox(
                label="Hugging Face Access Token (Optional)",
                type="password",
                placeholder="Enter your HF token starting with hf_...",
            )

            gr.Markdown("#### View Angles to Generate")
            gr.Markdown(
                "_Check the angles you want the robot to learn. "
                "Zero123++ generates these as true 3D projections._"
            )

            with gr.Group():
                with gr.Row():
                    view_front       = gr.Checkbox(label="Front",            value=True,  elem_id="view_front")
                    view_back        = gr.Checkbox(label="Back",             value=True,  elem_id="view_back")
                    view_left        = gr.Checkbox(label="Left",             value=True,  elem_id="view_left")
                    view_right       = gr.Checkbox(label="Right",            value=True,  elem_id="view_right")
                with gr.Row():
                    view_top         = gr.Checkbox(label="Top",              value=True,  elem_id="view_top")
                    view_bottom      = gr.Checkbox(label="Bottom",           value=True,  elem_id="view_bottom")
                    view_top_left    = gr.Checkbox(label="Top-Left",         value=False, elem_id="view_top_left")
                    view_top_right   = gr.Checkbox(label="Top-Right",        value=False, elem_id="view_top_right")
                with gr.Row():
                    view_bot_left    = gr.Checkbox(label="Bottom-Left",      value=True,  elem_id="view_bot_left")
                    view_bot_right   = gr.Checkbox(label="Bottom-Right",     value=True,  elem_id="view_bot_right")
                    view_top_diag    = gr.Checkbox(label="45-deg Diagonal",  value=False, elem_id="view_top_diag")
                    view_front_tilt  = gr.Checkbox(label="Front Tilt",       value=False, elem_id="view_front_tilt")

            with gr.Row():
                sel_all_btn  = gr.Button("Select All",  variant="secondary", size="sm")
                sel_none_btn = gr.Button("Clear All",   variant="secondary", size="sm")

            engine = gr.Dropdown(
                label="Generation Engine",
                choices=["True 3D Rotation (Zero123++)", "2D Variations (SD 1.5)"],
                value="True 3D Rotation (Zero123++)"
            )

            with gr.Accordion("Advanced Settings", open=False):
                strength = gr.Slider(
                    label="Generation strength  (0 = close to source, 1 = full freedom)",
                    minimum=0.1, maximum=0.95, value=0.6, step=0.05,
                )
                steps = gr.Slider(
                    label="Denoising steps  (more = higher quality, slower)",
                    minimum=10, maximum=50, value=20, step=1,
                )
                use_cpu    = gr.Checkbox(label="Force CPU mode  (no GPU)", value=False)
                resume     = gr.Checkbox(label="Resume -- skip already-generated files", value=True)
                clear_prev = gr.Checkbox(label="Clear previous output before run", value=True)
                use_opencv_post = gr.Checkbox(label="Use New OpenCV Alpha-Mask & Domain Randomization", value=True)

                gr.Markdown("---")
                gr.Markdown("#### Enhancement Engine Modules *(VRAM loaded on-demand only)*")

                generation_mode = gr.Radio(
                    label="Angle Density / View Generator",
                    choices=[
                        "Standard 6-Orthogonal Views (Zero123++)",
                        "Dense 21-Angle Orbital Crawl (SV3D)",
                    ],
                    value="Standard 6-Orthogonal Views (Zero123++)",
                    elem_id="generation_mode",
                    info="SV3D generates a continuous 21-frame orbital video and extracts evenly-spaced azimuth frames.",
                )
                mask_engine = gr.Dropdown(
                    label="Masking Engine",
                    choices=[
                        "OpenCV Thresholding (Fast)",
                        "Meta SAM 2 (Precision Boundary)",
                    ],
                    value="OpenCV Thresholding (Fast)",
                    elem_id="mask_engine",
                    info="SAM 2 produces watertight pixel-perfect masks. Requires ~3 GB VRAM and is loaded lazily.",
                )
                upscale_textures = gr.Checkbox(
                    label="Enable ControlNet 2K Texture Upscaling & Latent Sharpening",
                    value=False,
                    elem_id="upscale_textures",
                    info="Passes each isolated frame through ControlNet-Tile + SDXL-Lightning to upscale to 2048×2048.",
                )
                lighting_variants = gr.Slider(
                    label="Generated Lighting Variations per Angle",
                    minimum=1, maximum=5, value=1, step=1,
                    elem_id="lighting_variants",
                    info="Uses IC-Light to re-illuminate each frame under different lighting conditions "
                         "(studio overhead, rim light, diffuse grey) for MuJoCo domain randomization.",
                )

            with gr.Accordion("Web Scraping  (optional)", open=False):
                scrape = gr.Checkbox(
                    label="Scrape web for additional images",
                    value=False,
                    info="Downloads extra images from Bing and filters them through CLIP before use."
                )
                scrape_candidates = gr.Slider(
                    label="Max candidates to download",
                    minimum=10, maximum=200, value=50, step=10,
                )
                scrape_keep = gr.Slider(
                    label="Max validated images to keep",
                    minimum=5, maximum=50, value=15, step=5,
                )
                scrape_threshold = gr.Slider(
                    label="CLIP confidence threshold  (higher = stricter filter)",
                    minimum=0.4, maximum=0.95, value=0.65, step=0.05,
                )
                gr.Markdown(
                    "**Dynamic Contrastive CLIP Prompts** — "
                    "Use `{class_name}` as a placeholder; it will be automatically "
                    "replaced with your target object label at runtime."
                )
                clip_positive = gr.Textbox(
                    label="Positive CLIP Context",
                    value="a real-life, physical photo of a genuine {class_name}",
                    info="Images that score higher on this prompt than the negative are accepted.",
                    elem_id="clip_positive",
                )
                clip_negative = gr.Textbox(
                    label="Negative CLIP Context",
                    value="a cartoon animation, CGI render, digital drawing, 3D model, or toy version of a {class_name}",
                    info="Images that score higher on this prompt than the positive are rejected.",
                    elem_id="clip_negative",
                )

            with gr.Accordion("Humanoid Sim2Real Modalities (MuJoCo)", open=False):
                export_poses = gr.Checkbox(label="Export 6D Poses & MJCF", value=False)
                export_masks = gr.Checkbox(label="Export Semantic Binary Masks", value=False)
                export_depth = gr.Checkbox(label="Export Metric Z-Buffers", value=False)
                physical_scale = gr.Slider(minimum=0.05, maximum=2.00, value=0.20, step=0.01, label="Target Physical Scale (Meters)")

            run_btn  = gr.Button("Run Pipeline", variant="primary", size="lg")
            save_btn = gr.Button("Save Dataset", variant="secondary", size="lg", visible=False)
            save_msg = gr.Textbox(label="", interactive=False, max_lines=2, visible=True)

        # -- Right: Outputs
        with gr.Column(scale=2):
            gr.Markdown("### Live Pipeline Log")
            log_box = gr.Textbox(
                label="",
                lines=24,
                max_lines=24,
                interactive=False,
                placeholder="Log will stream here once the pipeline starts...",
            )

            gr.Markdown("### Sample Output Images  *(last 16 exported)*")
            gallery = gr.Gallery(
                label="",
                columns=4,
                height=340,
                object_fit="contain",
            )

            with gr.Accordion("Sim2Real Output Dashboard", open=True):
                gr.Markdown("### Physics Modalities Viewer\nReview your robot's newly generated spatial and semantic data.")
                with gr.Row():
                    mask_gallery = gr.Gallery(label="Semantic Binary Masks", columns=3, object_fit="contain", height="auto")
                    depth_gallery = gr.Gallery(label="Metric Depth Heatmaps", columns=3, object_fit="contain", height="auto")

    gr.Markdown("---")
    gr.Markdown(
        "**Next step:** "
        "`yolo train data=data/yolo_dataset/dataset.yaml model=yolov8n.pt epochs=50 imgsz=640`"
    )

    # -- Helpers to collect selected views into a list
    ALL_VIEW_BOXES = [
        view_front, view_back, view_left, view_right,
        view_top, view_bottom, view_top_left, view_top_right,
        view_bot_left, view_bot_right, view_top_diag, view_front_tilt,
    ]
    ALL_VIEW_KEYS = [
        "front", "back", "left", "right",
        "top", "bottom", "top_left", "top_right",
        "bottom_left", "bottom_right", "top_diagonal", "front_tilt",
    ]

    def collect_views(*checked_list):
        return [key for key, checked in zip(ALL_VIEW_KEYS, checked_list) if checked]

    selected_views = gr.State(DEFAULT_VIEWS)

    # Update selected_views state whenever any checkbox changes
    for box in ALL_VIEW_BOXES:
        box.change(
            fn=collect_views,
            inputs=ALL_VIEW_BOXES,
            outputs=[selected_views],
        )

    # Select All / Clear All buttons
    sel_all_btn.click(
        fn=lambda: [True] * len(ALL_VIEW_BOXES),
        inputs=[],
        outputs=ALL_VIEW_BOXES,
    )
    sel_none_btn.click(
        fn=lambda: [False] * len(ALL_VIEW_BOXES),
        inputs=[],
        outputs=ALL_VIEW_BOXES,
    )

    # -- Event wiring
    run_btn.click(
        fn=run_pipeline,
        inputs=[
            upload, class_name, hf_token, selected_views, engine, strength, steps,
            use_cpu, resume, clear_prev, use_opencv_post,
            generation_mode, upscale_textures, lighting_variants, mask_engine,
            scrape, scrape_candidates, scrape_keep, scrape_threshold,
            clip_positive, clip_negative,
            export_poses, export_masks, export_depth, physical_scale
        ],
        outputs=[log_box, gallery, save_btn, run_btn, mask_gallery, depth_gallery],
        show_progress="hidden",
    )

    save_btn.click(
        fn=save_dataset,
        inputs=[class_name],
        outputs=[save_msg],
    )

    clear_btn.click(
        fn=clear_raw,
        inputs=[],
        outputs=[clear_msg, upload],
    )


if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        inbrowser=True,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"),
    )
