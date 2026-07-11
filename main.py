"""
Zero-Shot Multi-Angle Synthetic Dataset Generator
=================================================
Generates a YOLO-ready annotated dataset from a small set of reference images.

Usage:
    python main.py --class_name mug
    python main.py --class_name mug --scrape
    python main.py --class_name apple --views front,back,top,bottom
    python main.py --resume
"""

import os
import sys
import glob
import time
import argparse
import logging

# Fix Windows cp1252 charmap issues
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# All valid view names
VALID_VIEWS = [
    "front", "back", "left", "right",
    "top", "bottom",
    "top_left", "top_right",
    "bottom_left", "bottom_right",
    "top_diagonal", "front_tilt",
]

DEFAULT_VIEWS = "front,back,left,right,top,bottom,bottom_left,bottom_right"


def setup_directories(base_dir):
    dirs = {
        "raw":         os.path.join(base_dir, "raw"),
        "isolated":    os.path.join(base_dir, "isolated"),
        "generated":   os.path.join(base_dir, "generated_views"),
        "scraped":     os.path.join(base_dir, "scraped"),
        "scraped_iso": os.path.join(base_dir, "scraped_isolated"),
        "backgrounds": os.path.join(base_dir, "backgrounds"),
        "yolo":        os.path.join(base_dir, "yolo_dataset"),
        "masks":       os.path.join(base_dir, "masks"),
        "depth":       os.path.join(base_dir, "depth"),
        "mujoco":      os.path.join(base_dir, "mujoco_scenes"),
        # Enhancement module output directories
        "textures":    os.path.join(base_dir, "yolo_dataset", "textures"),
        "sam2_masks":  os.path.join(base_dir, "yolo_dataset", "masks"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def parse_args():
    p = argparse.ArgumentParser(
        description="Training-Free Multi-Angle Dataset Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_dir",    default="data",     help="Root data directory")
    p.add_argument("--num_views",   type=int, default=None,
                   help="Total synthetic views to generate (overrides --views count if set)")
    p.add_argument("--views",       default=DEFAULT_VIEWS,
                   help="Comma-separated list of view angles to generate. "
                        f"Valid values: {', '.join(VALID_VIEWS)}")
    p.add_argument("--class_id",    type=int, default=0,   help="YOLO class ID integer")
    p.add_argument("--class_name",  default="object",      help="Human-readable class label")
    p.add_argument("--strength",    type=float, default=0.6,
                   help="SD img2img strength (0-1). Higher = more variation.")
    p.add_argument("--steps",       type=int, default=20,
                   help="Diffusion denoising steps (20 is fast; 30+ for higher quality).")
    p.add_argument("--cpu",         action="store_true",
                   help="Force CPU inference (slower but works without a GPU).")
    p.add_argument("--resume",      action="store_true",
                   help="Skip already-completed files (safe for resuming after crash).")
    p.add_argument("--engine",      choices=["sd15", "zero123"], default="zero123",
                   help="Engine for USER images: zero123 (3D, recommended) or sd15 (2D).")
    p.add_argument("--skip_generation", action="store_true",
                   help="Skip Phase 2 and only re-run augmentation/export on existing views.")
    p.add_argument("--use_opencv_post", action="store_true",
                   help="Use new OpenCV post-processing instead of rembg.")
    # -- Scraping options
    p.add_argument("--scrape",      action="store_true",
                   help="Scrape the web for additional images of the class.")
    p.add_argument("--scrape_candidates", type=int, default=50,
                   help="Max images to download before CLIP filtering.")
    p.add_argument("--scrape_keep", type=int, default=15,
                   help="Max validated scraped images to keep.")
    p.add_argument("--scrape_threshold", type=float, default=0.65,
                   help="CLIP confidence threshold for accepting scraped images (0-1).")
    p.add_argument("--clip_positive", type=str,
                   default="a real-life, physical photo of a genuine {class_name}",
                   help="Positive CLIP prompt template. Use {class_name} as placeholder.")
    p.add_argument("--clip_negative", type=str,
                   default="a cartoon animation, CGI render, digital drawing, 3D model, or toy version of a {class_name}",
                   help="Negative CLIP prompt template. Use {class_name} as placeholder.")
    
    # -- Sim2Real Modalities
    p.add_argument('--export_poses',    action='store_true', help='Export 6D poses and MJCF XML')
    p.add_argument('--export_masks',    action='store_true', help='Export binary masks')
    p.add_argument('--export_depth',    action='store_true', help='Export metric depth maps')
    p.add_argument('--physical_scale',  type=float, default=0.20, help='Target scale in meters')

    # -- Enhancement Engine Modules (lazy-loaded; VRAM allocated only when enabled)
    p.add_argument('--generation_mode',
                   choices=['zero123plus', 'sv3d'], default='zero123plus',
                   help='View generation backend. sv3d produces a 21-frame orbital pass.')
    p.add_argument('--upscale_textures', action='store_true',
                   help='Run ControlNet-Tile + SDXL-Lightning upscale to 2048x2048.')
    p.add_argument('--lighting_variants', type=int, default=1,
                   help='IC-Light illumination passes per angle (1 = disabled, max 5).')
    p.add_argument('--mask_engine',
                   choices=['opencv', 'sam2'], default='opencv',
                   help='Masking backend. sam2 = Meta SAM 2 precision boundary isolation.')

    return p.parse_args()


def parse_views(views_str: str) -> list:
    """Parse and validate the comma-separated --views argument."""
    views = [v.strip().lower() for v in views_str.split(",") if v.strip()]
    invalid = [v for v in views if v not in VALID_VIEWS]
    if invalid:
        log.warning(f"  Unknown view(s) ignored: {invalid}")
    views = [v for v in views if v in VALID_VIEWS]
    if not views:
        log.warning("  No valid views specified, falling back to defaults.")
        views = DEFAULT_VIEWS.split(",")
    return views


def main():
    args = parse_args()
    device = "cpu" if args.cpu else "cuda"

    # Parse and validate selected views
    selected_views = parse_views(args.views)
    num_views = args.num_views if args.num_views else len(selected_views)

    t0 = time.time()
    log.info("=" * 55)
    log.info("  Synthetic Dataset Generator -- Starting")
    log.info("=" * 55)
    
    # ---------------------------------------------------------
    # Quality Gate Implementation
    # ---------------------------------------------------------
    log.info("  Running Pipeline Validation Gates...")
    import subprocess
    val_script = os.path.abspath(os.path.join(os.path.dirname(__file__), "tests", "validate_pipeline.py"))
    if os.path.exists(val_script):
        ret = subprocess.run([sys.executable, val_script])
        if ret.returncode != 0:
            log.critical("  [CRITICAL] Mathematical pipeline validation failed. Aborting generation.")
            sys.exit(1)
        log.info("  Validation passed successfully.")
    else:
        log.warning("  Validation script not found. Skipping quality gate.")

    log.info(f"  Class:    {args.class_name}")
    log.info(f"  Views:    {', '.join(selected_views)}")
    log.info(f"  Engine:   {args.engine.upper()}")
    log.info(f"  Device:   {device.upper()}")
    log.info(f"  GenMode:  {args.generation_mode.upper()}")
    log.info(f"  Masking:  {args.mask_engine.upper()}")
    if args.upscale_textures:
        log.info("  Upscale:  ControlNet 2K ENABLED")
    if args.lighting_variants > 1:
        log.info(f"  ICLight:  {args.lighting_variants} variants/angle ENABLED")

    dirs = setup_directories(args.data_dir)

    # -- Check raw images
    raw_images = sorted(glob.glob(os.path.join(dirs["raw"], "*.*")))
    if not raw_images:
        log.error(
            f"No source images found in [{dirs['raw']}].\n"
            "Place your reference photos there and re-run."
        )
        sys.exit(1)
    log.info(f"  Found {len(raw_images)} raw source image(s).")

    # -- Phase 1: Isolation
    log.info("\n--- Phase 1: Background Removal & Isolation ---")
    from src.isolation import isolate_dataset
    isolate_dataset(
        dirs["raw"], dirs["isolated"],
        target_size=(512, 512),
        skip_existing=args.resume,
    )

    isolated = sorted(glob.glob(os.path.join(dirs["isolated"], "*.png")))
    if not isolated:
        log.error("Isolation produced no output images. Check your raw images and try again.")
        sys.exit(1)

    # -- Phase 2A: Zero123++ on USER images FIRST (always)
    if not args.skip_generation:
        log.info("\n--- Phase 2A: 3D View Generation (Zero123++) on USER images ---")
        log.info("  [ORDER] User images processed first -- guaranteed 3D angles before anything else.")
        from src.generation import Zero123Generator
        z123 = Zero123Generator(device=device)
        z123_out = os.path.join(dirs["generated"], "user_3d")
        os.makedirs(z123_out, exist_ok=True)
        z123.generate_views(
            reference_images=isolated,
            output_dir=z123_out,
            num_views=len(isolated) * 6,  # Zero123++ always does 6 views
            class_name=args.class_name,
            steps=args.steps,
            skip_existing=args.resume,
            selected_views=selected_views,
        )
        log.info(f"  Phase 2A complete -- 3D views ready in: {z123_out}")

        # -- Phase 2B: Optional SD 1.5 on user images (if sd15 engine selected)
        if args.engine == "sd15":
            log.info(f"\n--- Phase 2B: SD 1.5 Variations on USER images ---")
            from src.generation import MultiViewGenerator
            sd15 = MultiViewGenerator(device=device)
            sd15_out = os.path.join(dirs["generated"], "user_sd15")
            os.makedirs(sd15_out, exist_ok=True)
            sd15.generate_views(
                reference_images=isolated,
                output_dir=sd15_out,
                num_views=num_views,
                class_name=args.class_name,
                strength=args.strength,
                steps=args.steps,
                skip_existing=args.resume,
                selected_views=selected_views,
            )

        # -- Phase 2C: [Optional] Scrape + CLIP + SD 1.5 on scraped images
        if args.scrape:
            log.info(f"\n--- Phase 2C: Web Scraping for '{args.class_name}' ---")
            from src.scraper import WebScraper
            from src.isolation import isolate_dataset

            scrape_raw_dir = os.path.join(dirs["scraped"], args.class_name)
            scraper = WebScraper(
                class_name=args.class_name,
                output_dir=scrape_raw_dir,
                clip_threshold=args.scrape_threshold,
                clip_positive=args.clip_positive,
                clip_negative=args.clip_negative,
            )
            scraped_paths = scraper.scrape(
                max_candidates=args.scrape_candidates,
                max_keep=args.scrape_keep,
            )

            if scraped_paths:
                log.info(f"\n--- Phase 2C-i: Isolating {len(scraped_paths)} scraped image(s) ---")
                isolate_dataset(
                    scrape_raw_dir,
                    dirs["scraped_iso"],
                    target_size=(512, 512),
                    skip_existing=args.resume,
                )
                scraped_isolated = sorted(
                    glob.glob(os.path.join(dirs["scraped_iso"], "*.png"))
                )

                if scraped_isolated:
                    log.info(f"\n--- Phase 2C-ii: SD 1.5 Variations on scraped images ---")
                    from src.generation import MultiViewGenerator
                    sd_scrape = MultiViewGenerator(device=device)
                    scrape_gen_out = os.path.join(dirs["generated"], "scraped_sd15")
                    os.makedirs(scrape_gen_out, exist_ok=True)
                    views_per = max(4, num_views // max(len(scraped_isolated), 1))
                    sd_scrape.generate_views(
                        reference_images=scraped_isolated,
                        output_dir=scrape_gen_out,
                        num_views=views_per * len(scraped_isolated),
                        class_name=args.class_name,
                        strength=args.strength,
                        steps=args.steps,
                        skip_existing=args.resume,
                        selected_views=selected_views,
                    )
            else:
                log.warning("  No scraped images passed the CLIP quality gate.")
    else:
        log.info("\n--- Phase 2: Skipped (--skip_generation) ---")

    # =========================================================================
    # Phase 2D  : Enhancement Engine Modules (lazy-loaded, VRAM on demand)
    # =========================================================================
    # Collect the full set of generated views once here; all modules below
    # operate on this list and write their outputs to dedicated sub-dirs.
    generated_images = sorted(
        glob.glob(os.path.join(dirs["generated"], "**", "*.png"), recursive=True)
    )

    # -------------------------------------------------------------------------
    # Module A: SV3D Dense Orbital Crawl (replaces / supplements Zero123++)
    # -------------------------------------------------------------------------
    if args.generation_mode == "sv3d" and not args.skip_generation and isolated:
        log.info("\n--- Phase 2D-A: SV3D Dense 21-Angle Orbital Crawl ---")
        try:
            from src.enhancement_processor import run_sv3d_orbital  # lazy import
            sv3d_out = os.path.join(dirs["generated"], "sv3d_orbital")
            os.makedirs(sv3d_out, exist_ok=True)
            sv3d_frames = run_sv3d_orbital(
                reference_images=isolated,
                output_dir=sv3d_out,
                device=device,
                num_frames=21,
                skip_existing=args.resume,
            )
            generated_images = sorted(set(generated_images + sv3d_frames))
            log.info(f"  SV3D complete -- {len(sv3d_frames)} orbital frame(s) added.")
        except Exception as e:
            log.warning(f"  [SV3D SKIP] Module failed: {e} -- falling back to Zero123++ output.")

    # -------------------------------------------------------------------------
    # Module B: Meta SAM 2 Precision Boundary Masking
    # -------------------------------------------------------------------------
    if args.mask_engine == "sam2" and generated_images:
        log.info("\n--- Phase 2D-B: SAM 2 Precision Boundary Masking ---")
        try:
            from src.enhancement_processor import run_sam2_masking  # lazy import
            sam2_ok, sam2_fail = run_sam2_masking(
                image_paths=generated_images,
                output_dir=dirs["sam2_masks"],
                device=device,
            )
            log.info(f"  SAM 2 masking -- {sam2_ok} succeeded / {sam2_fail} skipped.")
        except Exception as e:
            log.warning(f"  [SAM2 SKIP] Module failed: {e} -- falling back to OpenCV masks.")

    # -------------------------------------------------------------------------
    # Module C: ControlNet-Tile + SDXL-Lightning 2K Texture Upscaling
    # -------------------------------------------------------------------------
    if args.upscale_textures and generated_images:
        log.info("\n--- Phase 2D-C: ControlNet 2K Texture Upscaling ---")
        try:
            from src.enhancement_processor import run_controlnet_upscale  # lazy import
            up_ok, up_fail = run_controlnet_upscale(
                image_paths=generated_images,
                output_dir=dirs["textures"],
                device=device,
                target_size=2048,
                skip_existing=args.resume,
            )
            log.info(f"  ControlNet upscale -- {up_ok} upscaled / {up_fail} skipped.")
        except Exception as e:
            log.warning(f"  [UPSCALE SKIP] Module failed: {e} -- original-resolution frames retained.")

    # -------------------------------------------------------------------------
    # Module D: IC-Light Ambient Illumination Domain Randomization
    # -------------------------------------------------------------------------
    if args.lighting_variants > 1 and generated_images:
        log.info(f"\n--- Phase 2D-D: IC-Light Domain Randomization ({args.lighting_variants} variants/angle) ---")
        try:
            from src.enhancement_processor import run_iclight_variants  # lazy import
            ic_ok, ic_fail = run_iclight_variants(
                image_paths=generated_images,
                output_dir=dirs["textures"],
                device=device,
                num_variants=args.lighting_variants,
                skip_existing=args.resume,
            )
            log.info(f"  IC-Light -- {ic_ok} variant(s) generated / {ic_fail} frame(s) skipped.")
        except Exception as e:
            log.warning(f"  [ICLIGHT SKIP] Module failed: {e} -- single-light frames retained.")

    # Refresh generated_images after all enhancement modules have run so that
    # the Sim2Real modalities loop below operates on the complete final set.
    generated_images = sorted(
        glob.glob(os.path.join(dirs["generated"], "**", "*.png"), recursive=True)
    )
    if generated_images and (args.export_masks or args.export_depth or args.export_poses):
        log.info("\n--- Sim2Real Modalities Processing ---")
        
        depth_estimator = None
        if args.export_depth:
            from src.depth_estimator import DepthEstimator
            depth_estimator = DepthEstimator(device=device)

        if args.export_poses:
            from src.spatial_engine import SpatialEngine
            from src.mujoco_bridge import MuJoCoBridge
            spatial_engine = SpatialEngine()
            mujoco_bridge = MuJoCoBridge()

        if args.export_masks:
            from src.post_process import extract_strict_binary_mask

        # Determine angle mappings
        view_angles = {
            "front": (0, 0), "back": (180, 0), "left": (-90, 0), "right": (90, 0),
            "top": (0, 90), "bottom": (0, -90), "top_left": (-45, 45),
            "top_right": (45, 45), "bottom_left": (-45, -45),
            "bottom_right": (45, -45), "top_diagonal": (45, 30), "front_tilt": (0, 15)
        }

        for img_path in generated_images:
            basename = os.path.basename(img_path)
            vname = None
            for v in VALID_VIEWS:
                if basename.endswith(f"_{v}.png"):
                    vname = v
                    break

            if not vname:
                continue

            # ----------------------------------------------------------------
            # Per-frame isolation: a corrupt image or degenerate depth bounds
            # must never crash the entire dataset generation run.  Log and skip.
            # ----------------------------------------------------------------
            try:
                if args.export_masks:
                    os.makedirs(dirs["masks"], exist_ok=True)
                    mask_out = os.path.join(dirs["masks"], basename)
                    extract_strict_binary_mask(img_path, output_path=mask_out)

                if args.export_depth:
                    z_metric = depth_estimator.estimate_metric_depth(
                        img_path, physical_scale_meters=args.physical_scale
                    )
                    os.makedirs(dirs["depth"], exist_ok=True)
                    npy_out = os.path.join(dirs["depth"], basename.replace('.png', '.npy'))
                    png_out = os.path.join(dirs["depth"], basename.replace('.png', '_depth.png'))
                    depth_estimator.save_depth_map(z_metric, output_png_path=png_out, output_npy_path=npy_out)

                if args.export_poses:
                    azimuth, elevation = view_angles.get(vname, (0, 0))
                    T, quat = spatial_engine.calculate_pose(azimuth_deg=azimuth, elevation_deg=elevation, distance=1.5)
                    os.makedirs(dirs["mujoco"], exist_ok=True)
                    xml_out = os.path.join(dirs["mujoco"], basename.replace('.png', '.xml'))
                    
                    variant_paths = None
                    if args.lighting_variants > 1:
                        # Find matching textures in dirs["textures"]
                        base_stem = basename.replace('.png', '')
                        v_paths = sorted(glob.glob(os.path.join(dirs["textures"], f"{base_stem}_light*.png")))
                        if v_paths:
                            variant_paths = [os.path.abspath(p) for p in v_paths]
                            
                    mujoco_bridge.generate_mjcf(
                        xml_out, 
                        T_mujoco=T, 
                        quat_mujoco=quat,
                        lighting_variant_paths=variant_paths
                    )

            except Exception as frame_err:  # noqa: BLE001
                log.warning(
                    f"  [SKIP] Sim2Real frame failed for '{basename}': {frame_err}  -- continuing."
                )
                
        if depth_estimator:
            import gc
            import torch
            del depth_estimator
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    # -- Phase 3 & 4: Augmentation & Export
    if args.use_opencv_post:
        log.info("\n--- Phase 3 & 4: Domain Randomisation & YOLO Export (OpenCV) ---")
        from src.post_process import run_post_processing_loop
        run_post_processing_loop(
            input_dir=dirs["generated"],
            bg_dir=dirs["backgrounds"],
            output_dir=dirs["yolo"],
            class_id=args.class_id,
            class_name=args.class_name
        )
    else:
        log.info("\n--- Phase 3 & 4: Domain Randomisation & YOLO Export ---")
        from src.augmentation import DomainRandomizer
        dr = DomainRandomizer(bg_dir=dirs["backgrounds"])
        dr.process_and_export(
            generated_views_dir=dirs["generated"],
            output_yolo_dir=dirs["yolo"],
            class_id=args.class_id,
            class_name=args.class_name,
            skip_existing=args.resume,
        )

    # -- Summary
    elapsed = time.time() - t0
    yolo_images = glob.glob(os.path.join(dirs["yolo"], "images", "train", "*.jpg"))
    log.info("\n" + "=" * 55)
    log.info("  Pipeline complete!")
    log.info(f"  Dataset: {os.path.abspath(dirs['yolo'])}")
    log.info(f"  Images:  {len(yolo_images)}")
    log.info(f"  Views:   {', '.join(selected_views)}")
    log.info(f"  Time:    {elapsed:.1f}s")
    log.info("=" * 55)
    log.info(
        "\nNext step -- train with Ultralytics YOLO:\n"
        f"  yolo train data={os.path.join(os.path.abspath(dirs['yolo']), 'dataset.yaml')}"
        " model=yolov8n.pt epochs=50 imgsz=640"
    )


if __name__ == "__main__":
    main()
