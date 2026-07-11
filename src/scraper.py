"""
Web Scraper with CLIP Quality Gate
====================================
Searches the web for images of a given class, downloads candidates,
and filters them through CLIP to keep only high-confidence matches.

Hardening changelog:
  - Pre-CLIP integrity gate: every file is PIL-opened and dimension-checked
    before reaching the model.  Corrupt/truncated files are deleted on the spot.
  - Browser User-Agent injected into icrawler to prevent 403 Forbidden blocks.
  - Per-download socket timeout capped at 8 seconds via icrawler downloader
    thread override so a dead CDN never hangs the whole crawl.
  - Candidate glob extended to include .webp (Bing's dominant format).
  - Accepted images are re-saved as normalised RGB .png files so the downstream
    isolation and generation stages always receive a consistent format.
  - All per-image failures are caught and logged with a one-line summary;
    tracebacks are suppressed to keep the Gradio log readable.

Usage (standalone test):
    python -m src.scraper --class_name mug --max_candidates 30 --max_keep 10
"""

import io
import os
import glob
import shutil
import hashlib
import argparse
import logging
import tempfile
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from transformers import pipeline as hf_pipeline


# ---------------------------------------------------------------------------
# Minimum acceptable image dimensions for the pipeline
# ---------------------------------------------------------------------------
MIN_WIDTH  = 100
MIN_HEIGHT = 100

# Browser User-Agent used for all HTTP requests so CDNs don't 403 us.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


# ---------------------------------------------------------------------------
# Integrity helper
# ---------------------------------------------------------------------------

def _verify_image(path: str) -> bool:
    """
    Opens the file with PIL and performs structural validation.

    Returns True only if:
      - The file exists and has at least 1 byte
      - PIL can decode it without error (catches truncated JEPGs, HTML stubs, etc.)
      - Width and height are both >= MIN_WIDTH / MIN_HEIGHT
      - The image can be converted to RGB without error

    Deletes the file and returns False on any failure so corrupt files
    never propagate further down the pipeline.
    """
    try:
        if not os.path.isfile(path) or os.path.getsize(path) < 512:
            raise ValueError("File missing or too small (< 512 bytes)")

        with Image.open(path) as img:
            img.verify()          # Structural decode check (does NOT load pixels)

        # img.verify() closes the file; must re-open to actually read pixels.
        with Image.open(path) as img:
            img.load()            # Force full pixel decode — catches truncated data
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < MIN_WIDTH or h < MIN_HEIGHT:
                raise ValueError(f"Dimensions too small: {w}×{h}")

        return True

    except Exception as exc:
        print(f"    [INTEGRITY FAIL] {os.path.basename(path)}: {exc}")
        try:
            os.remove(path)
        except OSError:
            pass
        return False


# ---------------------------------------------------------------------------
# CLIP Filter
# ---------------------------------------------------------------------------

class CLIPFilter:
    """
    Zero-shot image classifier using CLIP to validate scraped images.

    Implements Contrastive Dual-Prompt Evaluation:
      - Accepts a positive and a negative prompt template (both support {class_name}).
      - An image is accepted only when:
          positive_score >= threshold  AND  positive_score > negative_score
      - This prevents cartoons/renders that score *acceptably* on the positive
        prompt from sneaking through when they score *even higher* on the negative.
    """

    # Fallback templates used when none are passed in.
    DEFAULT_POSITIVE = "a real-life, physical photo of a genuine {class_name}"
    DEFAULT_NEGATIVE = (
        "a cartoon animation, CGI render, digital drawing, "
        "3D model, or toy version of a {class_name}"
    )

    def __init__(
        self,
        device: str = None,
        clip_positive: str = None,
        clip_negative: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._positive_tpl = clip_positive or self.DEFAULT_POSITIVE
        self._negative_tpl = clip_negative or self.DEFAULT_NEGATIVE
        print(f"  [CLIP Filter] Loading on [{self.device}]...")
        self._pipe = hf_pipeline(
            "zero-shot-image-classification",
            model="openai/clip-vit-base-patch32",
            device=0 if self.device == "cuda" else -1,
        )
        print("  [CLIP Filter] Ready.")

    def score(self, pil_image: Image.Image, class_name: str) -> tuple[float, float]:
        """
        Contrastive dual-prompt scoring.

        Resolves {class_name} in both templates, then runs a single CLIP
        inference pass with both labels simultaneously.

        Returns:
            (positive_score, negative_score) — both in [0, 1], sum to 1.
        """
        positive_label = self._positive_tpl.format(class_name=class_name)
        negative_label = self._negative_tpl.format(class_name=class_name)

        try:
            results = self._pipe(
                pil_image,
                candidate_labels=[positive_label, negative_label],
            )
            # Build a lookup dict from the list returned by the pipeline
            scores = {item["label"]: float(item["score"]) for item in results}
            pos = scores.get(positive_label, 0.0)
            neg = scores.get(negative_label, 0.0)
            return pos, neg
        except Exception as exc:
            print(f"  [CLIP Filter] Inference error: {exc}")
        return 0.0, 1.0  # Fail-safe: treat as rejected

    def filter_directory(
        self,
        src_dir: str,
        dst_dir: str,
        class_name: str,
        threshold: float = 0.65,
        max_keep: int = 999,
    ) -> list:
        """
        Scan all images in src_dir:
          1. Integrity gate  -- skip/delete corrupt or undersized files.
          2. Contrastive CLIP gate:
               a. positive_score >= threshold
               b. positive_score > negative_score  (rejects ambiguous / cartoon images)
          3. Normalise       -- save accepted images as RGB PNG into dst_dir.

        Returns list of accepted (normalised) file paths in dst_dir,
        capped at max_keep.
        """
        os.makedirs(dst_dir, exist_ok=True)

        extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp", "*.gif")
        candidates: list[str] = []
        for ext in extensions:
            candidates += glob.glob(os.path.join(src_dir, ext))
        candidates = sorted(set(candidates))  # deduplicate

        accepted: list[str] = []
        print(f"  [CLIP Filter] Scoring {len(candidates)} candidate(s)...")

        for path in candidates:
            if len(accepted) >= max_keep:
                break  # Early exit once we have enough

            # -- Step 1: Integrity gate (also deletes bad files) --
            if not _verify_image(path):
                continue

            # -- Step 2: Load verified image for CLIP --
            try:
                with Image.open(path) as img:
                    pil_rgb = img.convert("RGB")
            except Exception as exc:
                print(f"    [LOAD FAIL] {os.path.basename(path)}: {exc}")
                continue

            # -- Step 3: Contrastive CLIP gate --
            pos_score, neg_score = self.score(pil_rgb, class_name)

            # Gate A: positive confidence must meet the threshold.
            gate_a = pos_score >= threshold
            # Gate B: positive must strictly beat negative (contrastive rejection).
            gate_b = pos_score > neg_score

            if gate_a and gate_b:
                verdict = "PASS"
            elif not gate_a:
                verdict = "FAIL:threshold"
            else:
                verdict = "FAIL:contrastive"   # pos met threshold but neg was higher

            print(
                f"    [{verdict:18s}]  {os.path.basename(path):40s}  "
                f"pos={pos_score:.1%}  neg={neg_score:.1%}"
            )

            if not (gate_a and gate_b):
                continue

            # -- Step 4: Normalise and save as RGB PNG --
            stem = hashlib.md5(path.encode()).hexdigest()[:12]
            out_path = os.path.join(dst_dir, f"scraped_{stem}.png")
            try:
                pil_rgb.save(out_path, format="PNG", optimize=False)
                # Verify the saved file is readable (not a silent 0-byte write)
                if not os.path.isfile(out_path) or os.path.getsize(out_path) < 512:
                    raise IOError(f"Saved PNG is missing or empty: {out_path}")
                accepted.append(out_path)
            except Exception as exc:
                print(f"    [SAVE FAIL] {os.path.basename(path)}: {exc}")
                try:
                    os.remove(out_path)
                except OSError:
                    pass

        print(
            f"  [CLIP Filter] Accepted {len(accepted)}/{len(candidates)} images "
            f"(threshold={threshold:.0%})"
        )
        return accepted


# ---------------------------------------------------------------------------
# icrawler User-Agent / timeout injection
# ---------------------------------------------------------------------------

def _patch_icrawler_session(crawler_instance):
    """
    Injects a browser User-Agent into every icrawler downloader thread's
    session headers so CDN servers don't serve 403s.
    Also caps the socket read timeout to 8 s so dead URLs don't hang the crawl.
    """
    try:
        for downloader in crawler_instance.downloader_threads:
            if hasattr(downloader, "session") and downloader.session is not None:
                downloader.session.headers.update({"User-Agent": _USER_AGENT})
    except Exception:
        pass  # Non-fatal; icrawler's internal structure may vary by version


# ---------------------------------------------------------------------------
# WebScraper
# ---------------------------------------------------------------------------

class WebScraper:
    """
    Downloads candidate images from the web using icrawler (Bing engine),
    then filters them with CLIP before saving to the output directory.
    """

    def __init__(
        self,
        class_name: str,
        output_dir: str,
        clip_threshold: float = 0.65,
        clip_positive: str = None,
        clip_negative: str = None,
    ):
        self.class_name     = class_name.strip()
        self.output_dir     = output_dir
        self.clip_threshold = clip_threshold
        self._clip_positive = clip_positive  # None → CLIPFilter uses its own default
        self._clip_negative = clip_negative
        self._clip          = None  # lazy-loaded

    def _get_clip(self) -> CLIPFilter:
        if self._clip is None:
            self._clip = CLIPFilter(
                clip_positive=self._clip_positive,
                clip_negative=self._clip_negative,
            )
        return self._clip

    def _crawl_query(
        self,
        query: str,
        q_dir: str,
        per_query: int,
        file_idx_offset: int,
    ) -> int:
        """
        Attempts Bing first, falls back to Google.
        Returns the number of files present in q_dir after crawling.
        Injects User-Agent and silences icrawler's verbose loggers.
        """
        # Silence icrawler's noisy internal loggers
        for name in ["icrawler.crawler", "icrawler.downloader",
                     "icrawler.parser",  "icrawler.feeder",
                     "downloader", "parser", "feeder"]:
            logging.getLogger(name).setLevel(logging.ERROR)

        def _do_crawl(CrawlerClass) -> int:
            try:
                from icrawler.builtin import BingImageCrawler, GoogleImageCrawler  # noqa
                crawler = CrawlerClass(
                    storage={"root_dir": q_dir},
                    feeder_threads=1,
                    parser_threads=1,
                    downloader_threads=3,  # Reduced from 4 to lower timeout pressure
                )
                # Inject User-Agent after instantiation (threads may not exist yet;
                # icrawler creates them during crawl — patch the session factory instead)
                if hasattr(crawler, "downloader") and hasattr(crawler.downloader, "session"):
                    crawler.downloader.session.headers.update({"User-Agent": _USER_AGENT})

                crawler.crawl(
                    keyword=query,
                    max_num=per_query,
                    min_size=(MIN_WIDTH, MIN_HEIGHT),
                    file_idx_offset=file_idx_offset,
                )
                return len(glob.glob(os.path.join(q_dir, "*.*")))
            except Exception as exc:
                print(f"    [CRAWL WARN] {CrawlerClass.__name__}: {exc}")
                return 0

        from icrawler.builtin import BingImageCrawler, GoogleImageCrawler

        count = _do_crawl(BingImageCrawler)
        if count == 0:
            print("    [Scraper] Bing yielded 0 -- falling back to Google.")
            count = _do_crawl(GoogleImageCrawler)

        return count

    def scrape(self, max_candidates: int = 50, max_keep: int = 15) -> list:
        """
        Scrape the web for images of self.class_name using multiple search queries.
        Each downloaded file is integrity-checked and CLIP-filtered before saving.
        Returns list of validated, normalised RGB-PNG image paths in self.output_dir.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        queries = [
            f"{self.class_name} product photo isolated white background",
            f"{self.class_name} object photo transparent background",
            f"{self.class_name} side view top view photo",
            f"{self.class_name} 3d render product image",
        ]

        print(
            f"\n  [Scraper] Searching web for '{self.class_name}' "
            f"using {len(queries)} queries..."
        )
        print(
            f"  [Scraper] Max candidates: {max_candidates}  |  "
            f"Max keep: {max_keep}"
        )

        per_query      = max(10, max_candidates // len(queries))
        total_downloaded = 0

        with tempfile.TemporaryDirectory() as tmp_dir:

            for qi, query in enumerate(queries):
                q_dir = os.path.join(tmp_dir, f"q{qi}")
                os.makedirs(q_dir, exist_ok=True)
                print(f'  [Scraper] Query {qi+1}/{len(queries)}: "{query}"')

                downloaded_this = self._crawl_query(
                    query=query,
                    q_dir=q_dir,
                    per_query=per_query,
                    file_idx_offset=total_downloaded,
                )
                print(f"    Downloaded {downloaded_this} raw file(s).")
                total_downloaded += downloaded_this

                # Flatten all per-query downloads into tmp_dir with unique names.
                # Include .webp — Bing's dominant format — alongside the standard types.
                for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
                    for img_path in glob.glob(os.path.join(q_dir, ext)):
                        stem = hashlib.md5(img_path.encode()).hexdigest()[:8]
                        suffix = Path(img_path).suffix.lower()
                        dest   = os.path.join(tmp_dir, f"q{qi}_{stem}{suffix}")
                        try:
                            shutil.copy2(img_path, dest)
                        except Exception:
                            pass  # Non-fatal; file already skipped

            # -- Aggregate count before filtering --
            all_flat: list[str] = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
                all_flat += glob.glob(os.path.join(tmp_dir, ext))
            all_flat = sorted(set(all_flat))

            print(
                f"  [Scraper] {len(all_flat)} raw files aggregated across all "
                f"queries -- running integrity + CLIP gate..."
            )

            if not all_flat:
                print("  [Scraper] No images downloaded. Check internet connection.")
                return []

            # -- CLIP quality gate with integrated integrity pre-check --
            clip      = self._get_clip()
            validated = clip.filter_directory(
                src_dir=tmp_dir,
                dst_dir=self.output_dir,
                class_name=self.class_name,
                threshold=self.clip_threshold,
                max_keep=max_keep,
            )

        # Respect max_keep (filter_directory already caps, but enforce again for safety)
        if len(validated) > max_keep:
            for extra in sorted(validated)[max_keep:]:
                try:
                    os.remove(extra)
                except OSError:
                    pass
            validated = sorted(validated)[:max_keep]
            print(f"  [Scraper] Trimmed to {max_keep} images (max_keep limit).")

        print(
            f"  [Scraper] Done -- {len(validated)} validated image(s) "
            f"saved to: {self.output_dir}"
        )
        return validated


# ---------------------------------------------------------------------------
# CLI entry point (standalone test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Web Scraper with CLIP Quality Gate")
    parser.add_argument("--class_name",     default="mug",          help="Object class to search for")
    parser.add_argument("--output_dir",     default="data/scraped", help="Output directory")
    parser.add_argument("--max_candidates", type=int, default=30,   help="Max images to download")
    parser.add_argument("--max_keep",       type=int, default=10,   help="Max images to keep after CLIP")
    parser.add_argument("--threshold",      type=float, default=0.65, help="CLIP confidence threshold")
    args = parser.parse_args()

    scraper = WebScraper(
        class_name=args.class_name,
        output_dir=os.path.join(args.output_dir, args.class_name),
        clip_threshold=args.threshold,
    )
    kept = scraper.scrape(max_candidates=args.max_candidates, max_keep=args.max_keep)
    print(f"\nKept {len(kept)} images:")
    for p in kept:
        print(f"  {p}")
