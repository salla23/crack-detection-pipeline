#!/usr/bin/env python3
"""
Run the crack-detection pipeline over a folder of images.

Usage
-----
    # Run on up to 20 CrackForest images and save a result figure:
    python scripts/run_pipeline.py --data data/crackforest --max-images 20 --save-figure

    # Run on a single image:
    python scripts/run_pipeline.py --image path/to/image.jpg --save-figure
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline import run_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(data_dir: Path, max_images) -> list:
    imgs = sorted(
        p for p in data_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS and "GT" not in p.parts
    )
    if max_images is not None:
        imgs = imgs[:max_images]
    return imgs


def save_result_figure(image_bgr, result, output_path: Path) -> None:
    """Save a 3-panel figure: input | mask | skeleton overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("#111111")

    panel_titles = ["Input image", "Detection mask", "Skeleton / width overlay"]
    panels = [
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
        (result["mask"].astype(np.uint8) * 255),
        cv2.cvtColor(result["overlay"], cv2.COLOR_BGR2RGB),
    ]
    cmaps = [None, "gray", None]

    for ax, title, panel, cmap in zip(axes, panel_titles, panels, cmaps):
        ax.imshow(panel, cmap=cmap)
        ax.set_title(title, color="white", fontsize=11)
        ax.axis("off")

    stats = result["stats"]
    runtime = result["runtime_ms"]
    subtitle = (
        f"Instances: {stats['num_instances']}  |  "
        f"Hairline: {stats['num_hairline']}  Moderate: {stats['num_moderate']}  Severe: {stats['num_severe']}  |  "
        f"Crack coverage: {stats['crack_pixel_fraction']*100:.2f}%  |  "
        f"Runtime: {runtime:.1f} ms"
    )
    fig.suptitle(subtitle, color="#aaaaaa", fontsize=9, y=0.02)

    plt.tight_layout(pad=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=90, bbox_inches="tight", facecolor="#111111")
    plt.close()
    print(f"Figure saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run crack detection pipeline.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", help="Directory containing crack images.")
    group.add_argument("--image", help="Single image path.")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--save-figure", action="store_true",
        help="Save a 3-panel result figure to figures/crack_pipeline_result.png",
    )
    parser.add_argument("--figure-path", default="figures/crack_pipeline_result.png")
    args = parser.parse_args()

    if args.image:
        images = [Path(args.image)]
    else:
        data_dir = Path(args.data)
        # Automatically try data/<name>/image subdir if no jpg at root
        image_subdir = data_dir / "image"
        if image_subdir.exists() and not any(data_dir.glob("*.jpg")):
            data_dir = image_subdir
        if not data_dir.exists():
            print(f"ERROR: data directory not found: {data_dir}")
            print("Run `python scripts/download_data.py` first.")
            sys.exit(1)
        images = collect_images(data_dir, args.max_images)
        if not images:
            print(f"No images found in {data_dir}. Run download_data.py first.")
            sys.exit(1)

    print(f"Processing {len(images)} image(s)…\n")

    runtimes = []
    all_stats = []
    best_result = None
    best_image = None
    best_score = -1.0

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"  [SKIP] Cannot read {img_path}")
            continue

        result = run_image(bgr)
        runtimes.append(result["runtime_ms"])
        all_stats.append(result["stats"])

        score = result["stats"]["crack_pixel_fraction"] * result["stats"]["num_instances"]
        if score > best_score:
            best_score = score
            best_result = result
            best_image = bgr

        print(
            f"  {img_path.name:<40s}  "
            f"instances={result['stats']['num_instances']:3d}  "
            f"coverage={result['stats']['crack_pixel_fraction']*100:5.2f}%  "
            f"rt={result['runtime_ms']:6.1f}ms"
        )

    if not runtimes:
        print("No images processed.")
        sys.exit(1)

    print("\n=== Aggregate stats ===")
    print(f"  Images processed : {len(runtimes)}")
    print(f"  Mean runtime     : {np.mean(runtimes):.1f} ms/image")
    print(f"  Median runtime   : {np.median(runtimes):.1f} ms/image")
    print(f"  Min / Max runtime: {np.min(runtimes):.1f} / {np.max(runtimes):.1f} ms")
    print(f"  Mean instances   : {np.mean([s['num_instances'] for s in all_stats]):.1f}")
    print(f"  Mean crack cover : {np.mean([s['crack_pixel_fraction'] for s in all_stats])*100:.2f}%")
    print(f"  Hardware note    : CPU-only, Windows 10, measured wall-clock time")

    if args.save_figure and best_result is not None:
        save_result_figure(best_image, best_result, Path(args.figure_path))


if __name__ == "__main__":
    main()
