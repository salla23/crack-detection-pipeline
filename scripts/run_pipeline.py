#!/usr/bin/env python3
"""
Run the CLAHE→DoG→Otsu→8CC→Chinese-Postman crack-detection pipeline over
a folder of CrackForest images and print aggregate statistics.

Usage
-----
    # Run on all CrackForest images and save a 3-panel result figure:
    python scripts/run_pipeline.py --data data/crackforest --save-figure

    # Single image:
    python scripts/run_pipeline.py --image path/to/image.jpg --save-figure
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.defect_detection.crack import CrackPipeline

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DARK_BG   = "#0d1117"
PANEL_BG  = "#161b22"
TEXT_COL  = "#e6edf3"
ACCENT    = "#58a6ff"


def collect_images(data_dir: Path, max_images) -> list:
    imgs = sorted(
        p for p in data_dir.rglob("*")
        if p.suffix.lower() in IMAGE_EXTENSIONS
        and "GT" not in p.name
        and "GT" not in p.parts
    )
    if max_images is not None:
        imgs = imgs[:max_images]
    return imgs


def _skeleton_rgb(mask: np.ndarray, instances) -> np.ndarray:
    """Return an RGB overlay with skeletons colored by severity."""
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize
    color_map = {
        "hairline": (0.1, 0.8, 0.2),
        "moderate": (1.0, 0.8, 0.0),
        "severe":   (0.9, 0.1, 0.1),
    }
    img = np.zeros((*mask.shape, 3), dtype=np.float32)
    for inst in instances:
        color = color_map.get(inst.severity, (1.0, 1.0, 1.0))
        for r, c in inst.skeleton_coords:
            img[r, c] = color
    return img


def save_result_figure(
    image_bgr: np.ndarray,
    result: dict,
    output_path: Path,
) -> None:
    """Save a 3-panel figure: input | DoG mask | skeleton overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor(DARK_BG)

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mask_u8 = result["mask"].astype(np.uint8) * 255
    skel_rgb = _skeleton_rgb(result["mask"], result["instances"])

    panels = [
        (rgb,      "Input image",            None,   None),
        (mask_u8,  "DoG mask (Otsu)",        "gray", None),
        (skel_rgb, "Skeleton / severity",    None,   None),
    ]

    for ax, (img, title, cmap, _) in zip(axes, panels):
        ax.set_facecolor(PANEL_BG)
        kw = {"cmap": cmap} if cmap else {}
        ax.imshow(img, **kw)
        ax.set_title(title, color=ACCENT, fontsize=11)
        ax.axis("off")

    rep = result["report"]
    rt  = result.get("runtime_ms", 0.0)
    fig.suptitle(
        f"instances: {rep['num_instances']}  |  "
        f"H:{rep['num_hairline']}  M:{rep['num_moderate']}  S:{rep['num_severe']}  |  "
        f"coverage: {result['crack_pixel_fraction']*100:.2f}%  |  "
        f"skeleton px: {rep['total_skeleton_px']:.0f}  |  "
        f"runtime: {rt:.1f} ms",
        color="#aaaaaa", fontsize=9, y=0.02,
    )
    plt.tight_layout(pad=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=90, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    kb = output_path.stat().st_size // 1024
    print(f"Figure saved: {output_path}  ({kb} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run crack detection pipeline.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--data",  help="Directory containing crack images.")
    group.add_argument("--image", help="Single image path.")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--save-figure", action="store_true",
                        help="Save 3-panel result to figures/crack_pipeline_result.png")
    parser.add_argument("--figure-path", default="figures/crack_pipeline_result.png")
    args = parser.parse_args()

    if args.image:
        images = [Path(args.image)]
    else:
        data_dir = Path(args.data)
        image_subdir = data_dir / "image"
        if image_subdir.exists():
            data_dir = image_subdir
        if not data_dir.exists():
            print(f"ERROR: data directory not found: {data_dir}")
            print("Run `python scripts/download_data.py` first.")
            sys.exit(1)
        images = collect_images(data_dir, args.max_images)
        if not images:
            print(f"No images found in {data_dir}.")
            sys.exit(1)

    print(f"Processing {len(images)} image(s) ...\n")

    pipe = CrackPipeline()
    runtimes   = []
    coverages  = []
    n_insts    = []
    skel_totals = []
    best_result = None
    best_image  = None
    best_score  = -1.0

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"  [SKIP] Cannot read {img_path}")
            continue

        # detect_bgr skips routing for speed; routing runs separately for figures
        result = pipe.detect_bgr(bgr)
        rep    = result["report"]
        cov    = result["crack_pixel_fraction"]

        runtimes.append(result["runtime_ms"])
        coverages.append(cov)
        n_insts.append(rep["num_instances"])
        skel_totals.append(rep["total_skeleton_px"])

        score = cov * rep["num_instances"]
        if score > best_score:
            best_score  = score
            best_result = result
            best_image  = bgr

        print(
            f"  {img_path.name:<12s}  "
            f"instances={rep['num_instances']:3d}  "
            f"coverage={cov*100:5.2f}%  "
            f"skeleton_px={rep['total_skeleton_px']:6.0f}  "
            f"rt={result['runtime_ms']:6.1f}ms"
        )

    if not runtimes:
        print("No images processed.")
        sys.exit(1)

    print("\n=== Aggregate statistics (CrackForest, CLAHE+DoG+CP pipeline) ===")
    print(f"  Images processed      : {len(runtimes)}")
    print(f"  Mean runtime          : {np.mean(runtimes):.1f} ms/image")
    print(f"  Median runtime        : {np.median(runtimes):.1f} ms/image")
    print(f"  Min / Max runtime     : {np.min(runtimes):.1f} / {np.max(runtimes):.1f} ms")
    print(f"  Mean instances/image  : {np.mean(n_insts):.1f}")
    print(f"  Mean crack coverage   : {np.mean(coverages)*100:.2f}%")
    print(f"  Mean skeleton px/img  : {np.mean(skel_totals):.0f}")
    print(f"  Hardware              : CPU-only, wall-clock time")

    if args.save_figure and best_result is not None:
        save_result_figure(best_image, best_result, Path(args.figure_path))


if __name__ == "__main__":
    main()
