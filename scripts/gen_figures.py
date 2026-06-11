"""
Generate publication-quality figures for the crack-detection-pipeline README.

Produces:
  figures/crack_pipeline_stages.png  - 5-panel per-image pipeline walkthrough
  figures/crack_severity_grid.png    - 2x3 grid showing hairline / moderate / mixed cases
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from skimage.filters import frangi
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.segmentation import segment_cracks
from src.localization import localize_cracks
from src.pipeline import run_image

DARK_BG = "#0d1117"
PANEL_BG = "#161b22"
TEXT_COLOR = "#e6edf3"
ACCENT = "#58a6ff"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": PANEL_BG,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "font.family": "monospace",
})


def _frangi_heatmap(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    vessel = frangi(
        enhanced.astype(np.float64) / 255.0,
        sigmas=(1, 2, 3),
        beta=0.5,
        gamma=15,
        black_ridges=True,
    )
    return enhanced, vessel


def _skeleton_width_rgb(mask, shape):
    """Return an RGB array with skeleton pixels coloured by EDT-derived width."""
    edt = distance_transform_edt(mask)
    skel = skeletonize(mask)
    coords = np.argwhere(skel)
    img = np.zeros((*shape, 3), dtype=np.float32)
    if len(coords) == 0:
        return img
    widths = 2.0 * edt[coords[:, 0], coords[:, 1]]
    w_max = widths.max() if widths.max() > 0 else 1.0
    cmap = plt.get_cmap("plasma")
    for (r, c), w in zip(coords, widths):
        color = cmap(w / w_max)[:3]
        rr = max(0, r - 1); re = min(shape[0], r + 2)
        cc = max(0, c - 1); ce = min(shape[1], c + 2)
        img[rr:re, cc:ce] = color
    return img


def make_stages_figure(img_path: Path, out_path: Path):
    bgr = cv2.imread(str(img_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    enhanced_gray, vessel = _frangi_heatmap(bgr)
    mask = segment_cracks(bgr)
    instances = localize_cracks(mask)
    skel_rgb = _skeleton_width_rgb(mask, bgr.shape[:2])

    fig = plt.figure(figsize=(20, 5), facecolor=DARK_BG)
    gs = gridspec.GridSpec(1, 5, figure=fig, wspace=0.04)

    panels = [
        (rgb,                                "1. Input",         None,      None),
        (enhanced_gray,                      "2. CLAHE contrast","gray",    None),
        (vessel,                             "3. Frangi ridges", "magma",   None),
        (mask.astype(np.uint8) * 255,        "4. Binary mask",   "gray",    None),
        (skel_rgb,                           "5. Width skeleton","",        None),
    ]

    axes = []
    for i, (img, title, cmap, _) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        axes.append(ax)
        kw = {}
        if cmap:
            kw["cmap"] = cmap
        ax.imshow(img, **kw, aspect="auto")
        ax.set_title(title, fontsize=10, color=ACCENT, pad=6, fontweight="bold")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    # Colorbar for Frangi panel
    sm = ScalarMappable(cmap="magma", norm=Normalize(vmin=0, vmax=vessel.max()))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[2], fraction=0.046, pad=0.02)
    cbar.ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    cbar.set_label("vesselness", color=TEXT_COLOR, fontsize=8)

    # Colorbar for skeleton panel
    sm2 = ScalarMappable(cmap="plasma", norm=Normalize(vmin=0, vmax=1))
    sm2.set_array([])
    cbar2 = fig.colorbar(sm2, ax=axes[4], fraction=0.046, pad=0.02)
    cbar2.ax.tick_params(colors=TEXT_COLOR, labelsize=7)
    cbar2.set_label("width (norm.)", color=TEXT_COLOR, fontsize=8)

    n_inst = len(instances)
    hairline = sum(1 for i in instances if i.severity == "hairline")
    moderate = sum(1 for i in instances if i.severity == "moderate")
    severe   = sum(1 for i in instances if i.severity == "severe")
    coverage = mask.sum() / mask.size * 100

    fig.suptitle(
        f"CrackForest · {img_path.name}  |  "
        f"instances: {n_inst}  ·  hairline: {hairline}  moderate: {moderate}  severe: {severe}  "
        f"·  coverage: {coverage:.1f}%",
        fontsize=9, color="#8b949e", y=0.01,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved {out_path}  ({out_path.stat().st_size // 1024} KB)")


def make_severity_grid(image_dir: Path, out_path: Path):
    """2x3 grid: row 1 = lower-coverage images, row 2 = higher-coverage images."""
    all_imgs = sorted(image_dir.glob("*.jpg"))[:60]

    # Score each image quickly
    scored = []
    for p in all_imgs:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        result = run_image(bgr)
        scored.append((result["stats"]["crack_pixel_fraction"], result["stats"]["num_instances"], p, bgr, result))

    scored.sort(key=lambda x: x[0])

    # Pick 3 low-coverage + 3 high-coverage
    low  = scored[:3]
    high = scored[-3:]
    picks = low + high

    fig = plt.figure(figsize=(18, 8), facecolor=DARK_BG)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.12, wspace=0.04)

    labels = ["low coverage", "low coverage", "low coverage",
              "high coverage", "high coverage", "high coverage"]

    for idx, (cov, n_inst, p, bgr, result) in enumerate(picks):
        row, col = divmod(idx, 3)
        ax = fig.add_subplot(gs[row, col])

        overlay = result["overlay"]
        ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), aspect="auto")

        severity_str = (
            f"H:{result['stats']['num_hairline']}  "
            f"M:{result['stats']['num_moderate']}  "
            f"S:{result['stats']['num_severe']}"
        )
        ax.set_title(
            f"{p.name}  ·  cov {cov*100:.1f}%  ·  {severity_str}",
            fontsize=8.5, color=ACCENT, pad=5,
        )
        ax.axis("off")

        ax.text(
            0.02, 0.97, labels[idx],
            transform=ax.transAxes, fontsize=8, color="#8b949e",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc=DARK_BG, alpha=0.7, ec="none"),
        )

    fig.suptitle(
        "Severity range across CrackForest sample  ·  "
        "green = hairline  |  yellow = moderate  |  red = severe  "
        "(skeleton colored by estimated width)",
        fontsize=10, color=TEXT_COLOR, y=1.01,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=100, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved {out_path}  ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    data_dir = Path("data/crackforest/image")

    print("Generating pipeline stages figure (023.jpg - crack-dense image)...")
    make_stages_figure(data_dir / "023.jpg", Path("figures/crack_pipeline_stages.png"))

    print("Generating severity grid...")
    make_severity_grid(data_dir, Path("figures/crack_severity_grid.png"))

    print("Done.")
