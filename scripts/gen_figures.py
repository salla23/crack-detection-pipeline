"""
Generate publication-quality figures for the crack-detection-pipeline README.

Produces
--------
  figures/crack_pipeline_stages.png  - 5-panel per-image pipeline walkthrough:
                                        Input → CLAHE → DoG → Mask → Skeleton
  figures/crack_route_plan.png       - Chinese-Postman traversal drawn over
                                        the crack skeleton network
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.defect_detection.crack import CrackPipeline
from src.defect_detection.crack.routing import build_skeleton_graph, plan_route

DARK_BG   = "#0d1117"
PANEL_BG  = "#161b22"
TEXT_COL  = "#e6edf3"
ACCENT    = "#58a6ff"

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    PANEL_BG,
    "text.color":        TEXT_COL,
    "axes.labelcolor":   TEXT_COL,
    "xtick.color":       TEXT_COL,
    "ytick.color":       TEXT_COL,
    "font.family":       "monospace",
})


def _skeleton_width_rgb(mask: np.ndarray) -> np.ndarray:
    """RGB image: skeleton pixels coloured by EDT-estimated width (plasma)."""
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize
    edt   = distance_transform_edt(mask)
    skel  = skeletonize(mask)
    coords = np.argwhere(skel)
    img   = np.zeros((*mask.shape, 3), dtype=np.float32)
    if len(coords) == 0:
        return img
    widths = 2.0 * edt[coords[:, 0], coords[:, 1]]
    w_max  = widths.max() if widths.max() > 0 else 1.0
    cmap   = plt.get_cmap("plasma")
    for (r, c), w in zip(coords, widths):
        color = cmap(w / w_max)[:3]
        rr, re = max(0, r - 1), min(mask.shape[0], r + 2)
        cc, ce = max(0, c - 1), min(mask.shape[1], c + 2)
        img[rr:re, cc:ce] = color
    return img


def make_stages_figure(img_path: Path, out_path: Path) -> None:
    """5-panel: Input → CLAHE → DoG → Binary mask → Width skeleton."""
    bgr  = cv2.imread(str(img_path))
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    pipe = CrackPipeline()
    clahe_img, dog = pipe.preprocess(gray)
    mask           = pipe.mask(dog)
    instances      = pipe.instances(mask)
    skel_rgb       = _skeleton_width_rgb(mask)

    fig = plt.figure(figsize=(20, 5), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(1, 5, figure=fig, wspace=0.04)

    panels = [
        (rgb,                          "1. Input",          None,     None),
        (clahe_img,                    "2. CLAHE",          "gray",   None),
        (dog,                          "3. DoG response",   "magma",  (0, dog.max())),
        (mask.astype(np.uint8) * 255,  "4. Binary mask",    "gray",   None),
        (skel_rgb,                     "5. Width skeleton", None,     (0, 1)),
    ]

    axes = []
    for i, (img, title, cmap, clim) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        axes.append(ax)
        kw = {}
        if cmap:
            kw["cmap"] = cmap
        if clim:
            kw["vmin"], kw["vmax"] = clim
        ax.imshow(img, **kw, aspect="auto")
        ax.set_title(title, fontsize=10, color=ACCENT, pad=6, fontweight="bold")
        ax.axis("off")
        for sp in ax.spines.values():
            sp.set_edgecolor("#30363d")

    # Colorbar for DoG panel
    sm = ScalarMappable(cmap="magma", norm=Normalize(vmin=0, vmax=dog.max()))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[2], fraction=0.046, pad=0.02)
    cb.ax.tick_params(colors=TEXT_COL, labelsize=7)
    cb.set_label("DoG response", color=TEXT_COL, fontsize=8)

    # Colorbar for skeleton panel
    sm2 = ScalarMappable(cmap="plasma", norm=Normalize(vmin=0, vmax=1))
    sm2.set_array([])
    cb2 = fig.colorbar(sm2, ax=axes[4], fraction=0.046, pad=0.02)
    cb2.ax.tick_params(colors=TEXT_COL, labelsize=7)
    cb2.set_label("width (norm.)", color=TEXT_COL, fontsize=8)

    n     = len(instances)
    hair  = sum(1 for i in instances if i.severity == "hairline")
    mod   = sum(1 for i in instances if i.severity == "moderate")
    sev   = sum(1 for i in instances if i.severity == "severe")
    cov   = mask.sum() / mask.size * 100

    fig.suptitle(
        f"CrackForest · {img_path.name}  |  "
        f"instances: {n}  ·  hairline: {hair}  moderate: {mod}  severe: {sev}  "
        f"·  coverage: {cov:.1f}%",
        fontsize=9, color="#8b949e", y=0.01,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    kb = out_path.stat().st_size // 1024
    print(f"Saved {out_path}  ({kb} KB)")


def make_route_figure(img_path: Path, out_path: Path) -> None:
    """
    Draw the Chinese-Postman route over the crack skeleton network.

    Waypoints are coloured by traversal order (cool→warm = start→end),
    making it easy to see the Eulerian circuit structure.
    """
    bgr  = cv2.imread(str(img_path))
    rgb  = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    pipe = CrackPipeline()
    stages    = pipe.preprocess(gray)
    mask      = pipe.mask(stages[-1])
    instances = pipe.instances(mask)

    if not instances:
        print(f"  No instances detected in {img_path.name}; skipping route figure.")
        return

    route = pipe.route(instances)
    waypoints = route.waypoints

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)

    # Left panel: crack mask + skeleton overlay
    ax_left = axes[0]
    ax_left.set_facecolor(PANEL_BG)
    ax_left.imshow(rgb, aspect="auto")
    mask_rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    mask_rgba[mask, 0] = 0.2
    mask_rgba[mask, 2] = 0.9
    mask_rgba[mask, 3] = 0.4
    ax_left.imshow(mask_rgba, aspect="auto")
    ax_left.set_title("Crack mask", color=ACCENT, fontsize=11)
    ax_left.axis("off")

    # Right panel: Chinese-Postman route coloured by traversal order
    ax_right = axes[1]
    ax_right.set_facecolor(PANEL_BG)
    ax_right.imshow(rgb, aspect="auto", alpha=0.35)

    if len(waypoints) >= 2:
        pts     = np.array(waypoints, dtype=np.float32)
        n_pts   = len(pts)
        cmap    = plt.get_cmap("plasma")

        # Draw segments coloured by position in the route
        step = max(1, n_pts // 2000)   # thin step for very long routes
        for k in range(0, n_pts - step, step):
            frac = k / float(n_pts)
            color = cmap(frac)
            r0, c0 = pts[k]
            r1, c1 = pts[min(k + step, n_pts - 1)]
            ax_right.plot([c0, c1], [r0, r1], "-", color=color, lw=0.8, alpha=0.85)

        # Mark start (green circle) and end (red X)
        ax_right.plot(pts[0, 1], pts[0, 0], "o", color="#00ff88",
                      ms=8, zorder=10, label="start")
        ax_right.plot(pts[-1, 1], pts[-1, 0], "x", color="#ff4444",
                      ms=8, mew=2, zorder=10, label="end")
        ax_right.legend(loc="upper right", fontsize=8,
                        facecolor=PANEL_BG, labelcolor=TEXT_COL)

        # Colorbar
        sm = ScalarMappable(cmap="plasma", norm=Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax_right, fraction=0.03, pad=0.02)
        cb.ax.tick_params(colors=TEXT_COL, labelsize=7)
        cb.set_label("traversal order (0=start, 1=end)", color=TEXT_COL, fontsize=8)

    euler_str = "Eulerian circuit" if route.covers_all_segments else "DFS traversal"
    ax_right.set_title(
        f"Chinese-Postman route  ·  {euler_str}\n"
        f"waypoints: {len(waypoints):,}  ·  distance: {route.total_distance_px:,.0f} px",
        color=ACCENT, fontsize=10,
    )
    ax_right.axis("off")

    fig.suptitle(
        f"CrackForest · {img_path.name}  |  "
        f"instances: {len(instances)}  ·  skeleton px: {sum(i.skeleton_length_px for i in instances):.0f}",
        fontsize=9, color="#8b949e", y=0.01,
    )

    plt.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=110, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    kb = out_path.stat().st_size // 1024
    print(f"Saved {out_path}  ({kb} KB)")


def _pick_route_image(image_dir: Path, n_candidates: int = 40) -> Path:
    """
    Pick the best image for the route figure: moderately crack-dense so the
    skeleton fits within MAX_NODES_EULERIZE and the route is visually clear.
    """
    pipe = CrackPipeline()
    candidates = sorted(image_dir.glob("*.jpg"))[:n_candidates]
    scored = []
    for p in candidates:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        stages  = pipe.preprocess(gray)
        mask    = pipe.mask(stages[-1])
        insts   = pipe.instances(mask)
        total_sk = sum(i.skeleton_length_px for i in insts)
        scored.append((total_sk, p))

    scored.sort(key=lambda x: x[0])
    # pick a moderately dense image (3/4 of the way up the ranked list)
    idx = max(0, int(len(scored) * 0.75) - 1)
    chosen = scored[idx][1]
    print(f"  Route figure image: {chosen.name}  "
          f"(skeleton px: {scored[idx][0]:.0f})")
    return chosen


if __name__ == "__main__":
    data_dir = Path("data/crackforest/image")
    if not data_dir.exists():
        sys.exit("Run `python scripts/download_data.py` first.")

    print("Generating pipeline stages figure ...")
    # Use image 023 (crack-dense reference) for stages
    stage_img = data_dir / "023.jpg"
    if not stage_img.exists():
        stage_img = sorted(data_dir.glob("*.jpg"))[0]
    make_stages_figure(stage_img, Path("figures/crack_pipeline_stages.png"))

    print("Picking route figure image ...")
    route_img = _pick_route_image(data_dir, n_candidates=40)
    make_route_figure(route_img, Path("figures/crack_route_plan.png"))

    print("Done.")
