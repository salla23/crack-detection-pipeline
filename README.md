# crack-detection-pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A defect-detection super-system for road-surface cracks, built on the public
[CrackForest dataset](https://github.com/cuilimeng/CrackForest-dataset).
Runs CPU-only. No model weights.

---

## Method

**Preprocessing:** CLAHE (local contrast normalisation) → Difference-of-Gaussians
band-pass filter (highlights crack-width features, suppresses background texture).

**Masking:** Otsu threshold on DoG response → morphological close → small-blob removal.

**Instances:** 8-connected components (diagonal pixels stay in one component, keeping
the routing graph connected) → skeletonize → width = 2 × EDT at skeleton pixels →
severity label (hairline / moderate / severe).

**Routing (Chinese Postman):** Routing solves the Chinese Postman Problem on an 8-connected
 skeleton graph. Skeleton pixels form an undirected weighted graph (cardinal edges weight 1,
 diagonal edges √2), which is eulerized by minimum-weight matching of odd-degree vertices
 before extracting an Eulerian circuit with Hierholzer's algorithm. This guarantees every
 crack segment is traversed at least once. For very large skeletons exceeding the eulerization
 budget, the pipeline falls back to a depth-first preorder traversal, and the output explicitly
 records which routing mode produced the path.

---

## Results — measured this session on CrackForest (155 images)

| | |
|---|---|
| Images processed | **155** |
| Mean runtime (detect only) | **851.5 ms / image** |
| Median runtime | **830.4 ms / image** |
| Min / Max runtime | **439.9 / 1911.9 ms** |
| Mean instances / image | **50.0** |
| Mean crack coverage | **16.21 %** |
| Mean skeleton px / image | **7 925 px** |
| Hardware | CPU-only, Windows 10, wall-clock |

*Runtime covers CLAHE + DoG + Otsu + morphology + 8-CC labeling + skeletonize + EDT.
Routing (Chinese Postman) runs separately for the selected route figure.*

![Pipeline stages: input → CLAHE → DoG → binary mask → width skeleton](figures/crack_pipeline_stages.png)

*Left to right: raw input · CLAHE contrast · DoG response (magma = high) ·
Otsu binary mask · skeleton coloured by EDT-estimated width (plasma, wide = bright).*

![Chinese-Postman route over the crack network](figures/crack_route_plan.png)

*Left: crack mask overlay. Right: Chinese-Postman traversal coloured by order
(plasma: blue = start → yellow = end). Green circle = start, red × = end.*

![3-panel result: input → detection mask → skeleton overlay](figures/crack_pipeline_result.png)

*Representative result. Green = hairline, yellow = moderate, red = severe.*

---

## Architecture

```
src/
  defect_detection/
    base.py               # abstract DefectPipeline; shared DefectInstance, Route
    crack/                # ── IMPLEMENTED ──────────────────────────────────────
      pipeline.py         #   CrackPipeline(DefectPipeline)
      preprocess.py       #   CLAHE → DoG band-pass
      localize.py         #   8-CC → skeletonize → EDT width → severity
      routing.py          #   Chinese Postman over skeleton graph
    sem/                  # ── STUB (WM-811K wafer maps) ─────────────────────
      pipeline.py         #   SemDefectPipeline(DefectPipeline)
    aerial/               # ── STUB (DronePavSeg UAV imagery) ─────────────────
      pipeline.py         #   AerialCrackPipeline(DefectPipeline)
scripts/
  download_data.py        # fetches CrackForest from GitHub (~4 MB)
  run_pipeline.py         # CLI batch runner with aggregate stats
  gen_figures.py          # reproduces crack_pipeline_stages.png + crack_route_plan.png
  compress_figs.py        # keeps all figures < 500 KB
figures/                  # committed output figures (< 500 KB each)
data/                     # gitignored — populated by download_data.py
```

All three subclasses share `DefectInstance`, `Route`, and the `run()` orchestrator
from `DefectPipeline`, so batch runners and reporting layers are polymorphic over
the full family without modification.

### Sibling pipeline design notes

| Subclass | Dataset | Key difference from `CrackPipeline` |
|---|---|---|
| `CrackPipeline` | CrackForest (118 road images) | Full CLAHE→DoG→CP-routing implementation |
| `SemDefectPipeline` | WM-811K wafer maps (38 k dies, 8 failure classes) | AHE + label-map mask; route() is no-op (no spatial repair path) |
| `AerialCrackPipeline` | DronePavSeg / CrackSeg9k (UAV imagery) | Scale-space pyramid for altitude variation; waypoints projected to GPS via GSD |

---

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py              # ~4 MB, CrackForest dataset
python scripts/run_pipeline.py --data data/crackforest --save-figure
python scripts/gen_figures.py                # regenerate stage + route figures
```

Single image:
```bash
python scripts/run_pipeline.py --image data/crackforest/image/023.jpg --save-figure
```

---

## Dataset

CrackForest — 118 labelled road-crack images (plus 37 additional images in this
download), pixel-level annotations, public academic use.
Source: [cuilimeng/CrackForest-dataset](https://github.com/cuilimeng/CrackForest-dataset).
