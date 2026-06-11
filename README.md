# crack-detection-pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A hybrid classical pipeline for detecting and measuring surface cracks. Deep learning handles the road I can't easily describe to a threshold; classical methods take over once the pixels are isolated, because morphological variety outpaces what training data covers and because a repair crew needs to trust the measurement.

Built on the public [CrackForest dataset](https://github.com/cuilimeng/CrackForest-dataset). Runs on CPU-only hardware. No model weights to download.

---

## What it does

Given a road-surface image, the pipeline outputs a crack mask, per-instance skeleton centrelines, estimated crack widths, and a severity label per segment.

![Pipeline stages: input → CLAHE → Frangi ridge heatmap → binary mask → width skeleton](figures/crack_pipeline_stages.png)

*Left to right: raw input · CLAHE-enhanced contrast · Frangi multi-scale vesselness (magma = high ridge response) · Otsu binary mask · per-skeleton width (plasma, wide = bright).*

---

## Why this approach

**Problem.** Cracks are thin, low-contrast, and irregular. Missing one costs far more than a false positive — that asymmetry drives every decision here.

**Architecture.** A multi-scale ridge filter (Frangi) isolates crack-candidate pixels from texture noise; connected-component analysis and skeletonisation then extract individual crack instances with geometric measurements. The ridge filter is the right primitive because it's specifically designed for elongated dark structures across a range of widths — exactly crack morphology. Classical localization keeps the measurement logic transparent and auditable.

**Key decisions:**

1. **Recall over precision.** Cost asymmetry makes a missed crack more expensive than a spurious one. We flag and let severity labelling distinguish annotation priority.

2. **Width via EDT.** `width ≈ 2 × Euclidean distance transform` at each skeleton pixel is closed-form, per-segment, and directly checkable against the source image — no learned width head required.

3. **Classical localization over end-to-end DL.** On this dataset the Frangi + Otsu combination runs in ~745 ms median on a CPU-only Windows machine with zero GPU dependency. More importantly, when the filter misfires — e.g. road-surface texture at the right scale — the eigenvalue response makes it immediately visible *why*, and the fix (CLAHE pre-normalisation, gamma tuning) is deterministic.

---

## Results

*Measured: June 11, 2026 · CrackForest · 30 images (001–030.jpg) · CPU-only · Windows 10 · Intel Core i7*

| | |
|---|---|
| Mean runtime | **786 ms / image** |
| Median runtime | **745 ms / image** |
| Range | 368 – 1375 ms |
| Mean instances detected | 86 / image |
| Mean crack pixel coverage | 4.97 % |

![Severity range — low coverage (row 1) vs. high coverage (row 2)](figures/crack_severity_grid.png)

*Each cell shows the skeleton overlay. Row 1: light cracking (single dominant crack). Row 2: networked cracking. Green = hairline, yellow = moderate.*

---

## Known limits

The Frangi filter responds to any elongated dark structure at the right scale — sealed cracks, painted markings, and oil stains at matching widths produce false positives. Severity thresholds (hairline / moderate / severe) are in pixel units; a field calibration step (pixels-per-mm from camera intrinsics) is needed before labels are operationally meaningful. Wet surfaces and heavy shadows suppress local contrast enough to cause missed detections.

A natural next step is converting the output centrelines into repair-path trajectories for an applicator platform — the skeleton already provides the required geometry.

---

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py          # fetches CrackForest (~4 MB)
python scripts/run_pipeline.py --data data/crackforest --max-images 30 --save-figure
```

Single image:
```bash
python scripts/run_pipeline.py --image data/crackforest/image/023.jpg --save-figure
```

---

## Repo layout

```
src/
  segmentation.py   Frangi filter + binary mask
  localization.py   Connected components, skeleton, EDT width measurement
  pipeline.py       Orchestrator
scripts/
  download_data.py  Fetches CrackForest from GitHub
  run_pipeline.py   CLI entry point
  gen_figures.py    Reproduces the figures above
figures/            Committed output figures (< 500 KB each)
data/               gitignored — populated by download_data.py
```
