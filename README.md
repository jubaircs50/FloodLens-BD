# FloodLens-BD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24690530.svg)](https://doi.org/10.5281/zenodo.24690530)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Sentinel-1 SAR flood mapping, spatial-block ablation, and cross-basin domain-shift analysis for the 2024 Bangladesh floods (Feni-Cumilla and Sylhet-Sunamganj).

- **Author:** Md Jubair Alam
- **Interactive Flood Map:** [https://jubaircs50.github.io/FloodLens-BD/](https://jubaircs50.github.io/FloodLens-BD/)
- **Preprint PDF:** [paper/FloodLens_BD_Preprint.pdf](paper/FloodLens_BD_Preprint.pdf)

![Feni-Cumilla 4-panel ablation map](results/figures/floodlens_bd_ablation_map.png)

## Overview

During monsoon floods in Bangladesh, optical satellites are blocked by clouds, so C-band SAR (Sentinel-1) is needed to see surface water. In this project, I stream Sentinel-1 RTC (VV/VH), Copernicus 30m DEM, and ESA WorldCover 10m layers directly from the Microsoft Planetary Computer STAC API (no API key required) and train a compact PyTorch U-Net (`MiniUNet`) under a strict North-train / South-test spatial split.

## Main Results

### 1. Spatial-Block Ablation (Feni-Cumilla, Aug 2024)

Trained on 77 North tiles and tested on 22 non-overlapping South tiles (per-scene Z-score normalization):

| Model | IoU (%) | F1 (%) | Precision (%) | Recall (%) | Urban FPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pure-SAR Baseline (2ch) | 38.80 | 55.91 | 38.94 | 99.10 | 0.00 |
| Bi-Temporal SAR (4ch) | 65.26 | 78.98 | 65.91 | 98.52 | 0.04 |
| Physics-Guided (8ch) | **79.12** | **88.35** | **81.69** | 96.19 | **0.00** |

### 2. Zero-Shot Cross-Basin Test (Feni North -> Sylhet Haor, Jun 2024)

When I ran the Feni-trained models directly on the June 2024 Sylhet-Sunamganj Haor flood without retraining, per-scene Z-score normalization collapsed because widespread Haor flooding shifted the scene mean backscatter. Switching to fixed physical scaling in decibel and relative-elevation units fixed the collapse:

| Test Basin | Model / Scaling | IoU (%) | F1 (%) | Precision (%) | Recall (%) | Urban FPR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Sylhet (Zero-Shot) | Pure-SAR 2ch (Z-Score) | 4.24 | 8.13 | 97.48 | 4.24 | 0.00 |
| Sylhet (Zero-Shot) | Bi-Temp 4ch (Z-Score) | 3.32 | 6.43 | 97.50 | 3.33 | 0.20 |
| Sylhet (Zero-Shot) | Physics 8ch (Z-Score) | 0.06 | 0.13 | 81.82 | 0.06 | 0.10 |
| Sylhet (Zero-Shot) | **Fixed Physical (8ch)** | **80.73** | **89.34** | **80.74** | **99.99** | 3.23 |
| Feni (In-Domain) | Fixed Physical (8ch) | 69.32 | 81.88 | 69.76 | 99.10 | 0.00 |

### 3. Land-Cover & OpenStreetMap Audit (Feni-Cumilla)

- Predicted flooded area: **57.76 km²** (5,775.5 ha), of which **5,701.6 ha (98.7%)** is cropland (ESA WorldCover Class 40) and **0.2 ha** is built-up (Class 50).
- OpenStreetMap Overpass audit: **92 mapped facilities** (60 schools, 18 hospitals, 11 colleges, 3 clinics), with **0 flagged at-risk** at a 15% local flood-fraction threshold.

## Files

- `src/floodlens_bd.py` - SAR backscatter, DEM slope/HAND proxy, spatial split, and metric functions
- `notebooks/FloodLens_BD_PhysicsGuided_Kaggle.ipynb` - full Kaggle GPU notebook (Cells 1-10)
- `results/` - CSV/JSON metrics, OSM facility list, and figures
- `docs/index.html` - interactive Folium flood map (GitHub Pages)
- `paper/FloodLens_BD_Preprint.pdf` - 4-page technical report

## Quick Start

```bash
pip install -r requirements.txt
```

Open `notebooks/FloodLens_BD_PhysicsGuided_Kaggle.ipynb` on Kaggle (T4 GPU) or locally to reproduce all runs.

## License

MIT License. See [LICENSE](LICENSE).

## Citation

If you use FloodLens-BD in your work, please cite:

- **DOI:** [10.5281/zenodo.24690530](https://doi.org/10.5281/zenodo.24690530)
