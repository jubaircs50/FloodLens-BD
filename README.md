# FloodLens-BD: Physics-Guided SAR Flood Segmentation & Cross-Basin Generalization in Bangladesh

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data: Planetary Computer](https://img.shields.io/badge/STAC-Microsoft%20Planetary%20Computer-0078D4)](https://planetarycomputer.microsoft.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**FloodLens-BD** is a physics-guided remote sensing and computer vision research pipeline for flood extent mapping and humanitarian impact auditing in Bangladesh using **Sentinel-1 SAR (RTC VV/VH)**, **Copernicus 30m DEM**, **ESA WorldCover 10m**, and **OpenStreetMap** infrastructure data.

Beyond standard single-date SAR U-Net baselines, this study demonstrates two core empirical findings on the **August 2024 Feni–Cumilla flash flood** and **June 2024 Sylhet–Sunamganj haor flood**:

1. **Physics-Guided Feature Engineering (+40.32 pp IoU):** Injecting microwave backscatter physics ($\sigma^0_{VV}, \sigma^0_{VH}$, polarization ratio $\text{VH}-\text{VV}$, temporal drop $\Delta\sigma^0_{VV}$) and topographic hydrology (DEM elevation & slope) lifts North/South spatial-block IoU from **38.80%** (Pure-SAR 2ch) to **79.12%** (Physics-Guided 8ch) with **0.00% Urban FPR**.
2. **Cross-Basin Domain Shift Discovery & Fix (+80.67 pp Zero-Shot IoU):** Standard per-scene Z-score normalization collapses zero-shot generalization when transferring from a coastal plain (Feni, ~5% flooded) to a heavily inundated wetland basin (Sylhet Haor) (**IoU = 0.06%**), because scene-level mean shifts destroy absolute decibel (dB) backscatter physics. Replacing per-scene Z-scoring with **Fixed Physical Scaling** restores zero-shot Sylhet generalization to **80.73% IoU / 89.34% F1** with zero retraining.

![FloodLens-BD 4-Panel Ablation and Flood Map](results/figures/floodlens_bd_ablation_map.png)

---

## Key Results

### 1. In-Domain Spatial-Block Ablation — Feni–Cumilla, Bangladesh (Aug 2024)
*Strict North (train, 77 tiles) / South (test, 22 tiles) split with zero spatial overlap.*

| Model | Channels | IoU (%) | F1-Score (%) | Precision (%) | Recall (%) | Urban FPR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure-SAR Baseline (`VV_fld, VH_fld`) | 2 | 38.80 | 55.91 | 38.94 | 99.10 | 0.00 |
| BiTemporal SAR (`Pre + Flood VV/VH`) | 4 | 65.26 | 78.98 | 65.91 | 98.52 | 0.04 |
| **FloodLens-BD Physics-Guided** | **8** | **79.12** | **88.35** | **81.69** | **96.19** | **0.00** |

### 2. Zero-Shot Cross-Basin Generalization — Trained on Feni North → Tested on Sylhet–Sunamganj (June 2024)

| Normalization Strategy (8ch Physics-Guided U-Net) | Evaluation Basin | IoU (%) | F1-Score (%) | Precision (%) | Recall (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Per-Scene Z-Score (Standard ML) | Sylhet (Zero-Shot) | 0.06 | 0.13 | 81.82 | 0.06 |
| **Fixed Physical Scaling (FloodLens-BD)** | **Sylhet (Zero-Shot)** | **80.73** | **89.34** | **80.74** | **99.99** |
| Fixed Physical Scaling (FloodLens-BD) | Feni South (In-Domain) | 69.32 | 81.88 | 69.76 | 99.10 |

### 3. Humanitarian & Land-Cover Impact Audit (Feni–Cumilla AOI)
- **Newly Flooded Area:** **57.76 km²** (5,775.5 hectares) within the 33 km × 33 km AOI (`[91.22, 22.88, 91.55, 23.18]`).
- **Agricultural Cropland Affected (ESA WorldCover Class 40):** **5,701.6 hectares (98.7%)**.
- **Critical Infrastructure Audited (OpenStreetMap):** **92 facilities** (60 schools, 18 hospitals, 11 colleges, 3 clinics).

---

## Repository Structure

```text
FloodLens-BD/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── src/
│   └── floodlens_bd.py                        # Core SAR physics, spatial tiling & evaluation module
├── notebooks/
│   └── FloodLens_BD_PhysicsGuided_Kaggle.ipynb # Complete executed Kaggle GPU pipeline
├── results/
│   ├── floodlens_summary.json                 # Feni-Cumilla ablation & land-cover impact
│   ├── cross_region_sylhet_results.json       # Z-score cross-basin failure & OSM audit
│   ├── physics_invariant_generalization.json  # Fixed Physical Scaling breakthrough
│   └── figures/
│       └── floodlens_bd_ablation_map.png      # 4-panel Sentinel-1 / DEM / Flood / Ablation figure
└── docs/
    └── index.html                             # Interactive Folium flood map (GitHub Pages)
```

---

## Reproducibility & Quickstart

All satellite layers (**Sentinel-1 RTC**, **Copernicus GLO-30 DEM**, **ESA WorldCover 10m**) are streamed directly from the **Microsoft Planetary Computer STAC API** with zero API keys or authentication required.

```bash
git clone https://github.com/YOUR_USERNAME/FloodLens-BD.git
cd FloodLens-BD
pip install -r requirements.txt
```

To reproduce all experiments end-to-end on Kaggle (free T4 GPU, ~5 minutes):
1. Import `notebooks/FloodLens_BD_PhysicsGuided_Kaggle.ipynb` into Kaggle.
2. Enable **Settings → Internet = On** and **Accelerator = GPU T4**.
3. Run all cells from top to bottom.

---

## Limitations & Future Work
- **Reference Mask Circularity:** Because cloud cover prevented cloud-free optical Sentinel-2 acquisitions during peak monsoon inundation, the reference flood masks were derived from dual-polarization SAR change physics ($\sigma^0_{VV}, \Delta\sigma^0_{VV}$, slope, and WorldCover permanent-water exclusion). Future work will benchmark against manually delineated or high-resolution optical flood inventories.
- **Urban Double-Bounce:** C-band SAR backscatter in dense urban cores can exhibit double-bounce enhancement; integrating interferometric coherence is a promising next step.

## License
Released under the [MIT License](LICENSE).

## Citation

If you use GONIT-PROOF or BanglaProcessBench in your work, please cite:

- **DOI:** [10.5281/zenodo.24725248](https://doi.org/10.5281/zenodo.24725248)
