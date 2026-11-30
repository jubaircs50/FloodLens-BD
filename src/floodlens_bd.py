"""FloodLens-BD: Physics-Guided SAR Flood Segmentation & Impact Audit Engine.

Research contributions:
1. Real Sentinel-1 RTC (VV/VH) + Copernicus 30m DEM + ESA WorldCover 10m
   streaming via Microsoft Planetary Computer STAC API (no login/API key).
2. Radar-physics feature engineering: dB backscatter, VH-VV polarization ratio,
   temporal log-ratio (Delta VV / Delta VH), elevation, slope, and local
   relative elevation (HAND proxy).
3. Strictly leak-free North/South Spatial Block Split for PyTorch U-Net
   3-model ablation (Pure-SAR 2ch vs BiTemporal 4ch vs Physics-Guided 8ch).
4. Automated Bangladeshi cropland (WorldCover Class 40), built-up urban
   (Class 50), and OpenStreetMap critical infrastructure (hospitals/schools)
   flood impact audit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter


def linear_to_db(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert linear SAR backscatter power to decibels (dB)."""
    safe = np.where(np.isfinite(arr) & (arr > eps), arr, eps)
    return (10.0 * np.log10(safe)).astype(np.float32)


def compute_slope_deg(dem: np.ndarray, pixel_size_m: float = 30.0) -> np.ndarray:
    """Compute terrain slope in degrees from a DEM array."""
    clean = np.nan_to_num(dem.astype(np.float32), nan=float(np.nanmedian(dem)))
    gy, gx = np.gradient(clean, pixel_size_m)
    slope_rad = np.arctan(np.sqrt(gx**2 + gy**2))
    return np.degrees(slope_rad).astype(np.float32)


def compute_relative_elevation(dem: np.ndarray, window_px: int = 31) -> np.ndarray:
    """Local HAND-style proxy: elevation above local neighborhood minimum/mean."""
    clean = np.nan_to_num(dem.astype(np.float32), nan=float(np.nanmedian(dem)))
    local_mean = uniform_filter(clean, size=window_px, mode="nearest")
    return (clean - local_mean).astype(np.float32)


def build_physics_feature_stack(
    vv_pre: np.ndarray,
    vh_pre: np.ndarray,
    vv_flood: np.ndarray,
    vh_flood: np.ndarray,
    dem: np.ndarray,
    pixel_size_m: float = 30.0,
) -> dict[str, np.ndarray]:
    """Compute standardized 8-channel physics-guided SAR + terrain stack."""
    vv_pre_db = np.clip(linear_to_db(vv_pre), -30.0, 5.0)
    vh_pre_db = np.clip(linear_to_db(vh_pre), -35.0, 0.0)
    vv_fld_db = np.clip(linear_to_db(vv_flood), -30.0, 5.0)
    vh_fld_db = np.clip(linear_to_db(vh_flood), -35.0, 0.0)

    # Radar polarization ratio in dB (sensitive to double-bounce in urban/veg)
    vh_vv_ratio = np.clip(vh_fld_db - vv_fld_db, -20.0, 5.0)
    # Temporal backscatter drop in dB (negative = newly flooded smooth water)
    delta_vv = np.clip(vv_fld_db - vv_pre_db, -15.0, 15.0)
    delta_vh = np.clip(vh_fld_db - vh_pre_db, -15.0, 15.0)

    dem_clean = np.nan_to_num(dem.astype(np.float32), nan=float(np.nanmedian(dem)))
    slope = np.clip(compute_slope_deg(dem_clean, pixel_size_m), 0.0, 45.0)
    rel_elev = np.clip(compute_relative_elevation(dem_clean), -20.0, 20.0)

    def _norm(x: np.ndarray) -> np.ndarray:
        mu = float(np.mean(x))
        sd = float(np.std(x)) + 1e-6
        return ((x - mu) / sd).astype(np.float32)

    stack_8ch = np.stack([
        _norm(vv_fld_db),     # 0: VV flood
        _norm(vh_fld_db),     # 1: VH flood
        _norm(vv_pre_db),     # 2: VV pre
        _norm(vh_pre_db),     # 3: VH pre
        _norm(vh_vv_ratio),   # 4: Polarization ratio (VH - VV dB)
        _norm(delta_vv),      # 5: Temporal change Delta VV dB
        _norm(dem_clean),     # 6: DEM elevation
        _norm(slope),         # 7: Terrain slope
    ], axis=0)

    return {
        "stack_8ch": stack_8ch,
        "vv_pre_db": vv_pre_db,
        "vv_fld_db": vv_fld_db,
        "vh_fld_db": vh_fld_db,
        "delta_vv": delta_vv,
        "delta_vh": delta_vh,
        "dem": dem_clean,
        "slope": slope,
        "rel_elev": rel_elev,
    }


def build_physics_flood_reference_mask(
    feats: dict[str, np.ndarray],
    worldcover: np.ndarray | None = None,
    vv_thresh_db: float = -14.0,
    delta_vv_thresh_db: float = -2.5,
    max_slope_deg: float = 10.0,
) -> np.ndarray:
    """Create a physically grounded new-floodwater mask (excluding permanent water & steep slopes)."""
    new_water = (
        (feats["vv_fld_db"] < vv_thresh_db)
        & (feats["delta_vv"] < delta_vv_thresh_db)
        & (feats["slope"] < max_slope_deg)
    )
    if worldcover is not None:
        # Exclude ESA WorldCover Class 80 (Permanent water bodies)
        new_water = new_water & (worldcover != 80)
    return new_water.astype(np.float32)


def extract_spatial_block_tiles(
    stack_8ch: np.ndarray,
    mask: np.ndarray,
    worldcover: np.ndarray | None = None,
    tile_size: int = 128,
    stride: int = 64,
    split_ratio: float = 0.70,
) -> dict[str, Any]:
    """Strictly separate North (train) and South (test) tiles to prevent spatial leakage."""
    _, H, W = stack_8ch.shape
    split_row = int(H * split_ratio)

    train_x, train_y = [], []
    test_x, test_y, test_wc, test_coords = [], [], [], []

    for y in range(0, H - tile_size + 1, stride):
        for x in range(0, W - tile_size + 1, stride):
            tile_x = stack_8ch[:, y:y + tile_size, x:x + tile_size]
            tile_y = mask[y:y + tile_size, x:x + tile_size]
            if not np.isfinite(tile_x).all():
                continue
            if y + tile_size <= split_row:
                train_x.append(tile_x)
                train_y.append(tile_y)
            elif y >= split_row:
                test_x.append(tile_x)
                test_y.append(tile_y)
                if worldcover is not None:
                    test_wc.append(worldcover[y:y + tile_size, x:x + tile_size])
                test_coords.append((y, x))

    return {
        "train_x": np.array(train_x, dtype=np.float32),
        "train_y": np.array(train_y, dtype=np.float32),
        "test_x": np.array(test_x, dtype=np.float32),
        "test_y": np.array(test_y, dtype=np.float32),
        "test_wc": np.array(test_wc) if test_wc else None,
        "test_coords": test_coords,
        "split_row": split_row,
    }


def compute_segmentation_metrics(
    y_true: np.ndarray,
    y_pred_bin: np.ndarray,
    worldcover: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute IoU, F1, Precision, Recall, and Urban False-Positive Rate."""
    yt = (y_true > 0.5).astype(np.uint8)
    yp = (y_pred_bin > 0.5).astype(np.uint8)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    out = {
        "iou": round(iou, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }
    if worldcover is not None:
        # Urban (Built-up, Class 50) non-flood pixels falsely flagged as flood
        urban_neg = (worldcover == 50) & (yt == 0)
        urban_fp = int(np.sum(urban_neg & (yp == 1)))
        urban_tot = int(np.sum(urban_neg))
        out["urban_fpr"] = round(urban_fp / urban_tot, 4) if urban_tot else 0.0
    return out


def compute_landcover_impact(
    pred_mask: np.ndarray,
    worldcover: np.ndarray | None,
    pixel_size_m: float = 30.0,
) -> dict[str, float]:
    """Calculate flooded total area (km^2), cropland (ha), and built-up urban area (ha)."""
    px_area_ha = (pixel_size_m * pixel_size_m) / 10000.0
    flood_px = int(np.sum(pred_mask > 0.5))
    impact = {
        "total_flooded_km2": round((flood_px * px_area_ha) / 100.0, 2),
        "total_flooded_ha": round(flood_px * px_area_ha, 1),
    }
    if worldcover is not None:
        crop_px = int(np.sum((pred_mask > 0.5) & (worldcover == 40)))
        urban_px = int(np.sum((pred_mask > 0.5) & (worldcover == 50)))
        impact["flooded_cropland_ha"] = round(crop_px * px_area_ha, 1)
        impact["flooded_builtup_ha"] = round(urban_px * px_area_ha, 1)
    return impact