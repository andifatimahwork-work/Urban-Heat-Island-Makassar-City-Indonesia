# 🌆 Urban Heat Island Mapping — Makassar City 2024
### A GeoAI End-to-End Pipeline: Google Earth Engine → Machine Learning → Spatial Prediction

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![GEE](https://img.shields.io/badge/Google%20Earth%20Engine-JavaScript-4285F4?logo=google&logoColor=white)
![Landsat](https://img.shields.io/badge/Landsat%209-C02%20L2-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Resolution](https://img.shields.io/badge/Resolution-30m-orange)

</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Key Results](#-key-results)
- [Pipeline Architecture](#-pipeline-architecture)
- [Repository Structure](#-repository-structure)
- [Data Sources](#-data-sources)
- [Methodology](#-methodology)
- [Installation & Usage](#-installation--usage)
- [Results Summary](#-results-summary)
- [Limitations & Future Work](#-limitations--future-work)
- [Citation](#-citation)

---

## 🔍 Overview

This project presents a **full GeoAI pipeline** for mapping and predicting Urban Heat Island (UHI) intensity across Makassar City, Indonesia — one of the fastest-growing coastal metropolises in Eastern Indonesia — using **Landsat 9 imagery, Google Earth Engine, and ensemble machine learning**.

UHI is defined here as the **Land Surface Temperature (LST) difference between urban pixels and a dynamic rural baseline**, computed monthly from January to November 2024 (9 valid months after cloud filtering).

**Why Makassar?**
Makassar is a tropical coastal city (~1.8M population) with rapid urban expansion in districts like Biringkanaya and Tamalanrea, significant fish pond (*tambak*) ecosystems, and a strong monsoon climate — making it an ideal case study for understanding how **seasonality interacts with urban morphology** to drive UHI dynamics in tropical Southeast Asia.

---

## 🏆 Key Results

| Metric | Value |
|--------|-------|
| **Best Model** | Random Forest |
| **Test RMSE** | 3.664 °C |
| **Test MAE** | 2.654 °C |
| **Test R²** | 0.488 |
| **Model Bias** | +0.039 °C (slight overestimate) |
| **Annual Mean UHI** | −0.76 °C |
| **Annual UHI Std** | 2.72 °C |
| **Spatial Resolution** | 30 m |
| **Valid Months** | 9 (Jan, Apr–Nov) |
| **Training Samples** | 8,390 |
| **Prediction Coverage** | 875,877 pixels / month |
| **Residual Moran's I** | 0.257 (p = 0.001) |

### Top Features by SHAP Importance
| Rank | Feature | Mean \|SHAP\| (°C) | Physical Meaning |
|------|---------|-----------------|-----------------|
| 1 | `month_cos` | 0.913 | Monsoon phase (wet/dry cycle) |
| 2 | `imperv_frac` | 0.833 | Impervious surface fraction |
| 3 | `month_sin` | 0.832 | Monsoon timing |
| 4 | `MNDWI` | 0.798 | Water body presence |
| 5 | `dist_water` | 0.577 | Distance to nearest water |
| 6 | `NDBI` | 0.384 | Built-up index |
| 7 | `NDVI` | 0.265 | Vegetation density |
| 8 | `NDVI_std` | 0.264 | Seasonal vegetation variability |
| 9 | `elevation` | 0.148 | Topographic height |

---

## 🔄 Pipeline Architecture

```mermaid
graph TD
    A[🛰️ Landsat 9 C02 L2\nGEE Collection] --> B[☁️ Cloud Masking\nQA_PIXEL Band]
    B --> C[📐 Scale Factors\nDN → °C / Reflectance]
    C --> D[📅 Monthly Median\nComposites Jan–Dec]
    D --> E{Valid scenes?}
    E -- No scenes --> F[🚫 Skip Month\nFlag valid=0]
    E -- rural_px < 200 --> F
    E -- Valid --> G[📊 Spectral Indices\nNDVI · NDBI · MNDWI]
    G --> H[🏙️ Static Layers\nimperv_frac · dist_water\nelevation · NDVI_std]
    H --> I[🌡️ UHI Computation\nLST − mean rural LST]
    I --> J[🗺️ K-Means Clustering\n6 clusters for stratification]
    J --> K[📍 Stratified Sampling\n400 pts/cluster/month]
    K --> L[📤 Export CSV + GeoTIFF\nGoogle Drive]

    L --> M[🐍 Python Pipeline]
    M --> N[🧹 Outlier Handling\n+ Season Balancing]
    N --> O[⚖️ Imbalance Fix\nDry:Wet 2.04x → 1.01x]
    O --> P[🧱 Spatial Block CV\n124 blocks · 5-fold]
    P --> Q[🔧 Hyperparameter Tuning\nRandomizedSearchCV]
    Q --> R[🌲 Random Forest\nRMSE=3.664 R²=0.488]
    Q --> S[⚡ XGBoost\nRMSE=3.711 R²=0.475]
    R --> T[📈 SHAP Analysis\nFeature Importance]
    R --> U[🗺️ Full Raster Prediction\n875,877 px · 9 months]
    U --> V[🔥 Hotspot Classification\nQuantile-based 5 classes]
    V --> W[📊 Seasonal Analysis\nWet vs Dry UHI Maps]
```

---

## 📁 Repository Structure

```
UHI-Makassar-2024/
│
├── 📄 README.md                        # This file
├── 📄 requirements.txt                 # Python dependencies
├── 📄 environment.yml                  # Conda environment
├── 📄 .gitignore
│
├── 📂 gee/
│   └── 01_data_acquisition.js          # Full GEE pipeline (Steps 1–12)
│
├── 📂 notebooks/
│   └── UHI_mks24_modeling.ipynb        # Main Python notebook
│
├── 📂 docs/
│   └── METHODOLOGY.md                  # Detailed technical methodology
│
└── 📂 results/
    ├── figures/                        # All output plots
    │   ├── uhi_distribution.png
    │   ├── correlation_heatmap.png
    │   ├── scatter_features.png
    │   ├── spatial_block_split.png
    │   ├── rf_final_scatter.png
    │   ├── shap_summary.png
    │   ├── shap_importance.png
    │   ├── shap_dependence_top4.png
    │   ├── shap_waterfall.png
    │   ├── spatial_residuals.png
    │   ├── annual_uhi_hotspot.png
    │   ├── seasonal_comparison.png
    │   └── monthly_uhi_grid.png
    └── metrics/
        └── model_metrics_summary.csv   # All evaluation metrics
```

---

## 🛰️ Data Sources

| Dataset | Source | Resolution | Usage |
|---------|--------|-----------|-------|
| Landsat 9 C02 T1 L2 | USGS / GEE | 30 m / 16-day | LST, spectral bands |
| ESA WorldCover v200 | ESA / GEE | 10 m | Land cover, imperviousness |
| JRC Global Surface Water v1.4 | JRC / GEE | 30 m | Water mask, dist_water |
| NASA NASADEM | NASA / GEE | 30 m | Elevation |
| GADM Administrative Boundaries | GADM | Vector | ROI (Makassar City) |

**Study Area:** Makassar City, South Sulawesi, Indonesia  
**Bounding Box:** ~119.28°E–119.52°E, ~5.03°S–5.22°S  
**CRS:** EPSG:32750 (UTM Zone 50S)  
**Period:** January – November 2024 (9 valid months)

---

## 🔬 Methodology

### 1. Remote Sensing (Google Earth Engine)

**Cloud Masking:** Landsat 9 QA_PIXEL bitwise masking — bit 3 (cloud shadow) and bit 4 (cloud) both must be clear.

**LST Conversion:**
```
LST (°C) = DN × 0.00341802 + 149.0 − 273.15
```

**Rural Baseline Definition:**
```
Rural pixels = WorldCover ∈ {Trees(10), Shrubland(20), Grassland(30)}
               AND NDVI > 0.3
               AND NDBI < 0
               AND rural_pixel_count > 200 per month
```

**UHI Intensity:**
```
UHI (°C) = LST_pixel − mean(LST_rural)
```

### 2. Feature Engineering (Python)

| Feature | Type | Description |
|---------|------|-------------|
| `NDVI` | Dynamic | Normalized Difference Vegetation Index |
| `NDBI` | Dynamic | Normalized Difference Built-up Index |
| `MNDWI` | Dynamic | Modified NDWI (Green-SWIR1) |
| `NDVI_std` | Static | Temporal std of NDVI across 9 months |
| `imperv_frac` | Static | ESA built-up, 3px focal mean |
| `dist_water` | Static | Euclidean distance to JRC water (m) |
| `elevation` | Static | NASA DEM (m) |
| `month_sin` | Temporal | sin(2π·month/12) |
| `month_cos` | Temporal | cos(2π·month/12) |

### 3. Spatial Cross-Validation

**Spatial Block CV** was used instead of random k-fold to prevent spatial data leakage — adjacent pixels share spectral autocorrelation that would artificially inflate model performance.

- 124 spatial blocks (~78 samples/block)
- 80/20 train-test split → 99 train blocks, 25 test blocks
- 5-fold CV within training blocks for hyperparameter tuning

### 4. Models

**Random Forest (Best Model)**
```
n_estimators=300, max_features='sqrt',
min_samples_split=5, max_depth=None
CV RMSE: 3.117°C | Test RMSE: 3.664°C
```

**XGBoost**
```
n_estimators=300, max_depth=6, learning_rate=0.05,
subsample=0.7, colsample_bytree=0.7
CV RMSE: 3.124°C | Test RMSE: 3.711°C
```

---

## 💻 Installation & Usage

### Prerequisites
- Python 3.10+
- Google Earth Engine account (for GEE script)
- ~4GB RAM minimum for full raster prediction

### Setup

```bash
# Clone repository
git clone https://github.com/andifatimahwork-work/UHI-Makassar-2024.git
cd UHI-Makassar-2024

# Option A: pip
pip install -r requirements.txt

# Option B: conda (recommended)
conda env create -f environment.yml
conda activate uhi-makassar
```

### Step 1: Data Acquisition (GEE)

1. Open [Google Earth Engine Code Editor](https://code.earthengine.google.com/)
2. Upload GADM Makassar boundary as a GEE Asset
3. Open and run `gee/01_data_acquisition.js`
4. Submit export tasks from the **Tasks** tab
5. Download exported CSV and GeoTIFF files from Google Drive

### Step 2: Modeling & Analysis (Python)

```bash
jupyter notebook notebooks/UHI_mks24_modeling.ipynb
```

The notebook is structured in sequential cells — run top to bottom. Key sections:
- **Cell 1–5:** Data loading and cleaning
- **Cell 6–10:** EDA, correlation, temporal encoding
- **Cell 11–15:** Imbalance handling, spatial block split
- **Cell 16–20:** Model tuning and evaluation
- **Cell 21–25:** SHAP analysis
- **Cell 26–30:** Full raster prediction and hotspot mapping

---

## 📊 Results Summary

### Seasonal Dynamics

| Season | Months | Mean UHI | Interpretation |
|--------|--------|----------|----------------|
| Wet | Jan, Apr, Nov | **+0.03°C** | Classic UHI — urban warmer than rural |
| Dry | May–Oct | **−1.09°C** | Urban Cool Island — rural LST surges |
| **Difference** | | **1.13°C** | Monsoon-driven UHI reversal |

### Monthly UHI Statistics (Full Raster Prediction)

| Month | Valid Pixels | Mean UHI | Max UHI | Min UHI |
|-------|-------------|----------|---------|---------|
| Jan | 80,972 | +1.47°C | +8.20°C | −7.21°C |
| Apr | 169,070 | −1.17°C | +5.45°C | −11.13°C |
| May | 194,235 | −0.99°C | +5.52°C | −10.57°C |
| Jun | 200,424 | +1.32°C | +7.59°C | −15.50°C |
| Jul | 206,489 | −1.16°C | +6.09°C | −12.61°C |
| Aug | 192,326 | −0.61°C | +8.16°C | −16.13°C |
| **Sep** | 177,671 | **−3.80°C** | +6.84°C | −15.68°C |
| Oct | 174,460 | −1.73°C | +5.26°C | −17.63°C |
| Nov | 193,788 | +0.25°C | +6.69°C | −12.42°C |

### Hotspot Classification (Quantile-based, Annual Mean)

| Class | Threshold | Spatial Pattern |
|-------|-----------|----------------|
| 🔴 Extreme | > +1.27°C (Q80) | Urban core, Panakkukang |
| 🟠 High | +0.62°C – +1.27°C | Periurban commercial zones |
| 🟡 Moderate | −0.35°C – +0.62°C | Mixed urban-vegetation |
| 🔵 Low | −3.01°C – −0.35°C | Suburban, sparse urban |
| 🟣 Cool | < −3.01°C (Q20) | Coastal, tambak, mangrove |

### Error Analysis by UHI Zone

| Zone | N | RMSE | MAE | Bias | Note |
|------|---|------|-----|------|------|
| Extreme Cool (<−10°C) | 103 | 7.863°C | 6.686°C | +6.305°C | Underestimates water/mangrove cooling |
| Moderate Cool (−10–0°C) | 855 | 2.594°C | 2.005°C | +0.462°C | Best performance zone |
| Positive UHI (≥0°C) | 344 | 3.946°C | 3.061°C | −2.888°C | Underestimates urban heat |

---

## ⚠️ Limitations & Future Work

### Current Limitations

1. **Spatial autocorrelation in residuals** — Moran's I = 0.257 (p=0.001) indicates unmodeled spatial structure. A Geographically Weighted Random Forest (GWRF) approach could address non-stationarity.

2. **Missing months** — February, March, and December excluded due to cloud cover. Annual statistics may underrepresent peak wet season UHI.

3. **Extreme cool zone errors** — High RMSE (7.863°C) for pixels below −10°C (water bodies, dense mangrove). Explicit water masking or separate submodel recommended.

4. **Static urban morphology** — No building height, sky view factor, or 3D urban canyon metrics included. These likely explain residual spatial patterns in the city center.

5. **Single satellite sensor** — Landsat 9's 16-day revisit means monthly composites may not capture diurnal or sub-monthly UHI variation.

### Future Improvements

- [ ] Add **building height data** (OSM / BPS) as urban canyon proxy
- [ ] Integrate **BMKG hourly wind data** to model sea breeze effects from Makassar Strait
- [ ] Implement **Geographically Weighted RF** to capture spatial non-stationarity
- [ ] Extend to **multi-year analysis** (2020–2024) to detect UHI trends with urban expansion
- [ ] Validate against **in-situ meteorological stations** (BMKG Makassar)
- [ ] Include **nighttime LST** (VIIRS/Landsat night) for comparing diurnal UHI patterns
- [ ] Develop **web dashboard** for real-time UHI monitoring

---

## 🏙️ Policy Implications

Based on SHAP analysis, the most impactful interventions for reducing UHI in Makassar are:

1. **Preserve tambak (fish ponds)** — `dist_water` SHAP = 0.577°C — eastern pond networks are critical cooling infrastructure, not just economic assets
2. **Regulate imperviousness** — `imperv_frac` SHAP = 0.833°C — mandatory green coverage ratios in Biringkanaya and Tamalanrea development plans
3. **Monsoon-aware heat risk** — Wet season (+0.03°C) poses greater health risk despite lower absolute temperatures because of combined humidity + urban warmth; dry season UCIs mask absolute LST extremes (Sep: 38.37°C mean rural LST)

---

## 📚 References

- Landsat Collection 2 Level-2 Science Product Guide, USGS, 2023
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo.
- Pekel, J.-F. et al. (2016). High-resolution mapping of global surface water. *Nature*, 540, 418–422.
- Lundberg, S.M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Roberts, D.R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.

---

## 📄 Citation

If you use this work or code, please cite:

```bibtex
@misc{uhimakassar2024,
  author    = {[Andi Fatimah]},
  title     = {Urban Heat Island Mapping — Makassar City 2024:
               A GeoAI End-to-End Pipeline},
  year      = {2024},
  publisher = {GitHub},
  url       = {https://github.com/andifatimahwork-work/UHI-Makassar-2024}
}
```

---

## 📝 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built with** 🛰️ Google Earth Engine · 🐍 Python · 🌲 Scikit-learn · ⚡ XGBoost · 📊 SHAP · 🗺️ Rasterio

*If this project helped you, please consider giving it a ⭐*

</div>
