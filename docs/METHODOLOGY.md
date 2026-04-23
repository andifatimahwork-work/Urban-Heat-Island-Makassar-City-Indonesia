# 📐 Technical Methodology
## UHI Makassar 2024 — Detailed Pipeline Documentation

---

## 1. Study Area

**Makassar City** (Kota Makassar) is the capital of South Sulawesi Province, Indonesia, and the largest city in Eastern Indonesia with a population of approximately 1.8 million. The city is situated at the southwestern tip of Sulawesi Island, bordered by the Makassar Strait to the west.

**Key geographic characteristics relevant to UHI:**
- **Coastal position:** Direct exposure to sea breeze from Makassar Strait moderates urban temperatures, especially in dry season
- **Low elevation:** Almost entirely below 50m ASL (mean ~10m), creating negligible orographic effects
- **Fish pond (tambak) landscape:** Large areas of aquaculture ponds in eastern districts (Biringkanaya, Tamalanrea) act as evaporative cooling surfaces
- **Rapid urbanization:** Biringkanaya and Tamalanrea have seen significant conversion of tambak to built-up area in the 2015–2024 period
- **Monsoon climate:** Strong wet season (Nov–Mar) / dry season (May–Oct) contrast driven by the Australian-Asian monsoon system

---

## 2. Data Acquisition Pipeline (Google Earth Engine)

### 2.1 Satellite Data

**Landsat 9 Collection 2 Tier 1 Level-2** was selected for the following reasons:
- **LST availability:** Thermal infrared (Band ST_B10) provides calibrated surface temperature at 30m resolution — Sentinel-2 lacks thermal bands
- **Spatial resolution:** 30m is sufficient to differentiate urban land cover types at neighborhood scale
- **Temporal coverage:** 16-day revisit cycle; monthly compositing averages 1–3 clean scenes per month
- **Radiometric quality:** C02 L2 products include surface reflectance correction and quality flags (QA_PIXEL)

**Why not MODIS?** MODIS LST (MOD11A1) provides daily coverage but at 1km resolution — insufficient for intra-urban UHI mapping where heterogeneity occurs at 30–200m scales.

### 2.2 Cloud Masking Strategy

```javascript
function maskL9clouds(image) {
  var qa = image.select('QA_PIXEL');
  var cloudShadow = qa.bitwiseAnd(1 << 3).eq(0);  // bit 3: cloud shadow
  var cloud       = qa.bitwiseAnd(1 << 4).eq(0);  // bit 4: cloud
  return image.updateMask(cloudShadow.and(cloud));
}
```

Both cloud AND cloud shadow must be absent — a conservative approach that sacrifices some coverage for radiometric accuracy. This resulted in **3 excluded months** (February, March, December) due to insufficient clean pixels during the wet season peak.

### 2.3 LST Conversion

Landsat 9 ST_B10 digital numbers are converted to Celsius using official USGS scale factors:

```
Radiance = DN × 0.00341802 + 149.0   [W/m²/sr/μm]
LST_Kelvin = Radiance                 [already in Kelvin after offset]
LST_Celsius = LST_Kelvin − 273.15
```

**Effective formula:**
```
LST (°C) = (DN × 0.00341802 + 149.0) − 273.15
```

This produced LST values ranging from **13.28°C to 59.00°C** across the study period — consistent with Makassar's tropical climate and extreme surface heating of impervious materials.

### 2.4 Rural Baseline Definition

The UHI magnitude is calculated relative to a dynamic monthly rural baseline:

```javascript
var naturalClasses = worldCover.eq(10)   // Trees
  .or(worldCover.eq(20))                 // Shrubland
  .or(worldCover.eq(30));                // Grassland

var ruralMask = naturalClasses
  .and(ndvi.gt(0.3))   // Must be spectrally vegetated
  .and(ndbi.lt(0));    // Must not be built-up
```

**Quality guard:** Months with fewer than 200 rural pixels were excluded to prevent unreliable baseline estimates. This threshold corresponds to ~0.18 km² of qualifying rural surface, well below Makassar's total vegetated area.

**Rationale for triple filter:**
- WorldCover class alone may contain pixels transitioning to built-up (misclassification)
- NDVI > 0.3 ensures active vegetation cover
- NDBI < 0 excludes any bare soil or rocky outcrops classified as natural land cover

### 2.5 K-Means Stratification

Before sampling, the study area was stratified into **6 land surface clusters** using annual mean NDVI and NDBI:

```javascript
var clusterer = ee.Clusterer.wekaKMeans(6).train(training);
```

This ensures proportional representation of all land cover types — without stratification, random sampling would heavily oversample the most spatially dominant class (suburban/mixed urban in Makassar's case), creating training bias.

---

## 3. Feature Engineering (Python)

### 3.1 Temporal Encoding

Month integers (1–12) are cyclical — December and January are temporally adjacent but numerically distant. Linear encoding fails to represent this. Sine-cosine transformation preserves cyclical distance:

```python
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
```

**Season assignment:**
- Wet: months ∈ {1, 2, 3, 4, 11, 12} (November–April)
- Dry: months ∈ {5, 6, 7, 8, 9, 10} (May–October)

### 3.2 Feature Selection Rationale

| Feature | Type | Justification |
|---------|------|---------------|
| NDVI | Dynamic | Direct measure of vegetation cooling capacity |
| NDBI | Dynamic | Proxy for built-up intensity |
| MNDWI | Dynamic | Water body detection (MNDWI > NDWI for urban areas) |
| NDVI_std | Static | Temporal vegetation variability → land use change indicator |
| imperv_frac | Static | Continuous imperviousness (vs binary) via focal_mean |
| dist_water | Static | Distance decay of water body cooling effect |
| elevation | Static | Topographic control on temperature |
| month_sin, month_cos | Temporal | Monsoon seasonality encoding |

**Dropped feature:** `NDBI_focal` (focal mean of NDBI) was removed due to extremely high collinearity with NDBI (r = 0.91), which risks multicolinearity even in tree-based models by splitting feature importance across correlated variables.

### 3.3 Outlier Handling

Outliers were identified and removed using IQR-based clipping per feature. Initial dataset size was ~21,600 samples; after outlier removal and Desember drop: **14,692 clean rows**.

---

## 4. Imbalance Handling

The dataset had a 2.04x dry-to-wet imbalance (9,857 Dry vs 4,835 Wet), reflecting the longer dry season (6 months) and higher cloud-free scene availability in that period.

**Method:** Undersampling the majority class (Dry) to match minority class size:

```
Before: Dry=9,857 | Wet=4,835  (ratio: 2.04x)
After:  Dry=4,861 | Wet=4,831  (ratio: ~1.01x)
Total retained: 9,692 samples
```

Undersampling was preferred over SMOTE because:
- The dry season samples are not "missing" — they're genuinely more numerous
- SMOTE can introduce synthetic points with unrealistic feature combinations in geospatial data
- Sufficient data remains after undersampling (9,692 samples) for robust training

---

## 5. Spatial Block Cross-Validation

Standard k-fold cross-validation violates the assumption of independence when applied to spatially correlated data — nearby pixels share environmental and spectral similarity, causing **data leakage** that artificially inflates CV scores.

**Spatial Block CV implementation:**

```
Total blocks: 124
Block size: ~78 samples average
Train blocks: 99 (80%)
Test blocks:  25 (20%)
CV folds: 5 (within training blocks only)
```

The spatial blocks were defined by geographic clustering, ensuring that no spatially adjacent pixels appear in both training and validation sets during CV.

**Evidence that this matters:** CV RMSE (3.117°C) and test RMSE (3.664°C) show a modest but real gap — if spatial leakage were present with random split, CV RMSE would be unrealistically optimistic.

---

## 6. Model Evaluation

### 6.1 Hyperparameter Tuning

RandomizedSearchCV with 20 candidates × 5 folds = 100 fits per model:

**Random Forest search space:**
```python
{
  'n_estimators': [100, 200, 300, 500],
  'max_depth': [None, 10, 20, 30],
  'max_features': ['sqrt', 'log2', 0.5],
  'min_samples_split': [2, 5, 10]
}
```

**XGBoost search space:**
```python
{
  'n_estimators': [100, 200, 300],
  'max_depth': [4, 6, 8],
  'learning_rate': [0.01, 0.05, 0.1],
  'subsample': [0.7, 0.8, 1.0],
  'colsample_bytree': [0.7, 0.8, 1.0],
  'min_child_weight': [1, 3, 5]
}
```

### 6.2 Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| RMSE | √(mean(ŷ−y)²) | Overall error in °C units |
| MAE | mean(\|ŷ−y\|) | Median-robust error |
| R² | 1 − SS_res/SS_tot | Variance explained |
| Bias | mean(ŷ−y) | Systematic over/underestimation |

### 6.3 Segmented Error Analysis

Errors were disaggregated by UHI zone to identify systematic model failures:

| Zone | Description | RF Performance |
|------|-------------|----------------|
| Extreme Cool | UHI < −10°C | RMSE=7.863°C, Bias=+6.305°C ⚠️ |
| Moderate Cool | −10°C ≤ UHI < 0°C | RMSE=2.594°C, Bias=+0.462°C ✓ |
| Positive UHI | UHI ≥ 0°C | RMSE=3.946°C, Bias=−2.888°C ⚠️ |

The model **underestimates extreme cooling** (water bodies, dense mangrove) and **underestimates extreme warming** (dense urban core). This is a known limitation of ensemble methods: they tend to predict toward the mean distribution.

---

## 7. SHAP (SHapley Additive exPlanations)

SHAP values were computed for both RF and XGBoost using the TreeExplainer:

```python
import shap
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)
```

**Key interpretations:**

- **`month_cos` dominance (0.913°C):** Confirms that monsoon phase is the primary driver of UHI variability in Makassar — more important than any landscape variable. High `month_cos` (near +1 = Dec/Jan = wet season) contributes positively to UHI; low values (near −1 = June = dry season) push UHI negative as rural LST surges under dry conditions.

- **`imperv_frac` (0.833°C):** Near-monotonic positive relationship — more impervious surface = higher UHI contribution. Critical for urban planning: targeted greening in high-imperviousness zones (Panakkukang, Biringkanaya commercial) would yield measurable UHI reduction.

- **`MNDWI` (0.798°C):** Strongly negative SHAP at high MNDWI values confirms water bodies as primary cooling mechanism. The fish ponds (tambak) of eastern Makassar represent significant natural UHI mitigation infrastructure.

- **`elevation` (0.148°C):** Lowest importance, consistent with Makassar's near-flat topography (most pixels between 0–30m ASL).

---

## 8. Spatial Prediction

The trained RF model was applied to monthly GeoTIFF stacks (30m, EPSG:32750):

```
Raster dimensions: 843 × 1039 pixels = 875,877 total pixels
Valid pixels per month: 80,972 (Jan) to 206,489 (Jul)
```

**Annual mean computation:** Pixel-wise mean across 9 monthly predictions, weighted by valid pixel availability.

**Hotspot classification** used quantile-based thresholds on the annual mean UHI raster:
```
Q20 = −3.01°C  → Cool/Low boundary
Q40 = −0.35°C  → Low/Moderate boundary
Q60 = +0.62°C  → Moderate/High boundary
Q80 = +1.27°C  → High/Extreme boundary
```

---

## 9. Spatial Autocorrelation Analysis

**Moran's I** was computed on model residuals to test for remaining spatial structure:

```python
from esda.moran import Moran
from libpysal.weights import KNN

w = KNN.from_dataframe(test_gdf, k=8)
moran = Moran(residuals, w)
# Result: I = 0.257, p = 0.001
```

A significant positive Moran's I (0.257) indicates that the model's errors are spatially clustered — nearby test points tend to have errors of the same sign. This implies that at least one spatially structured variable relevant to UHI is missing from the feature set (likely urban morphology / 3D building data or localized wind patterns from the Makassar Strait).

---

*Last updated: 2024 | Contact: [your.email@example.com]*
