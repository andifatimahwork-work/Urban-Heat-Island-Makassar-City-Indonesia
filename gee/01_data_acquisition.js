// STEP 1 . Define ROI
// Use table (GADMN administrative boundaries)
var makassar = table; 
var makassar = table.filter(ee.Filter.eq('NAME_2', 'Makassar'));

var roi = makassar.geometry();

// Visualization
Map.centerObject(roi, 11);
Map.addLayer(roi, {color: 'red'}, 'Batas Admin GADM');


// ── STEP 2 · Cloud mask ───────────────────────────────────────────
function maskL9clouds(image) {
  var qa = image.select('QA_PIXEL');
  var cloudShadow = qa.bitwiseAnd(1 << 3).eq(0);
  var cloud       = qa.bitwiseAnd(1 << 4).eq(0);
  return image.updateMask(cloudShadow.and(cloud));
}

// ── STEP 3 · Scale factors ────────────────────────────────────────
function applyScaleFactors(image) {
  var optical = image.select('SR_B.')
    .multiply(0.0000275).add(-0.2);
  // FIX: rename ST_B10 → LST here, ONCE
  var thermal = image.select('ST_B10')
    .multiply(0.00341802).add(149.0)
    .subtract(273.15)
    .rename('LST');           // ← renamed here, not in addIndices
  return image
    .addBands(optical, null, true)
    .addBands(thermal, null, true);
}

// ── STEP 4 · Monthly composites ───────────────────────────────────
var startYear = 2024;
var months    = ee.List.sequence(1, 12);

var raw = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
  .filterBounds(roi)
  .filterDate('2024-01-01', '2024-12-31')
  .map(maskL9clouds)
  .map(applyScaleFactors)
  .select(['SR_B3','SR_B4','SR_B5','SR_B6','LST']); // LST not ST_B10
  
  // ── Check clean scene count per month after cloud masking ────────
var cleanSceneCounts = months.map(function(m) {
  m = ee.Number(m);
  var start = ee.Date.fromYMD(startYear, m, 1);
  var end   = start.advance(1, 'month');
  return raw.filterDate(start, end).size();
});
print('Clean scenes per month (Jan–Dec):', cleanSceneCounts);
  
var monthlyComposites = months.map(function(m) {
  m = ee.Number(m);
  var start = ee.Date.fromYMD(startYear, m, 1);
  var end   = start.advance(1, 'month');

  var filtered = raw.filterDate(start, end);
  var count    = filtered.size();

  // If 0 scenes → return a blank placeholder image tagged with month
  // If ≥ 1 scene → return normal median composite
  var comp = ee.Algorithms.If(
    count.gt(0),
    filtered.median().clip(roi).set({month: m, year: startYear, valid: 1}),
    // Placeholder: single constant band image, all masked
    ee.Image.constant(0).selfMask()
      .rename('SR_B3')
      .set({month: m, year: startYear, valid: 0})
  );

  return ee.Image(comp);
});

var monthlyList = ee.ImageCollection(monthlyComposites);

// ── FILTER OUT invalid (empty) months before any further processing
var monthlyValid = monthlyList.filter(ee.Filter.eq('valid', 1));
print('Valid months count:', monthlyValid.size()); // should be < 12 if March=0

// ── STEP 5 · Indices — use monthlyValid ──────────────────────────
function addIndices(image) {
  var green = image.select('SR_B3');
  var red   = image.select('SR_B4');
  var nir   = image.select('SR_B5');
  var swir1 = image.select('SR_B6');
  // LST already renamed — just select it directly
  var lst   = image.select('LST');

  var ndvi       = nir.subtract(red).divide(nir.add(red)).rename('NDVI');
  var ndbi       = swir1.subtract(nir).divide(swir1.add(nir)).rename('NDBI');
  var mndwi      = green.subtract(swir1).divide(green.add(swir1)).rename('MNDWI');
  var ndbi_focal = ndbi.focal_mean({
    radius: 1, kernelType: 'square', units: 'pixels'
  }).rename('NDBI_focal');

  return image.addBands([ndvi, ndbi, mndwi, ndbi_focal]);
}

var monthlyWithIndices = monthlyValid.map(addIndices);

// ── STEP 6 · NDVI std — over valid months only ───────────────────
var ndviStd = monthlyWithIndices.select('NDVI')
  .reduce(ee.Reducer.stdDev())
  .rename('NDVI_std')
  .clip(roi);

// ── STEP 7 · Static layers ────────────────────────────────────────
var worldCover = ee.ImageCollection('ESA/WorldCover/v200')
  .first().select('Map').clip(roi);

var impervious = worldCover.eq(50)
  .focal_mean({radius: 3, kernelType: 'circle', units: 'pixels'})
  .rename('imperv_frac');

var jrc       = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').clip(roi);
var waterMask = jrc.select('occurrence').gt(50);

var distWater = waterMask.not()
  .cumulativeCost({source: waterMask, maxDistance: 10000})
  .rename('dist_water').clip(roi);

var dem = ee.Image('NASA/NASADEM_HGT/001')
  .select('elevation').clip(roi).rename('elevation');

var staticStack = impervious.addBands([distWater, dem, ndviStd]);

// Add static + NDVI_std to every composite
var monthlyFull = monthlyWithIndices.map(function(img) {
  return img.addBands(staticStack);
});

// ── STEP 8 · UHI computation (FIX: use 'LST' band name) ──────────
function computeUHI(image) {
  var lst  = image.select('LST');   // ← correct: 'LST' not 'ST_B10'
  var ndvi = image.select('NDVI');
  var ndbi = image.select('NDBI');

  var naturalClasses = worldCover.eq(10)
    .or(worldCover.eq(20))
    .or(worldCover.eq(30));

  var ruralMask = naturalClasses
    .and(ndvi.gt(0.3))
    .and(ndbi.lt(0));

  var ruralLST  = lst.updateMask(ruralMask);
  var stats     = ruralLST.reduceRegion({
    reducer:   ee.Reducer.mean().combine(ee.Reducer.count(), null, true),
    geometry:  roi,
    scale:     30,
    maxPixels: 1e9
  });

  var meanRural  = ee.Number(stats.get('LST_mean'));
  var ruralCount = ee.Number(stats.get('LST_count'));

  // FIX: guard against null meanRural (empty rural mask months)
  meanRural = ee.Algorithms.If(
    meanRural, meanRural, ee.Number(0)
  );

  var uhi = lst.subtract(ee.Number(meanRural)).rename('UHI');

  return image.addBands(uhi)
    .set({mean_rural_lst: meanRural, rural_px_count: ruralCount});
}

var monthlyFull = monthlyFull.map(computeUHI);

// ── Additional filter: remove months where rural px count = 0 ────
var monthlyFull = monthlyFull.filter(
  ee.Filter.gt('rural_px_count', 200)
);

// ── STEP 9 · Print QC (run this FIRST before sampling) ───────────
print('Final valid months:', monthlyFull.size());
print('Valid month numbers:', monthlyFull.aggregate_array('month'));

print('Rural px count per month:', 
  monthlyFull.aggregate_array('rural_px_count'));
print('Mean rural LST per month:',
  monthlyFull.aggregate_array('mean_rural_lst'));

// ════════════════════════════════════════════════════════════════
// STEP 10 · K-MEANS CLUSTERING
// ════════════════════════════════════════════════════════════════

var ndviMean     = monthlyFull.select('NDVI').mean().rename('NDVI_mean');
var ndbiMean     = monthlyFull.select('NDBI').mean().rename('NDBI_mean');
var clusterInput = ndviMean.addBands(ndbiMean);

var training = clusterInput.sample({
  region:    roi,
  scale:     60,
  numPixels: 2000,
  seed:      42
});

var clusterer  = ee.Clusterer.wekaKMeans(6).train(training);
var clusterMap = clusterInput.cluster(clusterer).rename('cluster');

Map.addLayer(clusterMap.randomVisualizer(), {}, 'Land Surface Clusters');
print('Cluster map ready ✓');

// ════════════════════════════════════════════════════════════════
// STEP 11 · STRATIFIED SAMPLING + CSV EXPORT
// ════════════════════════════════════════════════════════════════

var bandList = [
  'NDVI', 'NDBI', 'MNDWI', 'NDBI_focal', 'NDVI_std',
  'imperv_frac', 'dist_water', 'elevation', 'LST', 'UHI'
];

var allSamples = monthlyFull.map(function(img) {
  var m       = img.get('month');
  var imgFull = img.addBands(clusterMap);

  var pts = imgFull
    .select(bandList.concat(['cluster']))
    .stratifiedSample({
      numPoints:  400,
      classBand:  'cluster',
      region:     roi,
      scale:      30,
      seed:       42,
      geometries: true
    });

  return pts.map(function(f) {
    // ── Explicitly extract lon/lat as properties ──
    var coords = f.geometry().coordinates();
    return f.set({
      month: m,
      year:  2024,
      lon:   coords.get(0),   // longitude
      lat:   coords.get(1)    // latitude
    });
  });
}).flatten();

Export.table.toDrive({
  collection:  allSamples,
  description: 'UHI_Makassar_samples_2024',
  folder:      'GEE_UHI_Makassar',
  fileFormat:  'CSV'
});

// ════════════════════════════════════════════════════════════════
// STEP 12 · MONTHLY RASTER EXPORT
// ════════════════════════════════════════════════════════════════

// Valid months explicitly listed — no .getInfo() to avoid timeout
var validMonths = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12];

validMonths.forEach(function(m) {
  var img = ee.Image(
    monthlyFull.filter(ee.Filter.eq('month', m)).first()
  );
  Export.image.toDrive({
    image: img.select([
      'SR_B3',  // band index 0 → Green
      'SR_B6',  // band index 1 → SWIR1
      'LST',    // band index 2
      'UHI',    // band index 3
      'NDVI',   // band index 4
      'NDBI'    // band index 5
    ]).toFloat(),
    description: 'UHI_Makassar_month_' + m + '_v2',
    folder:      'GEE_UHI_Makassar',
    scale:       30,
    region:      roi,
    crs:         'EPSG:32750',
    maxPixels:   1e9
  });
});

// ── Export static layers as a single multi-band raster ────────────
var staticExport = ndviStd
  .addBands(impervious)
  .addBands(distWater)
  .addBands(dem)
  .rename(['NDVI_std', 'imperv_frac', 'dist_water', 'elevation']);

Export.image.toDrive({
  image:       staticExport.toFloat(),
  description: 'UHI_Makassar_static_features',
  folder:      'GEE_UHI_Makassar',
  scale:       30,
  region:      roi,
  crs:         'EPSG:32750',
  maxPixels:   1e9
});
print('All export tasks submitted — go to Tasks tab ✓');