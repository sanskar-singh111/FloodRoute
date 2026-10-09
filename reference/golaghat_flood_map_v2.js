// FloodRoute (ORBITRON 2026, PS 17): flood map for Golaghat, Assam (version 2)
// Method: UN-SPIDER Recommended Practice, Sentinel-1 change detection in Google Earth Engine
// Changes from version 1: map labels show the real image dates, flood colour is cyan
// so it stands out on grey radar, and tips below for getting a clearer result.
// How to use: select all in the Code Editor, paste this over it, click Run.

// ---------------- 1. Settings you can change ----------------
var STATE = 'Assam';
var DISTRICT = 'Golaghat';

// Earth Engine never includes the END date: '2026-08-16' means up to 15 August.
// Tip 1: after the first run, look at "After image dates" in the Console and set the
//        after window to the single flood-peak date, e.g. '2026-08-08' to '2026-08-09'.
// Tip 2: if the cyan is still faint, the July baseline was probably already wet.
//        Try a pre-monsoon before window, e.g. '2026-05-01' to '2026-05-21'.
var BEFORE_START = '2026-07-15';
var BEFORE_END = '2026-07-31';
var AFTER_START = '2026-08-06';
var AFTER_END = '2026-08-16';

var POLARIZATION = 'VH';     // UN-SPIDER's suggested choice for flood mapping
var THRESHOLD = 1.25;        // UN-SPIDER default; raise to 1.3 or 1.4 if you see too much false flooding
var FLOOD_COLOUR = '00FFFF'; // cyan

// ---------------- 2. Study area: the district boundary ----------------
var districts = ee.FeatureCollection('FAO/GAUL/2025/level2')
  .filter(ee.Filter.eq('GAUL1_NAME', STATE))
  .filter(ee.Filter.eq('GAUL2_NAME', DISTRICT));
// Used only if the district name is not found: a box around the Golaghat plains
var fallbackBox = ee.Geometry.Rectangle([93.4, 26.3, 94.2, 26.8]);
var found = districts.size().gt(0);
var aoi = ee.Geometry(ee.Algorithms.If(found, districts.geometry(), fallbackBox));
print('District boundary found (1 = yes, 0 = using the fallback box):', found);

// ---------------- 3. Sentinel-1 radar images ----------------
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', POLARIZATION))
  .filter(ee.Filter.eq('resolution_meters', 10))
  .filterBounds(aoi)
  .select(POLARIZATION);

// Before and after must come from the same orbit direction.
// Use DESCENDING if it has images in both windows, otherwise ASCENDING.
function countImages(pass, start, end) {
  return s1.filter(ee.Filter.eq('orbitProperties_pass', pass)).filterDate(start, end).size();
}
var descBefore = countImages('DESCENDING', BEFORE_START, BEFORE_END);
var descAfter = countImages('DESCENDING', AFTER_START, AFTER_END);
var ascBefore = countImages('ASCENDING', BEFORE_START, BEFORE_END);
var ascAfter = countImages('ASCENDING', AFTER_START, AFTER_END);
print('DESCENDING images (before, after):', descBefore, descAfter);
print('ASCENDING images (before, after):', ascBefore, ascAfter);

var useDescending = descBefore.gt(0).and(descAfter.gt(0));
var PASS = ee.String(ee.Algorithms.If(useDescending, 'DESCENDING', 'ASCENDING'));
print('Orbit direction used:', PASS);

var s1Pass = s1.filter(ee.Filter.eq('orbitProperties_pass', PASS));
var beforeImages = s1Pass.filterDate(BEFORE_START, BEFORE_END);
var afterImages = s1Pass.filterDate(AFTER_START, AFTER_END);

function imageDates(collection) {
  return collection.aggregate_array('system:time_start').map(function (t) {
    return ee.Date(t).format('YYYY-MM-dd');
  });
}
print('Before image dates (put these on your slide):', imageDates(beforeImages));
print('After image dates (put these on your slide):', imageDates(afterImages));

// ---------------- 4. Flood extent: UN-SPIDER change detection ----------------
var before = beforeImages.mosaic().clip(aoi);
var after = afterImages.mosaic().clip(aoi);

// Smooth radar speckle with a 50 m circle
var beforeSmooth = before.focal_mean(50, 'circle', 'meters');
var afterSmooth = after.focal_mean(50, 'circle', 'meters');

// After divided by before. Above the threshold = the ground got much darker = likely new water.
var ratio = afterSmooth.divide(beforeSmooth);
var flood = ratio.gt(THRESHOLD);

// Remove permanent water (water present 10 or more months a year)
var seasonality = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
flood = flood.where(seasonality.gte(10), 0);
flood = flood.updateMask(flood);

// Remove small noisy patches (fewer than 8 connected pixels)
flood = flood.updateMask(flood.connectedPixelCount().gte(8));

// Remove slopes steeper than 5 degrees, where radar shadow can look like water
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
flood = flood.updateMask(slope.lt(5));

// ---------------- 5. Area of new flood water ----------------
// Counted at 30 m so it finishes quickly; treat it as an estimate.
var floodHectares = flood.multiply(ee.Image.pixelArea()).reduceRegion({
  reducer: ee.Reducer.sum(),
  geometry: aoi,
  scale: 30,
  maxPixels: 1e10,
  bestEffort: true,
  tileScale: 4
}).getNumber(POLARIZATION).divide(10000).round();
print('New flood water detected (hectares, estimate):', floodHectares);

// ---------------- 6. Two linked maps: before (left), after + flood (right) ----------------
var radarVis = {min: -25, max: 0};
var labelStyle = {position: 'top-left', fontWeight: 'bold', fontSize: '16px'};
var outline = ee.Image().byte().paint({
  featureCollection: ee.FeatureCollection([ee.Feature(aoi)]),
  color: 1,
  width: 2
});
var builtUp = ee.ImageCollection('ESA/WorldCover/v200').first().eq(50).selfMask().clip(aoi);

var leftMap = ui.Map();
var rightMap = ui.Map();
leftMap.setOptions('HYBRID');
rightMap.setOptions('HYBRID');

leftMap.addLayer(beforeSmooth, radarVis, 'Before flood (radar)');
leftMap.addLayer(outline, {palette: ['FFD400']}, 'District boundary');
var leftLabel = ui.Label('BEFORE  (loading image dates)', labelStyle);
leftMap.add(leftLabel);

rightMap.addLayer(afterSmooth, radarVis, 'After flood (radar)');
rightMap.addLayer(flood, {palette: [FLOOD_COLOUR]}, 'New flood water');
rightMap.addLayer(builtUp, {palette: ['FF8C00']}, 'Built-up areas (low confidence)', false);
rightMap.addLayer(outline, {palette: ['FFD400']}, 'District boundary');
var rightLabel = ui.Label('AFTER  (loading image dates)', labelStyle);
rightMap.add(rightLabel);

// Put the real Sentinel-1 image dates on the labels once they are known
imageDates(beforeImages).evaluate(function (d) {
  leftLabel.setValue('BEFORE  Sentinel-1, ' + d.join(', '));
});
imageDates(afterImages).evaluate(function (d) {
  rightLabel.setValue('AFTER  Sentinel-1, ' + d.join(', ') + '   Cyan = new flood water');
});

var linker = ui.Map.Linker([leftMap, rightMap]);
var splitPanel = ui.SplitPanel({
  firstPanel: leftMap,
  secondPanel: rightMap,
  orientation: 'horizontal',
  wipe: false,
  style: {stretch: 'both'}
});
ui.root.widgets().reset([splitPanel]);
leftMap.centerObject(aoi, 10);

// ---------------- 7. Later: export the flood layer for the road checks ----------------
// Remove the two slashes at the start of the next line, Run, then click Run in the Tasks tab.
// Export.image.toDrive({image: flood.toByte(), description: 'golaghat_flood_aug2026', region: aoi, scale: 10, maxPixels: 1e10});
