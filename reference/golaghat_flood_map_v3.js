// FloodRoute (ORBITRON 2026, PS 17): flood map for Golaghat, Assam (version 3)
// Method: radar water threshold, plus UN-SPIDER Recommended Practice change detection,
// on Sentinel-1 in Google Earth Engine.
// Changes from version 2:
//  - After image fixed to the flood peak (10 Aug 2026, from your version 2 run)
//  - Before image comes from the SAME satellite track, latest date only, so the views match
//  - New blue layer: all surface water on each date (what a rescue team needs for roads)
//  - Cyan stays: water that is new since the before date
// How to use: select all in the Code Editor, paste this over it, click Run.

// ---------------- 1. Settings you can change ----------------
var STATE = 'Assam';
var DISTRICT = 'Golaghat';

// Earth Engine never includes the END date, so this after window holds only 10 August.
var BEFORE_START = '2026-07-15';
var BEFORE_END = '2026-07-31';
var AFTER_START = '2026-08-10';
var AFTER_END = '2026-08-11';

var POLARIZATION = 'VH';     // UN-SPIDER's suggested choice for flood mapping
var THRESHOLD = 1.25;        // UN-SPIDER default for "got much darker"
var WATER_DB = -22;          // darker than this = water. If blue spills onto grey land, try -23 or -24;
                             // if black patches are not blue, try -21 or -20.
var WATER_COLOUR = '2F6BFF'; // blue
var NEW_COLOUR = '00FFFF';   // cyan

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
var useDescending = descBefore.gt(0).and(descAfter.gt(0));
var PASS = ee.String(ee.Algorithms.If(useDescending, 'DESCENDING', 'ASCENDING'));
print('Orbit direction used:', PASS);

var s1Pass = s1.filter(ee.Filter.eq('orbitProperties_pass', PASS));
var afterImages = s1Pass.filterDate(AFTER_START, AFTER_END).sort('system:time_start');
print('After images found (should be 1 or more):', afterImages.size());

// Same satellite track (relative orbit) for before and after, so the viewing angle matches
var track = ee.Number(afterImages.first().get('relativeOrbitNumber_start'));
print('Satellite track (relative orbit) used:', track);
var beforeSameTrack = s1Pass.filterDate(BEFORE_START, BEFORE_END)
  .filter(ee.Filter.eq('relativeOrbitNumber_start', track));
print('Before images on the same track (should be 1 or more):', beforeSameTrack.size());

// Keep only the latest before date (its image slices), closest to the flood
var latestBefore = ee.Date(beforeSameTrack.aggregate_max('system:time_start'));
var beforeImages = beforeSameTrack.filterDate(latestBefore.advance(-1, 'day'), latestBefore.advance(1, 'day'));

function imageDates(collection) {
  return collection.aggregate_array('system:time_start').map(function (t) {
    return ee.Date(t).format('YYYY-MM-dd');
  }).distinct();
}
print('Before image date (put on your slide):', imageDates(beforeImages));
print('After image date (put on your slide):', imageDates(afterImages));

// ---------------- 4. Water layers ----------------
var before = beforeImages.mosaic().clip(aoi);
var after = afterImages.mosaic().clip(aoi);

// Smooth radar speckle with a 50 m circle
var beforeSmooth = before.focal_mean(50, 'circle', 'meters');
var afterSmooth = after.focal_mean(50, 'circle', 'meters');

// Clean-up used for every layer: drop permanent rivers (water 10 or more months a year),
// small noisy patches (fewer than 8 connected pixels) and slopes over 5 degrees (radar shadow)
var seasonality = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
function cleanUp(binary) {
  var w = binary.where(seasonality.gte(10), 0);
  w = w.updateMask(w);
  w = w.updateMask(w.connectedPixelCount().gte(8));
  return w.updateMask(slope.lt(5));
}

// All surface water on each date (includes fields with standing water)
var waterBefore = cleanUp(beforeSmooth.lt(WATER_DB));
var waterAfter = cleanUp(afterSmooth.lt(WATER_DB));

// UN-SPIDER change detection: after divided by before, above the threshold = got much darker
var newWater = cleanUp(afterSmooth.divide(beforeSmooth).gt(THRESHOLD));

// ---------------- 5. Areas (estimates, counted at 30 m so they finish quickly) ----------------
function hectares(img) {
  return img.multiply(ee.Image.pixelArea()).reduceRegion({
    reducer: ee.Reducer.sum(),
    geometry: aoi,
    scale: 30,
    maxPixels: 1e10,
    bestEffort: true,
    tileScale: 4
  }).getNumber(POLARIZATION).divide(10000).round();
}
print('Surface water on the before date (hectares, estimate):', hectares(waterBefore));
print('Surface water on the after date (hectares, estimate):', hectares(waterAfter));
print('New water since the before date (hectares, estimate):', hectares(newWater));

// ---------------- 6. Two linked maps: before (left), after (right) ----------------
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

leftMap.addLayer(beforeSmooth, radarVis, 'Before (radar)');
leftMap.addLayer(waterBefore, {palette: [WATER_COLOUR]}, 'Surface water, before');
leftMap.addLayer(outline, {palette: ['FFD400']}, 'District boundary');
var leftLabel = ui.Label('BEFORE  (loading image date)', labelStyle);
leftMap.add(leftLabel);

rightMap.addLayer(afterSmooth, radarVis, 'After (radar)');
rightMap.addLayer(waterAfter, {palette: [WATER_COLOUR]}, 'Surface water, after');
rightMap.addLayer(newWater, {palette: [NEW_COLOUR]}, 'New water since before');
rightMap.addLayer(builtUp, {palette: ['FF8C00']}, 'Built-up areas (low confidence)', false);
rightMap.addLayer(outline, {palette: ['FFD400']}, 'District boundary');
var rightLabel = ui.Label('AFTER  (loading image date)', labelStyle);
rightMap.add(rightLabel);

// Put the real Sentinel-1 image dates on the labels once they are known
imageDates(beforeImages).evaluate(function (d) {
  leftLabel.setValue('BEFORE  Sentinel-1, ' + d.join(', ') + '   Blue = surface water');
});
imageDates(afterImages).evaluate(function (d) {
  rightLabel.setValue('AFTER  Sentinel-1, ' + d.join(', ') + '   Blue = surface water, cyan = new');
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

// ---------------- 7. Later: export layers for the road checks ----------------
// Remove the two slashes at the start of a line, Run, then click Run in the Tasks tab.
// Export.image.toDrive({image: waterAfter.toByte(), description: 'golaghat_water_10aug2026', region: aoi, scale: 10, maxPixels: 1e10});
// Export.image.toDrive({image: newWater.toByte(), description: 'golaghat_newwater_10aug2026', region: aoi, scale: 10, maxPixels: 1e10});
