// FloodRoute (ORBITRON 2026, PS 17): road check for Golaghat, Assam (version 4)
// Builds on version 3 (same flood layers) and adds:
//  - Roads from the GRIP4 global roads dataset (Meijer et al. 2018, CC BY 4.0),
//    checked against surface water on 10 August 2026
//  - One clean full-screen map (no buttons) with a title and legend, for slide screenshots
//  - Road length in water, printed in the Console
// How to use: select all in the Code Editor, paste this over it, click Run.
// Zoom with the mouse wheel or a trackpad pinch; drag to move.

// ---------------- 1. Settings ----------------
var STATE = 'Assam';
var DISTRICT = 'Golaghat';

// Earth Engine never includes the END date, so the after window holds only 10 August.
var BEFORE_START = '2026-07-15';
var BEFORE_END = '2026-07-31';
var AFTER_START = '2026-08-10';
var AFTER_END = '2026-08-11';

var POLARIZATION = 'VH';
var THRESHOLD = 1.25;   // UN-SPIDER change-detection threshold
var WATER_DB = -22;     // darker than this = water (same as version 3)
var COUNT_SCALE = 20;   // metres per pixel for the road counts (20 keeps it fast)

var WATER_COLOUR = '2F6BFF';  // blue
var NEW_COLOUR = '00FFFF';    // cyan
var ROAD_COLOUR = 'F4F2EC';   // off-white
var BLOCKED_COLOUR = 'FF7A00'; // orange
var BOUNDARY_COLOUR = 'FFD400'; // yellow

// ---------------- 2. Study area ----------------
var districts = ee.FeatureCollection('FAO/GAUL/2025/level2')
  .filter(ee.Filter.eq('GAUL1_NAME', STATE))
  .filter(ee.Filter.eq('GAUL2_NAME', DISTRICT));
var fallbackBox = ee.Geometry.Rectangle([93.4, 26.3, 94.2, 26.8]);
var found = districts.size().gt(0);
var aoi = ee.Geometry(ee.Algorithms.If(found, districts.geometry(), fallbackBox));
print('District boundary found (1 = yes, 0 = using the fallback box):', found);

// ---------------- 3. Sentinel-1 images (same track for before and after) ----------------
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', POLARIZATION))
  .filter(ee.Filter.eq('resolution_meters', 10))
  .filterBounds(aoi)
  .select(POLARIZATION);

function countImages(pass, start, end) {
  return s1.filter(ee.Filter.eq('orbitProperties_pass', pass)).filterDate(start, end).size();
}
var useDescending = countImages('DESCENDING', BEFORE_START, BEFORE_END).gt(0)
  .and(countImages('DESCENDING', AFTER_START, AFTER_END).gt(0));
var PASS = ee.String(ee.Algorithms.If(useDescending, 'DESCENDING', 'ASCENDING'));

var s1Pass = s1.filter(ee.Filter.eq('orbitProperties_pass', PASS));
var afterImages = s1Pass.filterDate(AFTER_START, AFTER_END).sort('system:time_start');
var track = ee.Number(afterImages.first().get('relativeOrbitNumber_start'));
var beforeSameTrack = s1Pass.filterDate(BEFORE_START, BEFORE_END)
  .filter(ee.Filter.eq('relativeOrbitNumber_start', track));
var latestBefore = ee.Date(beforeSameTrack.aggregate_max('system:time_start'));
var beforeImages = beforeSameTrack.filterDate(latestBefore.advance(-1, 'day'), latestBefore.advance(1, 'day'));

function imageDates(collection) {
  return collection.aggregate_array('system:time_start').map(function (t) {
    return ee.Date(t).format('YYYY-MM-dd');
  }).distinct();
}
print('Satellite track used:', track);
print('Before image date:', imageDates(beforeImages));
print('After image date:', imageDates(afterImages));

// ---------------- 4. Water layers (same as version 3) ----------------
var beforeSmooth = beforeImages.mosaic().clip(aoi).focal_mean(50, 'circle', 'meters');
var afterSmooth = afterImages.mosaic().clip(aoi).focal_mean(50, 'circle', 'meters');

var seasonality = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('seasonality');
var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
function cleanUp(binary) {
  var w = binary.where(seasonality.gte(10), 0);
  w = w.updateMask(w);
  w = w.updateMask(w.connectedPixelCount().gte(8));
  return w.updateMask(slope.lt(5));
}
var waterAfter = cleanUp(afterSmooth.lt(WATER_DB));
var newWater = cleanUp(afterSmooth.divide(beforeSmooth).gt(THRESHOLD));

// ---------------- 5. Roads ----------------
// India should be in the GRIP4 'South-East-Asia' region (South and East Asia);
// the 'Middle-East-Central-Asia' region is a fallback in case it is not.
var roadsSEA = ee.FeatureCollection('projects/sat-io/open-datasets/GRIP4/South-East-Asia')
  .filterBounds(aoi);
var roadsMECA = ee.FeatureCollection('projects/sat-io/open-datasets/GRIP4/Middle-East-Central-Asia')
  .filterBounds(aoi);
var roads = ee.FeatureCollection(ee.Algorithms.If(roadsSEA.size().gt(0), roadsSEA, roadsMECA));
print('Road segments found in the district (GRIP4, should be more than 0):', roads.size());

// Total road length inside the district, in km
var aoiSimple = aoi.simplify(100);
var roadKm = ee.Number(roads.map(function (f) {
  return f.set('km', f.geometry().intersection(aoiSimple, ee.ErrorMargin(10)).length(10).divide(1000));
}).aggregate_sum('km'));

// Share of road length in water: draw roads as 1-pixel lines and count the pixels in water
var roadPx = ee.Image().byte().paint({featureCollection: roads, color: 1, width: 1})
  .rename('road').clip(aoi);
var roadInWaterPx = roadPx.updateMask(waterAfter.unmask(0));
var roadInNewWaterPx = roadPx.updateMask(newWater.unmask(0));

function countPixels(img) {
  return ee.Number(img.reduceRegion({
    reducer: ee.Reducer.count(),
    geometry: aoi,
    scale: COUNT_SCALE,
    maxPixels: 1e10,
    tileScale: 8
  }).get('road'));
}
var shareInWater = countPixels(roadInWaterPx).divide(countPixels(roadPx));
var shareInNewWater = countPixels(roadInNewWaterPx).divide(countPixels(roadPx));

function oneDecimal(n) { return ee.Number(n).multiply(10).round().divide(10); }
print('Road network checked (km):', roadKm.round());
print('Share of road length in surface water on 10 Aug (%):', oneDecimal(shareInWater.multiply(100)));
print('Road length in surface water on 10 Aug (km, estimate):', roadKm.multiply(shareInWater).round());
print('Share of road length in NEW water since the before date (%):', oneDecimal(shareInNewWater.multiply(100)));
print('Road length in NEW water since the before date (km, estimate):', roadKm.multiply(shareInNewWater).round());

// ---------------- 6. One clean full-screen map ----------------
var map = ui.Map();
map.setOptions('HYBRID');
map.setControlVisibility({
  layerList: false, zoomControl: false, scaleControl: true,
  mapTypeControl: false, fullscreenControl: false, drawingToolsControl: false
});

var roadsDrawn = ee.Image().byte().paint({featureCollection: roads, color: 1, width: 2}).clip(aoi);
var roadsInWaterDrawn = ee.Image().byte().paint({featureCollection: roads, color: 1, width: 4})
  .clip(aoi).updateMask(waterAfter.unmask(0));
var outline = ee.Image().byte().paint({
  featureCollection: ee.FeatureCollection([ee.Feature(aoi)]), color: 1, width: 2
});

map.addLayer(afterSmooth, {min: -25, max: 0}, 'After (radar)');
map.addLayer(waterAfter, {palette: [WATER_COLOUR]}, 'Surface water, after');
map.addLayer(newWater, {palette: [NEW_COLOUR]}, 'New water since before');
map.addLayer(roadsDrawn, {palette: [ROAD_COLOUR]}, 'Roads');
map.addLayer(roadsInWaterDrawn, {palette: [BLOCKED_COLOUR]}, 'Roads in water');
map.addLayer(outline, {palette: [BOUNDARY_COLOUR]}, 'District boundary');

var title = ui.Label('Golaghat, Assam  |  Sentinel-1 radar, 10 Aug 2026 vs 29 Jul 2026', {
  position: 'top-left', fontWeight: 'bold', fontSize: '16px', padding: '6px 10px'
});
map.add(title);
imageDates(afterImages).evaluate(function (a) {
  imageDates(beforeImages).evaluate(function (b) {
    title.setValue('Golaghat, Assam  |  Sentinel-1 radar, ' + a.join(', ') + ' vs ' + b.join(', '));
  });
});

function legendRow(colour, text, thin) {
  var swatch = ui.Label('', {
    backgroundColor: '#' + colour,
    padding: thin ? '3px 14px' : '8px 14px',
    margin: thin ? '9px 8px 9px 0' : '4px 8px 4px 0',
    border: '1px solid #555555'
  });
  return ui.Panel([swatch, ui.Label(text, {fontSize: '14px', margin: '4px 0'})],
    ui.Panel.Layout.flow('horizontal'));
}
var legend = ui.Panel({
  widgets: [
    legendRow(WATER_COLOUR, 'Surface water on 10 Aug', false),
    legendRow(NEW_COLOUR, 'New water since 29 Jul', false),
    legendRow(BLOCKED_COLOUR, 'Road in water (likely blocked)', true),
    legendRow(ROAD_COLOUR, 'Road (GRIP4)', true),
    legendRow(BOUNDARY_COLOUR, 'District boundary', true)
  ],
  style: {position: 'bottom-left', padding: '6px 10px'}
});
map.add(legend);

ui.root.widgets().reset([map]);
map.centerObject(aoi, 10);

// ---------------- 7. Later: exports for the prototype ----------------
// Remove the two slashes at the start of a line, Run, then click Run in the Tasks tab.
// Export.image.toDrive({image: waterAfter.toByte(), description: 'golaghat_water_10aug2026', region: aoi, scale: 10, maxPixels: 1e10});
// Export.table.toDrive({collection: roads, description: 'golaghat_roads_grip4', fileFormat: 'GeoJSON'});
