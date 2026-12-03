Second Homes in Cornwall: interactive atlas
===========================================

Open index.html in any modern web browser. Everything needed to run the atlas is in this folder:
the page, its data (embedded in the page and also in data/atlas.json) and the d3 charting library
(d3.min.js, v7.9.0, ISC licence). Fonts load from Google Fonts when online; offline, system fonts are used.

Contents
  index.html                     the atlas (self-contained)
  d3.min.js                      charting library
  img/                           street photos by Conan Millen
  data/atlas.json                all figures, model results and map boundaries used by the atlas
  scripts/build_atlas_data.py    script that computed data/atlas.json from Data_for_FA.sav

Sources
  Survey data: Millen and Cvitanovic, 2023 survey of Cornwall residents (n = 504).
  Postal district boundaries: missinglink/uk-postcode-polygons (open data derived from Ordnance Survey).
  Cornwall and neighbouring local authority boundaries: Office for National Statistics (via martinjc/UK-GeoJSON).
  House prices: HM Land Registry Price Paid Data, October 2023 (Open Government Licence v3.0).

The build script expects the SPSS file and the boundary files at the paths written at its top;
adjust them before re-running. Python packages: pyreadstat, pandas, numpy, statsmodels,
factor_analyzer, scipy, shapely.
