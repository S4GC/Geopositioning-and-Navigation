"""InSAR processing and validation toolkit for the 24 June 2026 Venezuela earthquake doublet.

Modules
-------
config      Paths, scene catalogue (images A-D), interferometric pairs, AOI and analysis zones.
tools       Cross-platform discovery of ESA SNAP ``gpt`` and ``snaphu``.
metadata    Parsing of ``manifest.safe``, burst footprints and SNAP (BEAM-DIMAP) metadata.
snap        Thin wrapper around ``gpt`` and the TOPS-InSAR processing chain.
unwrap      SNAPHU export / execution / import and the re-wrapping consistency check.
raster      ENVI (.img/.hdr) band reading, geographic grids and GeoTIFF export.
analysis    Reference calibration, zonal statistics, elevation regression, transects, pair comparison.
plotting    Presentation-grade map and chart helpers.
validation  Comparison against literature values, NASA NISAR ImageServer and GNSS (CCS1).
download_s1 Search and download of Sentinel-1 SLC products (CDSE OData, optional ASF).
"""
