"""Project configuration: folders, scene catalogue (A-D), pairs, area of interest and analysis zones.

Everything is relative to the ``InSAR/`` folder, so the project runs unchanged on Linux, macOS and
Windows. Edit this file (not the modules) to change the processing extent or the reference zone.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from shapely.geometry import box

# ------------------------------------------------------------------------------------------------
# Folders
# ------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]          # .../InSAR
DATA = ROOT / "data"                                 # raw Sentinel-1 SAFE .zip products and the AOI shapefile
PROCESO = ROOT / "proceso"                           # every generated product
IMAGES_DIR = PROCESO / "images"                      # per-image products shared by several pairs (split + orbit)
PAIRS_DIR = PROCESO / "pairs"                        # one sub-folder per interferometric pair
FIGURES = PROCESO / "figures"
LITERATURE = PROCESO / "literature"                  # cached external validation data (USGS, NASA NISAR, ...)
AOI_SHP = DATA / "area_interes_grupo4.shp"

for _d in (DATA, PROCESO, IMAGES_DIR, PAIRS_DIR, FIGURES, LITERATURE):
    _d.mkdir(parents=True, exist_ok=True)

SAVE_FIGURES = os.environ.get("INSAR_SAVE_FIGURES", "1") == "1"   # write .png copies of figures to FIGURES


# ------------------------------------------------------------------------------------------------
# Acquisitions: relative orbit 33, ascending, IW SLC, dual polarisation (VV+VH)
# ------------------------------------------------------------------------------------------------
TRACK = {"relative_orbit": 33, "pass": "ASCENDING", "mode": "IW", "product_type": "SLC", "polarisation": "DV"}

@dataclass(frozen=True)
class Scene:
    label: str
    role: str
    product_id: str | None   # None until the scene has been identified (images A and D)

    @property
    def path(self) -> Path | None:
        return DATA / f"{self.product_id}.zip" if self.product_id else None

    @property
    def available(self) -> bool:
        return self.path is not None and self.path.is_file()


SCENES: dict[str, Scene] = {
    "A": Scene("A", "pre-event (previous acquisition on track 33)", os.environ.get("INSAR_SCENE_A") or None),
    "B": Scene("B", "pre-event", "S1A_IW_SLC__1SDV_20260618T224250_20260618T224320_065030_083236_48BF"),
    "C": Scene("C", "post-event", "S1D_IW_SLC__1SDV_20260625T224209_20260625T224239_003399_005FB5_8B0A"),
    "D": Scene("D", "post-event (next acquisition on track 33)", os.environ.get("INSAR_SCENE_D") or None),
}


def resolve_scene(label: str) -> Scene:
    """Scene for ``label``; images A and D are looked up in ``data/`` (or ``proceso/scenes.json``) once downloaded."""
    import json
    s = SCENES[label]
    if s.product_id:
        return s
    registry = PROCESO / "scenes.json"            # written by src/download_s1.py
    if registry.is_file():
        pid = json.loads(registry.read_text()).get(label)
        if pid:
            return Scene(label, s.role, pid)
    return s


@dataclass(frozen=True)
class Pair:
    name: str
    reference: str
    secondary: str
    kind: str
    description: str

    @property
    def folder(self) -> Path:
        return PAIRS_DIR / self.name


PAIRS: dict[str, Pair] = {
    "BC": Pair("BC", "B", "C", "coseismic", "Coseismic, shortest interval spanning the 24 June 2026 doublet"),
    "AD": Pair("AD", "A", "D", "coseismic", "Extended coseismic: longer interval, same event"),
    "AB": Pair("AB", "A", "B", "null (pre-seismic)", "Pre-seismic null pair: atmosphere + decorrelation noise floor"),
    "CD": Pair("CD", "C", "D", "null (post-seismic)", "Post-seismic pair: noise floor or early afterslip"),
}


# ------------------------------------------------------------------------------------------------
# Processing extent and parameters
# ------------------------------------------------------------------------------------------------
# The full frame (10.0-12.2 N) is mostly Caribbean Sea north of ~10.9 N, which decorrelates completely.
# The processing region keeps every burst (all three sub-swaths) that covers the onshore coastal belt
# crossed by the San Sebastian - Moron fault system, from Yaracuy to Caracas/La Guaira.
PROCESSING_REGION = box(-68.90, 10.00, -66.20, 10.68)   # lon_min, lat_min, lon_max, lat_max (WGS84)
POLARISATION = "VV"
DEM = "SRTM 1Sec HGT"
MULTILOOK = {"nRgLooks": 8, "nAzLooks": 2}             # ~30 m x 28 m ground pixels (same as the reference products)
COHERENCE_WINDOW = {"cohWinRg": 10, "cohWinAz": 3}
GOLDSTEIN = {"alpha": 1.0, "FFTSizeString": 64, "windowSizeString": 3, "useCoherenceMask": "false"}
PIXEL_SPACING_M = 30.0
SNAPHU = {"statCostMode": "DEFO", "initMethod": "MCF", "numberOfTileRows": 1, "numberOfTileCols": 1,
          "numberOfProcessors": 1, "rowOverlap": 300, "colOverlap": 300, "tileCostThreshold": 500}
COHERENCE_THRESHOLD = 0.4


# ------------------------------------------------------------------------------------------------
# Event, places and zones
# ------------------------------------------------------------------------------------------------
EVENT = {
    "name": "24 June 2026 Venezuela earthquake doublet (Mw 7.2 + Mw 7.5)",
    "date": "2026-06-24",
    "fault": "San Sebastian - Moron right-lateral strike-slip fault system",
}

# Official USGS ComCat event ids (reviewed origins; the coordinates are always read from ComCat, see
# ``validation.usgs_events``). The early automatic location below is kept only to label superseded markers, e.g. on
# the NASA Earth Observatory map; it is never used as an epicentre in this analysis.
USGS_EVENT_IDS = {"foreshock": "us6000t7zc", "mainshock": "us6000t7zp"}
EARLY_AUTOMATIC_MAINSHOCK = {"lat": 10.4351, "lon": -68.4716, "note": "early automatic location (superseded)"}

# Earthquake markers on every map (read by ``plotting.decorate``; the notebook sets it in its first cell):
# * True  -> draw ONLY the two earthquake positions shown on the NASA Earth Observatory map ("Mainshock 7.5" and
#            "Foreshock 7.2" bullseyes), labelled as NASA-map positions. The reviewed USGS epicentres, the M5.0
#            aftershock and superseded markers are not drawn.
# * False -> draw the reviewed USGS ComCat epicentres (plus superseded markers where a figure asks for them).
USE_NASA_MAP_EPICENTERS = True

# Approximate positions of the two bullseyes on the NASA EO map (not instrumental epicentres). The mainshock marker is
# the superseded early automatic location. The foreshock position keeps the bullseye spacing measured on the map
# image (12.7 km S and 6.1 km W of the mainshock marker; georeferenced on the San Felipe, Morón, Valencia and Maracay
# town squares). The map's own drawing accuracy is ~5-10 km.
NASA_MAP_EPICENTERS = {
    "nasa_map_mainshock": {"Label": "Mw 7.5 (NASA map position)", "Magnitude": 7.5, "lat": 10.4351, "lon": -68.4716},
    "nasa_map_foreshock": {"Label": "Mw 7.2 (NASA map position)", "Magnitude": 7.2, "lat": 10.35, "lon": -68.52},
}

# Display labels (lon, lat). Approximate town centres.
PLACES = {
    "Catia La Mar": (-67.030, 10.600),
    "Maiquetia airport": (-66.991, 10.603),
    "La Guaira": (-66.933, 10.601),
    "Caracas": (-66.903, 10.491),
    "Los Teques": (-67.040, 10.344),
    "Maracay": (-67.596, 10.247),
    "Valencia": (-68.008, 10.162),
    "Puerto Cabello": (-68.012, 10.473),
    "Moron": (-68.200, 10.488),
    "Tucacas": (-68.320, 10.790),
    "Choroni": (-67.607, 10.494),
}

# Label offsets (points) for crowded places on maps
LABEL_OFFSETS = {"Catia La Mar": (-62, 5), "Maiquetia airport": (-28, -13), "La Guaira": (4, 5)}

# Analysis zones: (lat_min, lat_max, lon_min, lon_max)
# The group AOI (Catia La Mar - Maiquetia - La Guaira) straddles the onshore end of the Mw 7.5 rupture, so it is split
# into three zones that are always reported separately: Catia La Mar (west, where the rupture comes onshore),
# the Maiquetia airport platform, and La Guaira (Maiquetia town to La Guaira port, east).
AOI_ZONES = ("Catia La Mar", "Maiquetia airport", "La Guaira")
ZONES = {
    "Catia La Mar": (10.575, 10.620, -67.090, -67.005),
    "Maiquetia airport": (10.585, 10.615, -67.005, -66.965),
    "La Guaira": (10.575, 10.620, -66.965, -66.890),
    "Caracas valley": (10.460, 10.520, -66.960, -66.820),
    "Los Teques - Altos Mirandinos": (10.320, 10.380, -67.080, -66.990),
    "Maracay - Lake Valencia (south)": (10.200, 10.290, -67.650, -67.450),
    "Valencia": (10.120, 10.220, -68.080, -67.930),
    "Puerto Cabello - Moron coast": (10.440, 10.510, -68.250, -67.950),
    "Coastal range west (Henri Pittier)": (10.380, 10.480, -67.800, -67.500),
}

# Far-field reference: Valencia and the Lake Valencia basin, ~50 km south of the coastal fault zone.
# Urban areas keep high coherence over 7 days; the median of reliable pixels here is defined as 0 cm.
REFERENCE_ZONE = ("Valencia", ZONES["Valencia"])

# Transects (lon, lat) start -> end. N-S profiles cross the coastal fault; the E-W profile follows the coast.
TRANSECTS = {
    "T1 N-S across Catia La Mar / airport": ((-67.02, 10.30), (-67.02, 10.66)),
    "T2 N-S across La Guaira / Caracas": ((-66.92, 10.36), (-66.92, 10.66)),
    "T3 E-W along the coastal range": ((-68.30, 10.43), (-66.40, 10.53)),
}

# Ascending Sentinel-1 is right-looking; NISAR is left-looking (needed to project 3-D motion to LOS).
LOOK_SIDE = {"Sentinel-1": "right", "NISAR": "left"}
