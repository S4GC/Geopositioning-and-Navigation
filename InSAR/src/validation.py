"""External validation of the Sentinel-1 B-C result against literature, agency products and GNSS.

Sources (queried programmatically where a public API exists, cached under ``proceso/literature/``):

* USGS ComCat FDSN event service: final epicentres and magnitudes of the 24 June 2026 doublet.
* NASA Earthdata GIS ImageServer (web map item 9244f7b07fa64d45ae7cb66c34d1696a): NISAR L-band LOS
  displacement rasters (ascending A162 13-25 Jun, ascending A61 18-30 Jun, descending D54 17-29 Jun).
* Published values (ESA, NASA Earth Observatory, IAG Geodesy News / SIGGMA preprint) transcribed below,
  with the GNSS coseismic offsets at Caracas (CCS1, INTU).

The ResearchGate publication could not be retrieved automatically (HTTP 403); it is listed for reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as cfg
from .analysis import PairResult, compare_fields, enu_to_los, los_unit_vector
from .raster import read_geotiff

USGS_FDSN = "https://earthquake.usgs.gov/fdsnws/event/1/query"
NISAR_IMAGESERVER = ("https://gis.earthdata.nasa.gov/portal/rest/services/DISASTERS_202606_EARTHQUAKE_VENEZUELA/"
                     "202611_nisar_LOSDisplacement/ImageServer")
PORTAL_ITEM = "https://gis.earthdata.nasa.gov/portal/sharing/rest/content/items/9244f7b07fa64d45ae7cb66c34d1696a"

SOURCES = {
    "ESA": "https://www.esa.int/media/sentinel-1-shows-ground-displacement-after-venezuela-earthquakes",
    "NASA EO": "https://science.nasa.gov/earth/earth-observatory/where-venezuelas-earthquakes-shifted-the-ground/",
    "IAG Geodesy News": "https://geodesy.science/2026/geodesy-in-action-gnss-and-insar-reveal-coseismic-deformation-in-venezuela/",
    "SIGGMA preprint": "https://siggma.xyz/preliminary-gnssdinsar-evidence-of-coseismic-deformation-in-caracas-la-guaira-associated-with-the-june-24-2026-earthquakes/",
    "ResearchGate": "https://www.researchgate.net/publication/408537549_Sentinel-1_InSAR_Observations_of_the_2026_Venezuela_M72_and_M75_Earthquakes",
    "NASA GIS web map": "https://gis.earthdata.nasa.gov/portal/home/item.html?id=9244f7b07fa64d45ae7cb66c34d1696a",
}

# Published observations (verbatim numbers; sign conventions as stated by each source).
LITERATURE = [
    {"Source": "ESA", "Sensor / data": "Sentinel-1, 18-25 Jun 2026", "Quantity": "LOS displacement order of magnitude",
     "Reported value": "≈ 30 cm", "Note": "preliminary; no sign or location given"},
    {"Source": "NASA EO", "Sensor / data": "NISAR (13/18 Jun - 25/30 Jun)", "Quantity": "Peak horizontal displacement",
     "Reported value": "up to 60 cm westward", "Note": "just south of the airport section; mostly horizontal; rupture near Moron -> offshore -> onshore near the airport"},
    {"Source": "SIGGMA / IAG", "Sensor / data": "Sentinel-1 HyP3 ascending 18-25 Jun", "Quantity": "LOS displacement",
     "Reported value": "≈ −0.51 m La Guaira; ≈ −0.43 m Yaracuy-Falcon-Carabobo", "Note": "HyP3 convention as quoted: negative = away from sensor"},
    {"Source": "SIGGMA / IAG", "Sensor / data": "Sentinel-1 HyP3 descending 18-25 Jun", "Quantity": "LOS displacement",
     "Reported value": "≈ −0.23 m La Guaira and Miranda", "Note": "same convention"},
    {"Source": "SIGGMA / IAG", "Sensor / data": "GNSS CCS1 (Caracas), PPP 21-23 vs 25-27 Jun", "Quantity": "Coseismic offset dE / dN / dU",
     "Reported value": "−0.463 / −0.007 / +0.030 m", "Note": "ITRF2020 epoch 2026.5; dominant displacement of the network"},
    {"Source": "SIGGMA", "Sensor / data": "GNSS INTU (Caracas, DIGA-UCV)", "Quantity": "Coseismic offset dE / dN / dU",
     "Reported value": "−0.446 / +0.062 / +0.006 m", "Note": "independent station in Caracas"},
    {"Source": "SIGGMA / IAG", "Sensor / data": "GNSS + DInSAR (asc + desc)", "Quantity": "3-D displacement, Caracas-La Guaira",
     "Reported value": "dE −0.475, dN −0.008, dU +0.043 m", "Note": "≈ 0.48 m westward and 0.03-0.05 m uplift over 20 sites"},
    {"Source": "NASA GIS web map", "Sensor / data": "NISAR GUNW, 80 m", "Quantity": "LOS displacement layers",
     "Reported value": "stretch −40 to +40 cm; raster range −47.6 to +55.4 cm", "Note": "relative, not calibrated, deramped, not validated"},
    {"Source": "ResearchGate", "Sensor / data": "Sentinel-1", "Quantity": "(not retrievable: HTTP 403)", "Reported value": "-", "Note": "listed for reference"},
]

# GNSS coseismic offsets (m). Station coordinates are not published in the sources: both stations are in
# Caracas, so the Caracas valley centre is used with a sampling radius covering the city (documented limit).
GNSS = {
    "CCS1": {"dE": -0.463, "dN": -0.007, "dU": 0.030, "lon": -66.903, "lat": 10.491, "radius_km": 3.0,
             "location": "Caracas (exact coordinates not published; city centre used)"},
    "INTU": {"dE": -0.446, "dN": 0.062, "dU": 0.006, "lon": -66.890, "lat": 10.491, "radius_km": 3.0,
             "location": "Caracas, DIGA-UCV (approximate: UCV campus)"},
}

NISAR_LAYERS = {
    "A162 asc 13-25 Jun": {"id": 1, "look": "left", "pass": "ascending"},
    "A61 asc 18-30 Jun": {"id": 2, "look": "left", "pass": "ascending"},
    "D54 desc 17-29 Jun": {"id": 3, "look": "left", "pass": "descending"},
}
NISAR_INCIDENCE_DEG = 40.0   # "about 40 degrees from straight down" (NASA EO); NISAR swath spans ~33-47°


def literature_table() -> pd.DataFrame:
    return pd.DataFrame(LITERATURE).set_index("Source")


# ------------------------------------------------------------------------------------------------
# USGS events
# ------------------------------------------------------------------------------------------------
def usgs_events(min_mag: float = 5.0, refresh: bool = False) -> pd.DataFrame:
    cache = cfg.LITERATURE / "usgs_events_20260624.json"
    if refresh or not cache.is_file():
        r = requests.get(USGS_FDSN, params={"format": "geojson", "starttime": "2026-06-24", "endtime": "2026-06-26",
                                            "minmagnitude": min_mag, "minlatitude": 9, "maxlatitude": 12.5,
                                            "minlongitude": -70, "maxlongitude": -65}, timeout=60)
        r.raise_for_status()
        cache.write_text(r.text)
    feats = json.loads(cache.read_text())["features"]
    rows = [{"Event": f["id"], "Magnitude": f["properties"]["mag"], "Type": f["properties"]["magType"],
             "Time (UTC)": pd.to_datetime(f["properties"]["time"], unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
             "Place": f["properties"]["place"], "lon": f["geometry"]["coordinates"][0], "lat": f["geometry"]["coordinates"][1],
             "Depth (km)": f["geometry"]["coordinates"][2]} for f in feats]
    return pd.DataFrame(rows).sort_values("Time (UTC)").set_index("Event")


# ------------------------------------------------------------------------------------------------
# NASA NISAR rasters
# ------------------------------------------------------------------------------------------------
def portal_metadata(refresh: bool = False) -> dict:
    cache = cfg.LITERATURE / "nasa_portal_item.json"
    if refresh or not cache.is_file():
        item = requests.get(PORTAL_ITEM, params={"f": "json"}, timeout=60).json()
        data = requests.get(PORTAL_ITEM + "/data", params={"f": "json"}, timeout=60).json()
        cache.write_text(json.dumps({"item": item, "webmap": data}, indent=1))
    return json.loads(cache.read_text())


def fetch_nisar(layer: str, bbox=(-68.90, 10.00, -66.20, 10.95), pixel_deg: float = 0.00072, refresh: bool = False) -> Path:
    """Download (once) a NISAR LOS raster (cm) over ``bbox`` as a GeoTIFF in EPSG:4326."""
    lid = NISAR_LAYERS[layer]["id"]
    out = cfg.LITERATURE / f"nisar_{lid}_{'_'.join(f'{v:.2f}' for v in bbox)}.tif"
    if out.is_file() and not refresh:
        return out
    w = min(int((bbox[2] - bbox[0]) / pixel_deg), 15000)
    h = min(int((bbox[3] - bbox[1]) / pixel_deg), 4100)
    params = {"bbox": ",".join(map(str, bbox)), "bboxSR": 4326, "imageSR": 4326, "size": f"{w},{h}", "format": "tiff",
              "pixelType": "F32", "noData": -9999, "interpolation": "RSP_NearestNeighbor",
              "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicLockRaster", "lockRasterIds": [lid]}), "f": "image"}
    r = requests.get(NISAR_IMAGESERVER + "/exportImage", params=params, timeout=300)
    r.raise_for_status()
    if not r.content.startswith((b"II*", b"MM\x00*")):
        raise RuntimeError(f"NISAR export did not return a TIFF: {r.content[:200]!r}")
    out.write_bytes(r.content)
    return out


def nisar_on_grid(layer: str, res: PairResult) -> np.ndarray:
    """NISAR LOS (cm) sampled on the Sentinel-1 displacement grid (nearest neighbour)."""
    arr, extent, transform = read_geotiff(fetch_nisar(layer))
    arr[arr <= -9998] = np.nan
    lon, lat = np.meshgrid(res.grid.lon, res.grid.lat)
    col = np.floor((lon - transform.c) / transform.a).astype(int)
    row = np.floor((lat - transform.f) / transform.e).astype(int)
    ok = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1])
    out = np.full(res.grid.shape, np.nan, np.float32)
    out[ok] = arr[row[ok], col[ok]]
    return out


def reference_to_zone(field: np.ndarray, res: PairResult, zone=cfg.REFERENCE_ZONE, mask: np.ndarray | None = None) -> np.ndarray:
    """Subtract the median of ``field`` inside the reference zone (to compare relative fields like-for-like)."""
    m = res.grid.mask_box(*zone[1]) & np.isfinite(field)
    if mask is not None:
        m &= mask
    return field - np.nanmedian(field[m])


# The published NISAR layers are positive for range *increase* (motion away from the satellite): with a
# left-looking radar, westward motion of the southern block (GNSS CCS1: dE = −46 cm) is away from the sensor on
# the ascending track (A61 ≈ +20…+50 cm around Caracas-La Guaira) and toward it on the descending track (D54 < 0).
# ``NISAR_SIGN`` converts them to the "positive = toward the satellite" convention used for Sentinel-1 here.
NISAR_SIGN = -1.0


def nisar_heading(pass_: str, s1_heading_deg: float) -> float:
    """NISAR and Sentinel-1 have near-identical sun-synchronous inclinations, so headings match to ~1°."""
    return s1_heading_deg if pass_ == "ascending" else -180 - s1_heading_deg


def nisar_to_s1_los(nisar_cm: np.ndarray, layer: str, s1_heading_deg: float, s1_incidence_deg) -> tuple[np.ndarray, np.ndarray]:
    """Project a NISAR LOS map into the Sentinel-1 ascending LOS, assuming horizontal E-W motion (dN = dU = 0).

    Justification: the GNSS/InSAR solutions give |dN|, |dU| ≲ 5 cm against |dE| ≈ 48 cm, as expected for an
    E-W right-lateral strike-slip rupture. Returns (predicted S1 LOS, implied east displacement), both in cm.
    """
    meta = NISAR_LAYERS[layer]
    toward = NISAR_SIGN * nisar_cm
    e_n = los_unit_vector(nisar_heading(meta["pass"], s1_heading_deg), NISAR_INCIDENCE_DEG, meta["look"])[0]
    d_east = toward / e_n
    e_s = los_unit_vector(s1_heading_deg, s1_incidence_deg, "right")[0]
    return e_s * d_east, d_east


def gnss_check(res: PairResult, heading_deg: float) -> pd.DataFrame:
    """Project GNSS offsets onto the Sentinel-1 LOS and compare with the InSAR value around each station."""
    rows = []
    lon, lat = np.meshgrid(res.grid.lon, res.grid.lat)
    for name, g in GNSS.items():
        dist = np.hypot((lon - g["lon"]) * 111.2 * np.cos(np.radians(g["lat"])), (lat - g["lat"]) * 111.2)
        m = (dist < g["radius_km"]) & res.reliable()
        inc = float(np.nanmedian(res.grid.data["incidence"][dist < g["radius_km"]]))
        pred = 100 * float(enu_to_los(np.array([g["dE"], g["dN"], g["dU"]]), heading_deg, inc, "right"))
        obs = res.los_cm[m]
        rows.append({"Station": name, "Location": g["location"], "Incidence (deg)": round(inc, 1),
                     "GNSS dE/dN/dU (cm)": f"{100*g['dE']:+.1f} / {100*g['dN']:+.1f} / {100*g['dU']:+.1f}",
                     "GNSS projected to S1 LOS (cm)": round(pred, 1),
                     "InSAR LOS median (cm)": round(float(np.median(obs)), 1) if obs.size else np.nan,
                     "InSAR LOS P10-P90 (cm)": f"{np.percentile(obs, 10):+.1f} to {np.percentile(obs, 90):+.1f}" if obs.size else "-",
                     "Pixels": int(obs.size),
                     "InSAR − GNSS (cm)": round(float(np.median(obs)) - pred, 1) if obs.size else np.nan})
    return pd.DataFrame(rows).set_index("Station")


def nisar_comparison(res: PairResult, heading_deg: float, min_pixels: int = 2000) -> dict:
    """Quantitative comparison of the Sentinel-1 B-C LOS field with NASA's NISAR products.

    For each NISAR layer: (1) raw pattern correlation with Sentinel-1 (its sign checks the look geometry:
    left- vs right-looking radars see E-W motion with opposite signs on the same pass); (2) projection into the
    Sentinel-1 LOS (``nisar_to_s1_los``) and residual statistics after removing the mean offset, because both
    products are relative (NISAR is also deramped). The ascending and descending NISAR layers do not overlap,
    so a per-pixel 2-D (east/up) decomposition is not possible with the published crops.
    """
    rel = res.reliable()
    inc = res.grid.data["incidence"]
    out = {"layers": {}, "predicted": {}, "rows": []}
    for k in NISAR_LAYERS:
        raw = nisar_on_grid(k, res)
        pred, d_east = nisar_to_s1_los(raw, k, heading_deg, inc)
        m = rel & np.isfinite(pred) & np.isfinite(res.los_cm)
        out["layers"][k], out["predicted"][k] = raw, pred
        row = {"NISAR layer": k, "Overlap pixels (γ>0.4)": int(m.sum())}
        if m.sum() >= min_pixels:
            obs, prd = res.los_cm[m], pred[m]
            bias = float(np.median(obs - prd))
            d = obs - prd - bias
            row.update({"r (raw NISAR vs S1)": float(np.corrcoef(raw[m], obs)[0, 1]),
                        "r (projected vs S1)": float(np.corrcoef(prd, obs)[0, 1]),
                        "S1 P2-P98 range (cm)": float(np.percentile(obs, 98) - np.percentile(obs, 2)),
                        "Projected P2-P98 range (cm)": float(np.percentile(prd, 98) - np.percentile(prd, 2)),
                        "Offset removed (cm)": bias, "RMSE after offset (cm)": float(np.sqrt(np.mean(d ** 2))),
                        "Robust residual σ (cm)": float(1.4826 * np.median(np.abs(d))),
                        "Amplitude ratio projected / S1": float((np.percentile(prd, 98) - np.percentile(prd, 2)) /
                                                               (np.percentile(obs, 98) - np.percentile(obs, 2)))})
        out["rows"].append(row)
    out["table"] = pd.DataFrame(out["rows"]).set_index("NISAR layer")
    return out
