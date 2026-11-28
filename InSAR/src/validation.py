"""External validation of the Sentinel-1 B-C result against literature, agency products and GNSS.

Sources (queried programmatically where a public API exists, cached under ``proceso/literature/``):

* USGS ComCat FDSN event service: reviewed epicentres and magnitudes of the 24 June 2026 doublet, with the review
  status and origin update time of each event (``usgs_events``).
* NASA Earth Observatory article image (NISAR urgent-response map, 13/18 Jun - 25/30 Jun), cached for display.
* NASA Earthdata (ASF DAAC): NISAR L2 GUNW provisional products read partially over HTTP with an Earthdata login
  (``src/earthdata.py``): unwrapped phase, ionosphere screen and the per-pixel line-of-sight unit vector.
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
def _usgs_detail(event_id: str, refresh: bool = False) -> dict:
    cache = cfg.LITERATURE / f"usgs_event_{event_id}.json"
    if refresh or not cache.is_file():
        r = requests.get(USGS_FDSN, params={"eventid": event_id, "format": "geojson"}, timeout=60,
                         headers={"User-Agent": "insar-validation-script"})
        r.raise_for_status()
        d = r.json()
        d["retrieved_utc"] = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
        cache.write_text(json.dumps(d))
    return json.loads(cache.read_text())


def usgs_events(min_mag: float = 5.0, refresh: bool = False) -> pd.DataFrame:
    """M >= ``min_mag`` events of 24-25 June 2026 from USGS ComCat, with the official (reviewed) origins.

    The regional search lists the events; each one is then read from ComCat's event-detail service, whose preferred
    origin is the latest official estimate. Review status, origin update time and retrieval time are reported so
    the provenance of every epicentre in the figures is explicit.
    """
    cache = cfg.LITERATURE / "usgs_events_20260624.json"
    if refresh or not cache.is_file():
        r = requests.get(USGS_FDSN, params={"format": "geojson", "starttime": "2026-06-24", "endtime": "2026-06-26",
                                            "minmagnitude": min_mag, "minlatitude": 9, "maxlatitude": 12.5,
                                            "minlongitude": -70, "maxlongitude": -65}, timeout=60)
        r.raise_for_status()
        cache.write_text(r.text)
    rows = []
    for f in json.loads(cache.read_text())["features"]:
        d = _usgs_detail(f["id"], refresh=refresh)
        p, (lon, lat, depth) = d["properties"], d["geometry"]["coordinates"]
        origin = next((o for o in p["products"].get("origin", []) if o["source"] == p["net"]), p["products"]["origin"][0])
        rows.append({"Event": d["id"], "Magnitude": p["mag"], "Type": p["magType"],
                     "Time (UTC)": pd.to_datetime(p["time"], unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
                     "Place": p["place"], "lon": lon, "lat": lat, "Depth (km)": depth,
                     "Review status": origin["properties"].get("review-status", p["status"]),
                     "Origin updated (UTC)": pd.to_datetime(origin["updateTime"], unit="ms").strftime("%Y-%m-%d %H:%M"),
                     "Retrieved (UTC)": d["retrieved_utc"][:16].replace("T", " ")})
    return pd.DataFrame(rows).sort_values("Time (UTC)").set_index("Event")


def superseded_origins(events: pd.DataFrame) -> pd.DataFrame:
    """Non-preferred (automatic) origins still listed by ComCat, plus the early automatic location quoted for the
    mainshock in the first reports and on the NASA Earth Observatory map (not used anywhere in the analysis)."""
    rows = []
    for eid in events.index:
        d = _usgs_detail(eid)
        for o in d["properties"]["products"].get("origin", []):
            pp = o["properties"]
            if o["source"] != d["properties"]["net"]:
                rows.append({"Event": eid, "Source network": o["source"], "lat": float(pp["latitude"]), "lon": float(pp["longitude"]),
                             "Magnitude": pp.get("magnitude"), "Status": pp.get("review-status", ""),
                             "Issued (UTC)": pd.to_datetime(o["updateTime"], unit="ms").strftime("%Y-%m-%d %H:%M")})
    q = cfg.EARLY_AUTOMATIC_MAINSHOCK
    rows.append({"Event": cfg.USGS_EVENT_IDS["mainshock"], "Source network": "early reports / NASA EO map", "lat": q["lat"],
                 "lon": q["lon"], "Magnitude": 7.5, "Status": "automatic (superseded; no longer listed in ComCat)", "Issued (UTC)": "2026-06-24"})
    return pd.DataFrame(rows).set_index("Event")


NASA_EO_IMAGE = ("https://assets.science.nasa.gov/content/dam/science/esd/eo/images/iotd/2026/"
                 "where-venezuela%E2%80%99s-earthquakes-shifted-the-ground/venezuela_nisar_20260630.jpg")


def nasa_eo_image(refresh: bool = False) -> Path:
    """NASA Earth Observatory map 'Where Venezuela's Earthquakes Shifted the Ground' (10 July 2026), cached locally."""
    out = cfg.LITERATURE / "nasa_eo_venezuela_nisar_20260630.jpg"
    if refresh or not out.is_file():
        r = requests.get(NASA_EO_IMAGE, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        out.write_bytes(r.content)
    return out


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


# ------------------------------------------------------------------------------------------------
# NISAR GUNW (Earthdata) with the true line-of-sight geometry
# ------------------------------------------------------------------------------------------------
def nisar_gunw_on_grid(layer: str, res: PairResult, ionosphere: bool = True, min_coherence: float = 0.0) -> dict:
    """NISAR GUNW LOS displacement (cm, + toward NISAR) and LOS unit vector resampled onto the Sentinel-1 grid.

    Sign: the GUNW unwrapped phase satisfies d_away = λ/(4π)·(φ − φ_iono). This was verified against the NASA
    ImageServer layer built from the same pair (positive = away; r = 0.996, slope 0.94 after its deramping).
    Pixels with connected component 0 (unreliable unwrapping) are masked. Granules of the same layer are mosaicked.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    from .earthdata import nisar_gunw
    g = res.grid
    dst_tr = from_origin(g.lon[0] - (g.lon[1] - g.lon[0]) / 2, g.lat[0] - (g.lat[1] - g.lat[0]) / 2,
                         g.lon[1] - g.lon[0], g.lat[0] - g.lat[1])
    out = {k: np.full(g.shape, np.nan, np.float32) for k in ("toward_cm", "e", "n", "u", "coherence", "incidence")}
    meta = []
    for path in nisar_gunw(layer):
        with rasterio.open(path) as d:
            b = {name: d.read(i) for i, name in enumerate(d.descriptions, 1)}
            lam = float(d.tags()["wavelength_m"])
            meta.append(d.tags())

            def warp(a, how=Resampling.bilinear):
                o = np.full(g.shape, np.nan, np.float32)
                reproject(a.astype(np.float32), o, src_transform=d.transform, src_crs=d.crs, dst_transform=dst_tr,
                          dst_crs="EPSG:4326", resampling=how, src_nodata=np.nan, dst_nodata=np.nan)
                return o
            phi = b["unwrapped_phase"] - (b["ionosphere_phase"] if ionosphere else 0)
            ok = (b["connected_components"] > 0) & (b["coherence"] > min_coherence)
            toward = np.where(ok, -100 * lam / (4 * np.pi) * phi, np.nan)
            fields = {"toward_cm": warp(toward), "e": warp(b["losUnitVectorX"]), "n": warp(b["losUnitVectorY"]),
                      "coherence": warp(b["coherence"]), "incidence": warp(b["incidenceAngle"])}
        fill = np.isnan(out["toward_cm"]) & np.isfinite(fields["toward_cm"])
        if np.isfinite(out["toward_cm"]).any() and fill.any():
            # mosaic: shift the new granule onto the previous one over their overlap (unwrapped phase is relative)
            ov = np.isfinite(out["toward_cm"]) & np.isfinite(fields["toward_cm"])
            if ov.sum() > 1000:
                fields["toward_cm"] -= np.nanmedian(fields["toward_cm"][ov] - out["toward_cm"][ov])
        for k, v in fields.items():
            sel = np.isnan(out[k]) & np.isfinite(v)
            out[k][sel] = v[sel]
    out["u"] = np.sqrt(np.clip(1 - out["e"] ** 2 - out["n"] ** 2, 0, 1)).astype(np.float32)
    out["meta"] = meta
    return out


def nisar_gunw_prediction(res: PairResult, heading_deg: float, layers=tuple(NISAR_LAYERS), ionosphere: bool = True) -> dict:
    """Predict the Sentinel-1 ascending LOS from the NISAR GUNW products.

    * Where an ascending and the descending NISAR layer overlap, east and up are solved per pixel (north ≈ 0 for this
      E-W strike-slip rupture): [e_asc u_asc; e_desc u_desc]·[dE dU]ᵀ = [d_asc d_desc]ᵀ.
    * Elsewhere a single layer is converted with the E-W assumption, dE = d / e (true per-pixel e from the product).
    Each NISAR layer is relative (arbitrary constant), so every layer and the Sentinel-1 field are compared after
    referencing to a zone they share (see ``relative_levels``).
    """
    s_vec = los_unit_vector(heading_deg, res.grid.data["incidence"], "right")
    lay = {k: nisar_gunw_on_grid(k, res, ionosphere=ionosphere) for k in layers}
    single = {k: s_vec[0] * v["toward_cm"] / v["e"] for k, v in lay.items()}
    return {"layers": lay, "single": single, "s1_vector": s_vec}


def relative_levels(fields: dict, res: PairResult, ref_zone: str, zones=None, mask=None) -> pd.DataFrame:
    """Median of each field in each zone minus its median in ``ref_zone`` (relative fields compared like-for-like)."""
    zones = zones or cfg.ZONES
    rows = {}
    for name, f in fields.items():
        base = res.grid.mask_box(*cfg.ZONES[ref_zone]) & np.isfinite(f) & (mask if mask is not None else True)
        if base.sum() < 100:
            continue
        r0 = float(np.median(f[base]))
        rows[name] = {}
        for z, box in zones.items():
            m = res.grid.mask_box(*box) & np.isfinite(f) & (mask if mask is not None else True)
            rows[name][z] = float(np.median(f[m]) - r0) if m.sum() >= 100 else np.nan
    return pd.DataFrame(rows)


def nisar_decomposition(gunw: dict, res: PairResult, asc: str, desc: str, ref_zone: str) -> np.ndarray:
    """Sentinel-1 LOS predicted from an ascending + descending NISAR pair via a per-pixel east/up solution (dN ≈ 0).

    Both layers are first referenced to ``ref_zone`` (each GUNW has its own arbitrary constant). Where only one
    geometry exists the result is NaN. Returns the predicted Sentinel-1 LOS (cm, + toward Sentinel-1).
    """
    la, ld = gunw["layers"][asc], gunw["layers"][desc]
    box = res.grid.mask_box(*cfg.ZONES[ref_zone])
    ta = la["toward_cm"] - np.nanmedian(la["toward_cm"][box])
    td = ld["toward_cm"] - np.nanmedian(ld["toward_cm"][box])
    det = la["e"] * ld["u"] - ld["e"] * la["u"]
    d_east = (ta * ld["u"] - td * la["u"]) / det
    d_up = (la["e"] * td - ld["e"] * ta) / det
    s = gunw["s1_vector"]
    return (s[0] * d_east + s[2] * d_up).astype(np.float32), d_east, d_up


# ------------------------------------------------------------------------------------------------
# Geolocation check against an independent shoreline (OpenStreetMap, Lake Valencia)
# ------------------------------------------------------------------------------------------------
OSM_LAKE = cfg.LITERATURE / "osm_lago_de_valencia_relation225178.json"   # © OpenStreetMap contributors (ODbL)


def osm_lake_polygon(path: Path = OSM_LAKE):
    """Lake Valencia (Lago de Tacarigua, OSM relation 225178) as a shapely polygon in lon/lat."""
    from shapely.geometry import LineString
    from shapely.ops import linemerge, polygonize, unary_union
    rel = json.loads(path.read_text())["elements"][0]
    ring = lambda role: [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in rel["members"]
                         if m["type"] == "way" and m["role"] == role]
    outer = unary_union(list(polygonize(linemerge(ring("outer")))))
    inner = ring("inner")
    return outer.difference(unary_union(list(polygonize(linemerge(inner))))) if inner else outer


def geolocation_check(res: PairResult, band_m: float = 600.0, step_m: float = 30.0, sectors: int = 8, min_contrast: float = 0.02) -> dict:
    """Shift between the SAR-observed and the OSM shoreline of Lake Valencia.

    Open water decorrelates completely, while SRTM gives the lake a flat surface, so the lake is *not* masked by
    terrain correction: the coherence drop at the shore is located purely by the SAR range-Doppler geocoding. For
    each direction sector of the outward shore normal, the coherence profile against the signed distance to the
    OSM shoreline is formed, and the distance where it crosses half-way between the water and land levels is the
    local offset. A uniform geolocation shift (dE, dN) gives offset = dE·nE + dN·nN, fitted by least squares.
    """
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy import ndimage as ndi
    g = res.grid
    dlon, dlat = abs(g.lon[1] - g.lon[0]), abs(g.lat[1] - g.lat[0])
    lake = osm_lake_polygon()
    tr = from_origin(g.lon[0] - dlon / 2, g.lat[0] + dlat / 2, dlon, dlat)
    inside = features.rasterize([(lake, 1)], out_shape=g.shape, transform=tr).astype(bool)
    sx, sy = dlon * 111320 * np.cos(np.radians(10.2)), dlat * 110600          # pixel size (m)
    d_out, idx_out = ndi.distance_transform_edt(~inside, sampling=(sy, sx), return_indices=True)
    d_in, idx_in = ndi.distance_transform_edt(inside, sampling=(sy, sx), return_indices=True)
    signed = np.where(inside, -d_in, d_out)
    rr, cc = np.indices(g.shape)
    qr = np.where(inside, idx_in[0], idx_out[0]); qc = np.where(inside, idx_in[1], idx_out[1])
    ve, vn = (cc - qc) * sx, -(rr - qr) * sy                                 # from nearest opposite pixel, outward
    ve, vn = np.where(inside, -ve, ve), np.where(inside, -vn, vn)
    norm = np.hypot(ve, vn) + 1e-9
    ne, nn = ve / norm, vn / norm
    band = (np.abs(signed) <= band_m) & res.valid & np.isfinite(res.coherence)
    ang = np.degrees(np.arctan2(ne, nn)) % 360
    rows = []
    bins = np.arange(-band_m, band_m + step_m, step_m)
    for s in range(sectors):
        m = band & (ang >= s * 360 / sectors) & (ang < (s + 1) * 360 / sectors)
        if m.sum() < 2000:
            continue
        prof = np.array([np.median(res.coherence[m & (signed >= a) & (signed < a + step_m)]) if (m & (signed >= a) & (signed < a + step_m)).sum() > 20 else np.nan
                         for a in bins[:-1]])
        centres = bins[:-1] + step_m / 2
        water, land = np.nanmedian(prof[centres < -band_m / 2]), np.nanmedian(prof[centres > band_m / 2])
        if not (land - water > min_contrast):
            continue
        half = (water + land) / 2
        k = np.where((prof[:-1] < half) & (prof[1:] >= half))[0]
        if k.size == 0:
            continue
        k = k[np.argmin(np.abs(centres[k]))]
        x0 = centres[k] + step_m * (half - prof[k]) / (prof[k + 1] - prof[k])
        rows.append({"sector (deg)": s * 360 / sectors + 180 / sectors, "nE": float(np.mean(ne[m])), "nN": float(np.mean(nn[m])),
                     "pixels": int(m.sum()), "water γ": float(water), "land γ": float(land), "offset (m)": float(x0)})
    tab = pd.DataFrame(rows)
    A = tab[["nE", "nN"]].to_numpy()
    sol, *_ = np.linalg.lstsq(A, tab["offset (m)"].to_numpy(), rcond=None)
    resid = tab["offset (m)"].to_numpy() - A @ sol
    return {"table": tab, "dE (m)": float(sol[0]), "dN (m)": float(sol[1]), "shift (m)": float(np.hypot(*sol)),
            "rms residual (m)": float(np.sqrt(np.mean(resid ** 2))), "pixel (m)": float((sx + sy) / 2), "shore length (km)": float(lake.length * 110)}


def geolocation_summary(results: dict, reject_m: float = 100.0) -> dict:
    """Pool the per-sector shoreline offsets of several pairs (same geocoding, independent coherence) and fit one
    shift, rejecting sectors whose offset exceeds ``reject_m`` (shoreline changes, e.g. along the flat west shore)."""
    tabs = []
    for name, r in results.items():
        t = geolocation_check(r)["table"].assign(pair=name)
        tabs.append(t)
    t = pd.concat(tabs, ignore_index=True)
    keep = t["offset (m)"].abs() <= reject_m
    A = t.loc[keep, ["nE", "nN"]].to_numpy()
    sol, *_ = np.linalg.lstsq(A, t.loc[keep, "offset (m)"].to_numpy(), rcond=None)
    resid = t.loc[keep, "offset (m)"].to_numpy() - A @ sol
    cov = np.linalg.inv(A.T @ A) * (resid @ resid) / max(len(resid) - 2, 1)
    return {"table": t, "kept": int(keep.sum()), "rejected": int((~keep).sum()),
            "rejected sectors (deg)": sorted(set(t.loc[~keep, "sector (deg)"].astype(int))),
            "median |offset| kept (m)": float(t.loc[keep, "offset (m)"].abs().median()),
            "dE (m)": float(sol[0]), "dN (m)": float(sol[1]), "σE (m)": float(np.sqrt(cov[0, 0])), "σN (m)": float(np.sqrt(cov[1, 1])),
            "rms residual (m)": float(np.sqrt(np.mean(resid ** 2)))}
