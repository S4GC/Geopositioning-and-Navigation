"""Scientific analysis of geocoded InSAR products: calibration, statistics, regressions, transects, comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from . import pipeline
from .raster import GeoRaster, read_dim

EARTH_RADIUS_KM = 6371.0


# ------------------------------------------------------------------------------------------------
# Loading a pair
# ------------------------------------------------------------------------------------------------
@dataclass
class PairResult:
    name: str
    grid: GeoRaster            # displacement (m), elevation, incidence on the displacement grid
    coherence: np.ndarray      # resampled to the displacement grid
    phase: np.ndarray          # wrapped filtered phase on the displacement grid
    unwrapped: np.ndarray      # unwrapped phase on the displacement grid
    los_cm: np.ndarray | None = None
    reference_offset_cm: float | None = None

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.grid.data["displacement"]) & np.isfinite(self.coherence)

    def reliable(self, threshold: float = cfg.COHERENCE_THRESHOLD) -> np.ndarray:
        return self.valid & (self.coherence > threshold)


def _on_grid(src: GeoRaster, name: str, target: GeoRaster) -> np.ndarray:
    """Nearest-neighbour resampling of ``src.data[name]`` onto ``target``'s grid (they differ by a few pixels)."""
    lon, lat = np.meshgrid(target.lon, target.lat)
    return src.sample(name, lon.ravel(), lat.ravel()).reshape(target.shape)


def load_pair(pair_name: str) -> PairResult:
    o = pipeline.outputs(pair_name)
    dsp = read_dim(o["dsp_tc"], {"displacement": "displacement", "elevation": "elevation", "incidence": "incidenceAngle"})
    cp = read_dim(o["flt_tc"], {"coherence": "coh_", "phase": "Phase_ifg"})
    unw = read_dim(o["unw_tc"], {"unwrapped": "Unw"})
    same = cp.shape == dsp.shape and np.allclose(cp.transform, dsp.transform)
    coh = cp.data["coherence"] if same else _on_grid(cp, "coherence", dsp)
    ph = cp.data["phase"] if same else _on_grid(cp, "phase", dsp)
    uw = unw.data["unwrapped"] if (unw.shape == dsp.shape and np.allclose(unw.transform, dsp.transform)) else _on_grid(unw, "unwrapped", dsp)
    return PairResult(pair_name, dsp, coh, ph, uw)


# ------------------------------------------------------------------------------------------------
# Reference calibration
# ------------------------------------------------------------------------------------------------
def calibrate(res: PairResult, zone=cfg.REFERENCE_ZONE, threshold: float = cfg.COHERENCE_THRESHOLD) -> dict:
    """Convert to cm and subtract the median of reliable pixels in the far-field reference zone.

    Sign convention (SNAP ``PhaseToDisplacement``): positive = motion toward the satellite (range shortening),
    negative = motion away from the satellite.
    """
    name, (la0, la1, lo0, lo1) = zone
    disp_cm = res.grid.data["displacement"] * 100
    m = res.grid.mask_box(la0, la1, lo0, lo1) & res.reliable(threshold)
    if m.sum() < 50:
        raise ValueError(f"Reference zone '{name}' has only {m.sum()} reliable pixels")
    offset = float(np.nanmedian(disp_cm[m]))
    res.los_cm = disp_cm - offset
    res.reference_offset_cm = offset
    return {"Reference zone": name, "Latitude (deg N)": f"{la0:.3f} to {la1:.3f}", "Longitude (deg E)": f"{lo0:.3f} to {lo1:.3f}",
            "Reliable pixels used": int(m.sum()), "Median offset removed (cm)": round(offset, 2),
            "Residual spread in zone, std (cm)": round(float(np.nanstd(res.los_cm[m])), 2)}


# ------------------------------------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------------------------------------
def coherence_summary(res: PairResult) -> dict:
    c = res.coherence[res.valid]
    return {"Valid pixels": int(c.size), "Mean coherence": round(float(c.mean()), 3), "Median coherence": round(float(np.median(c)), 3),
            "Pixels with γ > 0.3 (%)": round(100 * float((c > 0.3).mean()), 1),
            f"Pixels with γ > {cfg.COHERENCE_THRESHOLD} (%)": round(100 * float((c > cfg.COHERENCE_THRESHOLD).mean()), 1),
            "Pixels with γ > 0.6 (%)": round(100 * float((c > 0.6).mean()), 1)}


def zonal_statistics(res: PairResult, zones: dict = cfg.ZONES, threshold: float = cfg.COHERENCE_THRESHOLD) -> pd.DataFrame:
    rows = []
    for name, (la0, la1, lo0, lo1) in zones.items():
        box_ = res.grid.mask_box(la0, la1, lo0, lo1) & res.valid
        rel = box_ & (res.coherence > threshold)
        v = res.los_cm[rel] if res.los_cm is not None else np.array([])
        row = {"Zone": name, "Valid pixels": int(box_.sum()),
               "Mean γ": round(float(np.nanmean(res.coherence[box_])), 2) if box_.any() else np.nan,
               f"γ > {threshold} (%)": round(100 * rel.sum() / max(box_.sum(), 1), 1),
               "Elevation median (m)": round(float(np.nanmedian(res.grid.data["elevation"][box_])), 0) if box_.any() else np.nan}
        if v.size >= 20:
            row.update({"LOS mean (cm)": v.mean(), "LOS median (cm)": np.median(v), "LOS std (cm)": v.std(),
                        "LOS min (cm)": v.min(), "LOS max (cm)": v.max(),
                        "P5 (cm)": np.percentile(v, 5), "P95 (cm)": np.percentile(v, 95)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("Zone").round(2)


def threshold_sensitivity(res: PairResult, thresholds=(0.3, 0.4, 0.5, 0.6), zones=("Catia La Mar - La Guaira (AOI)", "Caracas valley", "Puerto Cabello - Moron coast")) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        tmp = PairResult(res.name, res.grid, res.coherence, res.phase, res.unwrapped)
        calibrate(tmp, threshold=t)
        rel = tmp.reliable(t)
        row = {"γ threshold": t, "Pixels kept (%)": round(100 * rel.sum() / res.valid.sum(), 1),
               "LOS spread, std (cm)": round(float(np.nanstd(tmp.los_cm[rel])), 2)}
        for z in zones:
            m = res.grid.mask_box(*cfg.ZONES[z]) & rel
            row[f"{z} median (cm)"] = round(float(np.nanmedian(tmp.los_cm[m])), 1) if m.sum() >= 20 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("γ threshold")


# ------------------------------------------------------------------------------------------------
# Displacement vs elevation (stratified troposphere / DEM error diagnostic)
# ------------------------------------------------------------------------------------------------
def elevation_regression(res: PairResult, mask: np.ndarray | None = None, clip_cm: float = 60) -> dict:
    """Least-squares line LOS(cm) = a·h(km) + b over ``mask`` (default: reliable far-field pixels)."""
    m = res.reliable() if mask is None else mask
    h = res.grid.data["elevation"][m].astype(float)
    y = res.los_cm[m].astype(float)
    ok = np.isfinite(h) & np.isfinite(y) & (np.abs(y) < clip_cm)
    h, y = h[ok], y[ok]
    slope, intercept = np.polyfit(h / 1000, y, 1)
    r = np.corrcoef(h, y)[0, 1]
    resid = y - (slope * h / 1000 + intercept)
    return {"h": h, "y": y, "slope_cm_per_km": slope, "intercept_cm": intercept, "r": r, "r2": r * r,
            "std_before_cm": y.std(), "std_after_cm": resid.std(), "n": int(h.size)}


def far_field_mask(res: PairResult, lat_max: float = 10.33) -> np.ndarray:
    """Reliable pixels south of the coastal range, i.e. away from the near-fault coseismic gradient."""
    lat = res.grid.lat[:, None] * np.ones((1, res.grid.shape[1]))
    return res.reliable() & (lat < lat_max)


def detrend_elevation(res: PairResult, fit: dict) -> np.ndarray:
    return res.los_cm - fit["slope_cm_per_km"] * res.grid.data["elevation"] / 1000


# ------------------------------------------------------------------------------------------------
# Transects
# ------------------------------------------------------------------------------------------------
def haversine_km(lon0, lat0, lon1, lat1):
    lon0, lat0, lon1, lat1 = map(np.radians, (lon0, lat0, lon1, lat1))
    a = np.sin((lat1 - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat1) * np.sin((lon1 - lon0) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def transect(res: PairResult, start, end, step_km: float = 0.25, half_width_km: float = 0.5,
             threshold: float = cfg.COHERENCE_THRESHOLD) -> pd.DataFrame:
    """Median LOS, coherence and elevation in a swath of ±``half_width_km`` along a straight profile."""
    (lo0, la0), (lo1, la1) = start, end
    length = haversine_km(lo0, la0, lo1, la1)
    n = int(length / step_km) + 1
    t = np.linspace(0, 1, n)
    lon, lat = lo0 + t * (lo1 - lo0), la0 + t * (la1 - la0)
    # unit normal in degrees (approximate local flat Earth)
    kx = np.cos(np.radians((la0 + la1) / 2))
    dx, dy = (lo1 - lo0) * kx, (la1 - la0)
    norm = np.hypot(dx, dy)
    nx, ny = -dy / norm / kx, dx / norm
    offsets = np.linspace(-half_width_km, half_width_km, 9) / 111.2
    los = np.stack([res.grid.sample_array(res.los_cm, lon + o * nx, lat + o * ny) for o in offsets])
    coh = np.stack([res.grid.sample_array(res.coherence, lon + o * nx, lat + o * ny) for o in offsets])
    elev = np.stack([res.grid.sample_array(res.grid.data["elevation"], lon + o * nx, lat + o * ny) for o in offsets])
    los_rel = np.where(coh > threshold, los, np.nan)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame({"distance_km": t * length, "lon": lon, "lat": lat,
                             "los_cm": np.nanmedian(los_rel, axis=0), "los_all_cm": np.nanmedian(los, axis=0),
                             "coherence": np.nanmean(coh, axis=0), "elevation_m": np.nanmedian(elev, axis=0)})


def steepest_gradient(df: pd.DataFrame, window_km: float = 2.0) -> dict:
    """Largest LOS change over ``window_km`` along a profile (a proxy for the fault-crossing step)."""
    s = df.set_index("distance_km")["los_cm"].interpolate(limit=8)
    step = df["distance_km"].diff().median()
    k = max(int(window_km / step), 1)
    diff = (s.shift(-k) - s).abs()
    if diff.dropna().empty:
        return {"step_cm": np.nan, "at_km": np.nan}
    i = diff.idxmax()
    return {"step_cm": float(diff.max()), "at_km": float(i), "lat": float(df.set_index("distance_km").loc[i, "lat"]),
            "lon": float(df.set_index("distance_km").loc[i, "lon"])}


# ------------------------------------------------------------------------------------------------
# LOS geometry
# ------------------------------------------------------------------------------------------------
def los_unit_vector(heading_deg: float, incidence_deg, look: str = "right") -> np.ndarray:
    """Ground-to-satellite unit vector (east, north, up).

    For a right-looking radar the satellite lies to the *left* of the flight direction as seen from the
    ground target, i.e. at azimuth ``heading − 90°``; for a left-looking radar (NISAR) at ``heading + 90°``.
    Projecting a displacement (dE, dN, dU) on this vector gives LOS displacement, positive toward the satellite.
    """
    az = np.radians(heading_deg - 90 if look == "right" else heading_deg + 90)
    inc = np.radians(incidence_deg)
    return np.array([np.sin(inc) * np.sin(az), np.sin(inc) * np.cos(az), np.cos(inc) * np.ones_like(inc)])


def enu_to_los(d_enu, heading_deg, incidence_deg, look="right"):
    u = los_unit_vector(heading_deg, incidence_deg, look)
    return d_enu[0] * u[0] + d_enu[1] * u[1] + d_enu[2] * u[2]


# ------------------------------------------------------------------------------------------------
# Multi-pair comparison
# ------------------------------------------------------------------------------------------------
def to_common_grid(a: PairResult, b: PairResult, name: str = "los") -> np.ndarray:
    """Sample pair ``b``'s calibrated LOS on pair ``a``'s grid."""
    lon, lat = np.meshgrid(a.grid.lon, a.grid.lat)
    return b.grid.sample_array(b.los_cm, lon.ravel(), lat.ravel()).reshape(a.grid.shape)


def compare_fields(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """RMSE, bias, Pearson r and robust spread of y − x over ``mask``."""
    m = mask & np.isfinite(x) & np.isfinite(y)
    if m.sum() < 100:
        return {"pixels": int(m.sum())}
    d = y[m] - x[m]
    return {"pixels": int(m.sum()), "bias (cm)": float(d.mean()), "RMSE (cm)": float(np.sqrt(np.mean(d ** 2))),
            "residual std (cm)": float(d.std()), "residual MAD·1.4826 (cm)": float(1.4826 * np.median(np.abs(d - np.median(d)))),
            "Pearson r": float(np.corrcoef(x[m], y[m])[0, 1])}


def noise_floor(res: PairResult) -> dict:
    """Spread of a null pair over reliable pixels: an empirical InSAR noise level (atmosphere + decorrelation)."""
    v = res.los_cm[res.reliable()]
    return {"pixels": int(v.size), "std (cm)": float(v.std()), "P5-P95 half-range (cm)": float((np.percentile(v, 95) - np.percentile(v, 5)) / 2),
            "MAD·1.4826 (cm)": float(1.4826 * np.median(np.abs(v - np.median(v))))}
