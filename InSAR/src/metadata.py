"""Metadata parsing: Sentinel-1 SAFE manifests, TOPS burst footprints and SNAP BEAM-DIMAP headers."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

C = 299_792_458.0  # speed of light (m/s)


# ----------------------------------------------------------------------------------------------
# SAFE products (.zip)
# ----------------------------------------------------------------------------------------------
def _read_member(product: Path, suffix: str) -> str:
    with zipfile.ZipFile(product) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        return z.read(name).decode()


@lru_cache
def manifest_summary(product: Path) -> dict:
    """Key acquisition parameters from ``manifest.safe`` inside a Sentinel-1 SAFE ``.zip``."""
    m = _read_member(Path(product), "manifest.safe")
    get = lambda pattern: (r.group(1) if (r := re.search(pattern, m)) else None)
    footprint = get(r"<gml:coordinates>([^<]+)")
    return {
        "Product ID": Path(product).stem,
        "Mission": get(r"<safe:familyName>([^<]+)</safe:familyName>\s*<safe:number>([A-Z])") and
                   "Sentinel-1" + re.search(r"<safe:familyName>SENTINEL-1</safe:familyName>\s*<safe:number>([A-Z])", m).group(1),
        "Start time (UTC)": get(r"<safe:startTime>([^<]+)"),
        "Stop time (UTC)": get(r"<safe:stopTime>([^<]+)"),
        "Pass direction": get(r"<s1:pass>([A-Z]+)"),
        "Relative orbit": int(get(r'<safe:relativeOrbitNumber type="start">(\d+)')),
        "Absolute orbit": int(get(r'<safe:orbitNumber type="start">(\d+)')),
        "Mode": get(r"<s1sarl1:mode>([A-Z]+)"),
        "Product type": get(r"<s1sarl1:productType>([A-Z]+)"),
        "Polarizations": ", ".join(re.findall(r"<s1sarl1:transmitterReceiverPolarisation>([A-Z]+)", m)),
        "Footprint": footprint,
    }


def footprint_polygon(product: Path):
    """Scene footprint as a shapely Polygon (lon, lat)."""
    from shapely.geometry import Polygon
    pts = [tuple(map(float, p.split(","))) for p in manifest_summary(product)["Footprint"].split()]
    return Polygon([(lon, lat) for lat, lon in pts])


@dataclass
class Burst:
    subswath: str
    index: int  # 1-based, as used by SNAP's TOPSAR-Split
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    polygon: object


@lru_cache
def burst_footprints(product: Path, polarisation: str = "vv") -> list[Burst]:
    """Approximate footprint of every burst in every IW sub-swath, from the annotation geolocation grid."""
    from shapely.geometry import MultiPoint
    out: list[Burst] = []
    with zipfile.ZipFile(product) as z:
        names = sorted(n for n in z.namelist() if re.search(rf"/annotation/s1.-iw\d-slc-{polarisation}-.*\.xml$", n))
        for n in names:
            root = ET.fromstring(z.read(n))
            lpb = int(root.findtext(".//swathTiming/linesPerBurst"))
            n_bursts = len(root.findall(".//swathTiming/burstList/burst"))
            grid = np.array([[float(p.findtext(k)) for k in ("line", "pixel", "latitude", "longitude")]
                             for p in root.findall(".//geolocationGrid/geolocationGridPointList/geolocationGridPoint")])
            sw = re.search(r"-(iw\d)-", n).group(1).upper()
            for b in range(n_bursts):
                sel = grid[(grid[:, 0] >= b * lpb - 2) & (grid[:, 0] <= (b + 1) * lpb + 2)]
                poly = MultiPoint(list(zip(sel[:, 3], sel[:, 2]))).convex_hull
                out.append(Burst(sw, b + 1, sel[:, 2].min(), sel[:, 2].max(), sel[:, 3].min(), sel[:, 3].max(), poly))
    return out


def bursts_table(product: Path) -> pd.DataFrame:
    return pd.DataFrame([{k: getattr(b, k) for k in ("subswath", "index", "lat_min", "lat_max", "lon_min", "lon_max")}
                         for b in burst_footprints(Path(product))])


def select_bursts(products: list[Path], region) -> dict[str, tuple[int, int]]:
    """For each sub-swath, the (first, last) burst range intersecting ``region`` in *every* product.

    Burst numbering can differ between dates (the frames are cut at slightly different times), so the
    selection is done per product; the pipeline uses ``select_bursts`` for each image separately.
    """
    ranges: dict[str, tuple[int, int]] = {}
    for p in products:
        for sw in ("IW1", "IW2", "IW3"):
            idx = [b.index for b in burst_footprints(Path(p)) if b.subswath == sw and b.polygon.intersects(region)]
            if idx:
                ranges[sw] = (min(idx), max(idx))
    return ranges


def bursts_for(product: Path, region) -> dict[str, tuple[int, int]]:
    """Burst range per sub-swath for a single product."""
    return select_bursts([product], region)


def matching_bursts(product: Path, template: Path, template_ranges: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """Bursts of ``product`` that image the same ground as the selected bursts of ``template``.

    All Sentinel-1 units share one burst grid, but frames are cut at different times, so burst *numbers* differ
    between products. A burst of ``product`` matches when its centroid falls inside a selected template burst
    of the same sub-swath. Using one template (image B) gives every pair the same geographic extent.
    """
    out = {}
    tmpl = [b for b in burst_footprints(Path(template))
            if b.subswath in template_ranges and template_ranges[b.subswath][0] <= b.index <= template_ranges[b.subswath][1]]
    for sw in template_ranges:
        polys = [b.polygon for b in tmpl if b.subswath == sw]
        idx = [b.index for b in burst_footprints(Path(product))
               if b.subswath == sw and any(p.contains(b.polygon.centroid) for p in polys)]
        if idx:
            out[sw] = (min(idx), max(idx))
    return out


# ----------------------------------------------------------------------------------------------
# SNAP BEAM-DIMAP products (.dim)
# ----------------------------------------------------------------------------------------------
def dim_attributes(dim: Path, name: str) -> list[str]:
    """All values of a MDATTR called ``name`` in a .dim file (first = abstracted metadata of the reference)."""
    text = Path(dim).read_text(errors="ignore")
    return re.findall(rf'<MDATTR name="{re.escape(name)}"[^>]*>([^<]*)<', text)


def dim_float(dim: Path, name: str, which: int = 0) -> float:
    return float(dim_attributes(dim, name)[which])


def band_names(dim: Path) -> list[str]:
    return [el.text for el in ET.parse(dim).findall(".//Spectral_Band_Info/BAND_NAME") if el.text]


def interferometric_geometry(ifg_dim: Path) -> dict:
    """Baselines, wavelength and imaging geometry from an ``Interferogram`` output (before deburst)."""
    dim = Path(ifg_dim)
    text = dim.read_text(errors="ignore")
    # Baselines block: the reference appears with zero baselines, the secondary with the real values.
    perp = [abs(float(v)) for v in re.findall(r'name="Perp Baseline"[^>]*>([^<]+)', text)]
    temp = [abs(float(v)) for v in re.findall(r'name="Temp Baseline"[^>]*>([^<]+)', text)]
    hoa = [abs(float(v)) for v in re.findall(r'name="Height of Ambiguity"[^>]*>([^<]+)', text) if abs(float(v)) < 1e6]
    b_perp, dt = max(perp), max(temp)
    h_amb_snap = min(h for h in hoa if h > 0) if hoa else float("nan")
    freq_mhz = dim_float(dim, "radar_frequency")
    lam = C / (freq_mhz * 1e6)
    inc_near, inc_far = dim_float(dim, "incidence_near"), dim_float(dim, "incidence_far")
    theta = np.radians((inc_near + inc_far) / 2)
    r0 = dim_float(dim, "slant_range_to_first_pixel")
    rng_spacing = dim_float(dim, "range_spacing")
    n_samples = dim_float(dim, "num_samples_per_line")
    R = r0 + rng_spacing * n_samples / 2
    bw = dim_float(dim, "range_bandwidth")
    return {
        "Perpendicular baseline B⊥ (m)": b_perp,
        "Temporal baseline Δt (days)": dt,
        "Height of ambiguity, SNAP (m)": h_amb_snap,
        "Height of ambiguity, λR·sinθ/(2B⊥) (m)": lam * R * np.sin(theta) / (2 * b_perp),
        "Radar wavelength λ (cm)": lam * 100,
        "Mean incidence angle θ (deg)": np.degrees(theta),
        "Incidence near / far (deg)": f"{inc_near:.2f} / {inc_far:.2f}",
        "Mid-swath slant range R (km)": R / 1000,
        "Range bandwidth (MHz)": bw,
        "Slant-range resolution c/(2B) (m)": C / (2 * bw * 1e6),
        "LOS displacement per fringe λ/2 (cm)": lam / 2 * 100,
    }


def heading_and_incidence(dim: Path) -> tuple[float, float]:
    """Platform heading (deg from north, clockwise) and mean incidence angle (deg)."""
    heading = dim_float(dim, "centre_heading")
    inc = (dim_float(dim, "incidence_near") + dim_float(dim, "incidence_far")) / 2
    return heading, inc
