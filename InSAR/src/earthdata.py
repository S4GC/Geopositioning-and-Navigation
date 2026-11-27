"""NASA Earthdata access: login test, CMR search and partial (HTTP range) reads of NISAR GUNW products.

Credentials come from ``EARTHDATA_USERNAME`` / ``EARTHDATA_PASSWORD`` (environment or ``InSAR/.env``). They are sent
only to the Earthdata Login host (``urs.earthdata.nasa.gov``) during the OAuth redirect; the data host then serves the
file through a short-lived signed URL, which is read with HTTP ``Range`` requests. Only the HDF5 datasets that are
needed are fetched (a few tens of MB instead of the ~2.2 GB product), and the extracted subsets are cached as GeoTIFFs
in ``proceso/literature/nisar_gunw/`` so the notebook never downloads them twice.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from . import config as cfg

URS_HOST = "urs.earthdata.nasa.gov"
CMR = "https://cmr.earthdata.nasa.gov/search"
HEADERS = {"User-Agent": "insar-validation-script"}
CACHE = cfg.LITERATURE / "nisar_gunw"

# Collections checked for independent validation data over the processing region (concept ids at ASF DAAC).
COLLECTIONS = {
    "NISAR L2 GUNW provisional": "C2854335566-ASF",
    "NISAR L2 GUNW (validated)": "C3622247503-ASF",
    "NISAR Urgent Response L2": "C2887502657-ASF",
    "ARIA Sentinel-1 GUNW": "C2859376221-ASF",
    "OPERA DISP-S1": "C3294057315-ASF",
}

# NISAR provisional GUNW products spanning the 24 June 2026 doublet (same pairs as the NASA ImageServer layers).
NISAR_GUNW = {
    "A162 asc 13-25 Jun": ["NISAR_L2_PR_GUNW_022_162_A_006_023_4000_SH_20260613T100623_20260613T100657_20260625T100622_20260625T100656_P05023_N_F_J_001",
                           "NISAR_L2_PR_GUNW_022_162_A_007_023_4000_SH_20260613T100656_20260613T100731_20260625T100655_20260625T100730_P05023_N_F_J_001"],
    "A61 asc 18-30 Jun": ["NISAR_L2_PR_GUNW_023_061_A_007_024_4000_SH_20260618T095836_20260618T095911_20260630T095835_20260630T095910_P05023_N_F_J_001"],
    "D54 desc 17-29 Jun": ["NISAR_L2_PR_GUNW_023_054_D_083_024_4000_SH_20260617T230235_20260617T230310_20260629T230235_20260629T230309_P05023_N_F_J_001"],
}
GUNW_URL = "https://nisar.asf.earthdatacloud.nasa.gov/NISAR/NISAR_L2_GUNW_PROVISIONAL_V1/{g}/{g}.h5"


# ------------------------------------------------------------------------------------------------
# Authentication
# ------------------------------------------------------------------------------------------------
def credentials() -> tuple[str, str] | None:
    from .download_s1 import _credentials
    return _credentials("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD")


class EarthdataSession(requests.Session):
    """Session that sends Basic credentials to Earthdata Login only, never to the data or S3 hosts."""

    def __init__(self, creds: tuple[str, str]):
        super().__init__()
        self.auth = creds
        self.headers.update(HEADERS)

    def rebuild_auth(self, prepared, response):
        if urlparse(prepared.url).hostname == URS_HOST:
            prepared.prepare_auth(self.auth)
        else:
            prepared.headers.pop("Authorization", None)


def session() -> EarthdataSession:
    creds = credentials()
    if not creds:
        raise RuntimeError("Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD (environment or InSAR/.env).")
    s = EarthdataSession(creds)
    s.auth = creds
    return s


def _signed_url(s: requests.Session, url: str) -> tuple[str, requests.Response]:
    """Follow the Earthdata OAuth redirects for ``url`` and return the final (signed) data URL."""
    r = s.get(url, headers={"Range": "bytes=0-1023"}, stream=True, timeout=120, allow_redirects=True)
    r.close()
    return r.url, r


def login_test(url: str | None = None, cached: bool = True) -> dict:
    """Authenticate against Earthdata Login and read the first kB of a protected NISAR file. No secret is returned.

    With ``cached=True`` the last successful result (``proceso/literature/earthdata_login_test.json``) is returned
    when it exists, so notebook runs do not depend on the network; ``cached=False`` always tests live.
    """
    cache = cfg.LITERATURE / "earthdata_login_test.json"
    if cached and cache.is_file():
        return json.loads(cache.read_text())
    url = url or GUNW_URL.format(g=NISAR_GUNW["A61 asc 18-30 Jun"][0])
    out = {"Credentials found": credentials() is not None, "Protected file": url.rsplit("/", 1)[-1][:60] + "…"}
    if not out["Credentials found"]:
        return out
    t0 = time.time()
    s = session()
    final, r = _signed_url(s, url)
    hops = [urlparse(h.url).hostname for h in r.history] + [urlparse(final).hostname]
    out.update({"HTTP status": r.status_code, "Authenticated": r.status_code in (200, 206),
                "Redirect chain (hosts)": " → ".join(dict.fromkeys(hops)),
                "Range request honoured": r.status_code == 206,
                "File size (MB)": round(int(r.headers.get("Content-Range", "/0").split("/")[-1] or 0) / 1e6, 1),
                "Seconds": round(time.time() - t0, 1),
                "Tested (UTC)": pd.Timestamp.now("UTC").isoformat(timespec="seconds")})
    if out.get("Authenticated"):
        cache.write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------
# CMR search
# ------------------------------------------------------------------------------------------------
def cmr_inventory(bbox=(-68.9, 10.0, -66.2, 10.95), temporal=("2026-06-01T00:00:00Z", "2026-07-15T00:00:00Z"),
                  refresh: bool = False) -> pd.DataFrame:
    """Granules of the validation collections over ``bbox`` (no account needed), cached as JSON."""
    cache = cfg.LITERATURE / "earthdata_cmr_inventory.json"
    if refresh or not cache.is_file():
        rows = []
        for name, cid in COLLECTIONS.items():
            r = requests.get(f"{CMR}/granules.json", headers=HEADERS, timeout=120,
                             params={"collection_concept_id": cid, "bounding_box": ",".join(map(str, bbox)),
                                     "temporal": ",".join(temporal), "page_size": 200})
            r.raise_for_status()
            for e in r.json()["feed"]["entry"]:
                rows.append({"Collection": name, "Granule": e["title"], "Start": e.get("time_start", "")[:19],
                             "End": e.get("time_end", "")[:19], "Size (MB)": round(float(e.get("granule_size") or 0), 1)})
            if not any(r["Collection"] == name for r in rows):
                rows.append({"Collection": name, "Granule": "(none over the region)", "Start": "", "End": "", "Size (MB)": 0.0})
        cache.write_text(json.dumps({"retrieved_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "rows": rows}, indent=1))
    return pd.DataFrame(json.loads(cache.read_text())["rows"])


def inventory_summary(inv: pd.DataFrame) -> pd.DataFrame:
    """One row per collection: number of granules and whether any of them spans 24 June 2026 22:05 UTC."""
    event = pd.Timestamp("2026-06-24T22:05:00")
    rows = []
    for name, g in inv.groupby("Collection", sort=False):
        g = g[g.Granule != "(none over the region)"]
        prods = g[g.Granule.str.contains("GUNW|DISP", regex=True)]
        ref = pd.to_datetime(prods.Granule.str.extract(r"_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{8}T\d{6})")[0], format="%Y%m%dT%H%M%S", errors="coerce")
        sec = pd.to_datetime(prods.Granule.str.extract(r"_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{8}T\d{6})")[1], format="%Y%m%dT%H%M%S", errors="coerce")
        aria = prods.Granule.str.extract(r"tops-(\d{8})_(\d{8})-(\d{6})")
        ref = ref.fillna(pd.to_datetime(aria[1] + aria[2], format="%Y%m%d%H%M%S", errors="coerce"))
        sec = sec.fillna(pd.to_datetime(aria[0] + aria[2], format="%Y%m%d%H%M%S", errors="coerce"))
        cos = int(((ref < event) & (sec > event)).sum())
        rows.append({"Collection": name, "Granules over region (Jun–mid Jul 2026)": len(g),
                     "Interferograms spanning the doublet": cos,
                     "Typical size (MB)": round(float(g["Size (MB)"].median()), 0) if len(g) else 0})
    return pd.DataFrame(rows).set_index("Collection")


# ------------------------------------------------------------------------------------------------
# Partial reads of HDF5 products over HTTP
# ------------------------------------------------------------------------------------------------
class RangeFile:
    """Read-only, block-cached file object over HTTP ``Range`` requests (enough for ``h5py.File``)."""

    def __init__(self, s: requests.Session, url: str, block: int = 4 * 2 ** 20):
        self.s, self.url, self.block = s, url, block
        self._refresh()
        self.pos, self.cache, self.fetched = 0, {}, 0

    def _refresh(self):
        self.signed, r = _signed_url(self.s, self.url)
        if r.status_code not in (200, 206):
            raise RuntimeError(f"Earthdata access failed: HTTP {r.status_code}")
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.t_signed = time.time()

    def _get_block(self, i: int) -> bytes:
        if i not in self.cache:
            if time.time() - self.t_signed > 2400:          # signed URLs are short-lived
                self._refresh()
            a, b = i * self.block, min((i + 1) * self.block, self.size) - 1
            for attempt in range(5):
                r = requests.get(self.signed, headers={"Range": f"bytes={a}-{b}", **HEADERS}, timeout=120)
                if r.status_code == 206:
                    break
                if r.status_code == 403:
                    self._refresh()
                time.sleep(2 * (attempt + 1))
            r.raise_for_status()
            self.cache[i] = r.content
            self.fetched += len(r.content)
        return self.cache[i]

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out, end = bytearray(), self.pos + n
        while self.pos < end:
            i, off = divmod(self.pos, self.block)
            chunk = self._get_block(i)[off: off + end - self.pos]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def close(self):
        self.cache.clear()


GRID = "/science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram"
RADARGRID = "/science/LSAR/GUNW/metadata/radarGrid"


def _subset_gunw(h5, bbox) -> dict:
    """Unwrapped phase, coherence, connected components and LOS unit vector over ``bbox`` (lon/lat) from an open GUNW."""
    from pyproj import Transformer
    pol = next(iter(k for k in h5[GRID] if k in ("HH", "VV", "HV", "VH")))
    g = h5[f"{GRID}/{pol}"]
    epsg = int(h5[f"{GRID}/projection"][()])
    x, y = h5[f"{GRID}/xCoordinates"][()], h5[f"{GRID}/yCoordinates"][()]
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    ci = np.where((x >= min(xs)) & (x <= max(xs)))[0]
    ri = np.where((y >= min(ys)) & (y <= max(ys)))[0]
    if ci.size == 0 or ri.size == 0:
        return {}
    rs, cs = slice(ri.min(), ri.max() + 1), slice(ci.min(), ci.max() + 1)
    out = {"epsg": epsg, "x": x[cs], "y": y[rs], "pol": pol,
           "unwrapped_phase": g["unwrappedPhase"][rs, cs].astype(np.float32),
           "coherence": g["coherenceMagnitude"][rs, cs].astype(np.float32),
           "connected_components": g["connectedComponents"][rs, cs].astype(np.int32),
           "ionosphere_phase": g["ionospherePhaseScreen"][rs, cs].astype(np.float32)}
    # LOS unit vector (ground -> satellite, ENU east/north components) from the metadata cube at the lowest height
    # layer, interpolated onto the subset grid. The up component follows from |u| = 1.
    rg = h5[RADARGRID]
    rx, ry = rg["xCoordinates"][()], rg["yCoordinates"][()]
    hidx = int(np.argmin(np.abs(rg["heightAboveEllipsoid"][()] - 500))) if "heightAboveEllipsoid" in rg else 0   # ~mean terrain
    from scipy.interpolate import RegularGridInterpolator
    X, Y = np.meshgrid(out["x"], out["y"])
    for comp in ("losUnitVectorX", "losUnitVectorY", "incidenceAngle"):
        if comp in rg:
            cube = rg[comp][hidx].astype(np.float64)
            f = RegularGridInterpolator((ry[::-1], rx), cube[::-1], bounds_error=False, fill_value=np.nan)
            out[comp] = f(np.c_[Y.ravel(), X.ravel()]).reshape(X.shape).astype(np.float32)
    ident = h5["/science/LSAR/identification"]
    dec = lambda v: v.decode() if isinstance(v, bytes) else str(v)
    out["meta"] = {k: dec(ident[k][()]) for k in ("referenceZeroDopplerStartTime", "secondaryZeroDopplerStartTime",
                                                   "orbitPassDirection", "lookDirection", "trackNumber", "frameNumber",
                                                   "productVersion", "processingType") if k in ident}
    out["meta"]["wavelength_m"] = str(299792458.0 / float(h5["/science/LSAR/GUNW/grids/frequencyA/centerFrequency"][()]))
    out["meta"]["los_height_m"] = str(float(rg["heightAboveEllipsoid"][hidx])) if "heightAboveEllipsoid" in rg else ""
    return out


def nisar_gunw(layer: str, bbox=(-68.90, 10.00, -66.20, 10.95), refresh: bool = False) -> list[Path]:
    """Extract (once) the NISAR GUNW subsets of ``layer`` over ``bbox`` into GeoTIFFs; return their paths."""
    import h5py
    import rasterio
    from rasterio.transform import from_origin
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = []
    for g in NISAR_GUNW[layer]:
        tif = CACHE / f"{g[:60]}_{g[-28:]}.tif"
        if tif.is_file() and not refresh:
            paths.append(tif)
            continue
        f = RangeFile(session(), GUNW_URL.format(g=g))
        with h5py.File(f, "r") as h5:
            sub = _subset_gunw(h5, bbox)
        if not sub:
            continue
        bands = ["unwrapped_phase", "coherence", "connected_components", "ionosphere_phase", "losUnitVectorX", "losUnitVectorY", "incidenceAngle"]
        bands = [b for b in bands if b in sub]
        dx, dy = float(sub["x"][1] - sub["x"][0]), float(sub["y"][1] - sub["y"][0])
        transform = from_origin(sub["x"][0] - dx / 2, sub["y"][0] - dy / 2, dx, -dy) if dy < 0 else None
        with rasterio.open(tif, "w", driver="GTiff", width=sub["x"].size, height=sub["y"].size, count=len(bands),
                           dtype="float32", crs=f"EPSG:{sub['epsg']}", transform=transform, compress="deflate",
                           nodata=np.nan) as dst:
            for k, b in enumerate(bands, 1):
                dst.write(sub[b].astype(np.float32), k)
                dst.set_band_description(k, b)
            dst.update_tags(**sub["meta"], layer=layer, granule=g, bytes_fetched=str(f.fetched),
                            retrieved_utc=pd.Timestamp.now("UTC").isoformat(timespec="seconds"))
        paths.append(tif)
    return paths
