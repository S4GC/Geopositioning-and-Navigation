"""Raster I/O: ENVI bands written by SNAP/SNAPHU, geographic grids and GeoTIFF export."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _hdr(img: Path) -> dict[str, str]:
    text = Path(img).with_suffix(".hdr").read_text(errors="ignore")
    return {k.strip().lower(): v.strip() for k, v in re.findall(r"^\s*([\w ]+?)\s*=\s*(.+?)\s*$", text, re.M)}


_DTYPES = {"1": "u1", "2": "i2", "3": "i4", "4": "f4", "5": "f8", "12": "u2", "13": "u4"}


def read_envi(img: Path, byte_order: str | None = None) -> np.ndarray:
    """Read a single-band ENVI raster honouring data type and byte order from its ``.hdr``.

    ``byte_order`` ("<" or ">") overrides the header: SNAP 14 writes the SNAPHU input files in native
    little-endian order but labels them ``byte order = 1`` (big-endian).
    """
    h = _hdr(img)
    endian = byte_order or (">" if h.get("byte order", "0") == "1" else "<")
    dtype = np.dtype(endian + _DTYPES.get(h.get("data type", "4"), "f4"))
    a = np.fromfile(img, dtype=dtype).reshape(int(h["lines"]), int(h["samples"]))
    return a.astype(np.float32)


@dataclass
class GeoRaster:
    data: dict[str, np.ndarray]
    transform: list[float]   # a, b, c, d, x0, y0 (IMAGE_TO_MODEL_TRANSFORM, degrees)
    shape: tuple[int, int]

    @property
    def extent(self) -> list[float]:
        a, _, _, d, x0, y0 = self.transform
        nl, ns = self.shape
        return [x0, x0 + ns * a, y0 + nl * d, y0]

    @property
    def lon(self) -> np.ndarray:
        a, x0 = self.transform[0], self.transform[4]
        return x0 + (np.arange(self.shape[1]) + 0.5) * a

    @property
    def lat(self) -> np.ndarray:
        d, y0 = self.transform[3], self.transform[5]
        return y0 + (np.arange(self.shape[0]) + 0.5) * d

    def index(self, lon: float, lat: float) -> tuple[int, int]:
        a, _, _, d, x0, y0 = self.transform
        return int((lat - y0) / d), int((lon - x0) / a)

    def window(self, lat_min, lat_max, lon_min, lon_max) -> tuple[slice, slice]:
        r0, c0 = self.index(lon_min, lat_max)
        r1, c1 = self.index(lon_max, lat_min)
        r0, r1 = sorted((max(r0, 0), min(r1 + 1, self.shape[0])))
        c0, c1 = sorted((max(c0, 0), min(c1 + 1, self.shape[1])))
        return slice(r0, r1), slice(c0, c1)

    def mask_box(self, lat_min, lat_max, lon_min, lon_max) -> np.ndarray:
        m = np.zeros(self.shape, bool)
        m[self.window(lat_min, lat_max, lon_min, lon_max)] = True
        return m

    def sample(self, name: str, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Nearest-neighbour sampling of a band at geographic points (NaN outside)."""
        return self.sample_array(self.data[name], lon, lat)

    def sample_array(self, array: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Nearest-neighbour sampling of any array on this grid at geographic points (NaN outside)."""
        a, _, _, d, x0, y0 = self.transform
        r = np.floor((np.asarray(lat) - y0) / d).astype(int)
        c = np.floor((np.asarray(lon) - x0) / a).astype(int)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        out = np.full(r.shape, np.nan, np.float32)
        out[ok] = array[r[ok], c[ok]]
        return out


def read_dim(dim: Path, bands: dict[str, str]) -> GeoRaster:
    """Read bands of a geocoded SNAP product. ``bands`` maps a short name to a substring of the band file name.

    SNAP's no-data value (0) becomes NaN.
    """
    dim = Path(dim)
    t = [float(x) for x in re.search(r"<IMAGE_TO_MODEL_TRANSFORM>([^<]+)", dim.read_text(errors="ignore")).group(1).split(",")]
    files = sorted(dim.with_suffix(".data").glob("*.img"))
    data = {}
    for short, key in bands.items():
        f = next((x for x in files if key in x.name), None)
        if f is None:
            raise KeyError(f"No band matching '{key}' in {dim.name}: {[x.name for x in files]}")
        a = read_envi(f)
        a[a == 0] = np.nan
        data[short] = a
    shape = next(iter(data.values())).shape
    return GeoRaster(data, t, shape)


def write_geotiff(path: Path, array: np.ndarray, transform: list[float], nodata: float = np.nan, description: str = "") -> Path:
    """Write a float32 GeoTIFF in EPSG:4326 (deflate-compressed)."""
    import rasterio
    from rasterio.transform import Affine
    a, b, c, d, x0, y0 = transform
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
                       dtype="float32", crs="EPSG:4326", transform=Affine(a, c, x0, b, d, y0), nodata=nodata,
                       compress="deflate", predictor=3, tiled=True) as dst:
        dst.write(array.astype(np.float32), 1)
        if description:
            dst.set_band_description(1, description)
    return path


def read_geotiff(path: Path):
    """Return (array, extent [lon0, lon1, lat0, lat1]) from a GeoTIFF in EPSG:4326."""
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None and np.isfinite(src.nodata):
            a[a == src.nodata] = np.nan
        b = src.bounds
        return a, [b.left, b.right, b.bottom, b.top], src.transform
