"""Presentation-grade figures: geographic maps with hillshade, landmarks, AOI, epicentres and transects."""

from __future__ import annotations

import os
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from . import config as cfg

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": False,
                     "image.interpolation": "nearest"})

FRINGE_CM = 2.7732  # λ/2 for Sentinel-1 C-band (5.5465763 cm)


@lru_cache
def aoi_polygon():
    """AOI from ``data/area_interes_grupo4.shp`` (EPSG:3857, bare .shp) in WGS84."""
    import geopandas as gpd
    os.environ["SHAPE_RESTORE_SHX"] = "YES"
    g = gpd.read_file(cfg.AOI_SHP)
    if g.crs is None:
        g = g.set_crs(3857)
    return g.to_crs(4326).geometry.iloc[0]


def hillshade(elevation: np.ndarray) -> np.ndarray:
    """Hillshade of the DEM (NaN where there is no data, so the sea stays blank)."""
    z = np.nan_to_num(elevation, nan=0.0)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=0.02, dx=1, dy=1)
    return np.where(np.isfinite(elevation), hs, np.nan)


def map_axes(title: str, figsize=(12, 5.2), ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure
    ax.set_title(title)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.radians(10.45)))
    return fig, ax


def show(ax, array, extent, cmap, vmin=None, vmax=None, label="", background=None, alpha=1.0, cbar=True, shrink=0.85):
    if background is not None:
        ax.imshow(background, extent=extent, cmap="gray", vmin=0, vmax=1, alpha=0.55)
    im = ax.imshow(array, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha)
    if cbar:
        ax.figure.colorbar(im, ax=ax, shrink=shrink, label=label, pad=0.01)
    return im


def decorate(ax, places=True, aoi=True, events=None, transects=None, zones=None, reference=True, fontsize=8, extent=None):
    if extent is not None:
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    inside = lambda lo, la: x0 <= lo <= x1 and y0 <= la <= y1
    if zones:
        for name, (la0, la1, lo0, lo1) in zones.items():
            ax.add_patch(plt.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec="0.25", lw=0.8, ls=":"))
    if reference:
        name, (la0, la1, lo0, lo1) = cfg.REFERENCE_ZONE
        ax.add_patch(plt.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec="k", lw=1.4, ls="--"))
        if inside(lo0, la1):
            ax.annotate("reference", (lo0, la1), xytext=(0, 3), textcoords="offset points", fontsize=fontsize, style="italic")
    if aoi:
        poly = aoi_polygon()
        ax.plot(*poly.exterior.xy, color="#ff7f0e", lw=1.6, label="Group 4 AOI")
    if places:
        for name, (lo, la) in cfg.PLACES.items():
            if inside(lo, la):
                ax.plot(lo, la, "o", ms=3.5, mfc="white", mec="k", mew=0.7)
                ax.annotate(name, (lo, la), xytext=cfg.LABEL_OFFSETS.get(name, (3, 3)), textcoords="offset points", fontsize=fontsize,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    if events is not None:
        for _, e in events.iterrows():
            if inside(e.lon, e.lat):
                ax.plot(e.lon, e.lat, marker="*", ms=16 if e.Magnitude >= 7 else 10, mfc="gold", mec="k", mew=0.8, ls="none")
                ax.annotate(f"M{e.Magnitude:.1f}", (e.lon, e.lat), xytext=(6, -10), textcoords="offset points",
                            fontsize=fontsize, weight="bold")
    if transects:
        for name, ((lo0, la0), (lo1, la1)) in transects.items():
            ax.plot([lo0, lo1], [la0, la1], color="k", lw=1.2)
            ax.annotate(name.split()[0], (lo1, la1), xytext=(3, 3), textcoords="offset points", fontsize=fontsize, weight="bold")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def valid_extent(res, pad=0.02):
    """Bounding box of valid pixels (trims the empty margins of the terrain-corrected product)."""
    v = res.valid
    rows, cols = np.where(v.any(1))[0], np.where(v.any(0))[0]
    lon, lat = res.grid.lon, res.grid.lat
    return [lon[cols[0]] - pad, lon[cols[-1]] + pad, lat[rows[-1]] - pad, lat[rows[0]] + pad]


def save(fig, name: str):
    if cfg.SAVE_FIGURES:
        fig.savefig(cfg.FIGURES / f"{name}.png", bbox_inches="tight")
    return fig
