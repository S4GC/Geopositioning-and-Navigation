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

# Colour conventions (chosen by comparing candidate colormaps with the reference figures, see the notebook §0):
# * Displacement / distance maps: ``RdYlBu`` (mean CIELAB ΔE 14.5 against the NASA Earth Observatory colour bar,
#   versus 21.7 for RdBu and 45.3 for twilight_shifted). It is oriented so that blue = positive LOS = motion toward
#   the ascending Sentinel-1 satellite, which for this strike-slip event is essentially westward motion, the same
#   meaning blue has on the NASA map (blue = west). Every displacement map uses the same limits.
# * Wrapped phase: ``hsv``, the cyclic colormap whose hue distribution best matches the group's fringe image
#   (``InSAR.jpg``; Jensen-Shannon divergence 0.033 vs 0.056 for gist_rainbow, which is also not cyclic).
# * Coherence (``gray``/``magma``) and elevation (``terrain``) keep their own colormaps.
DISP_CMAP = "RdYlBu"
DISP_VMIN, DISP_VMAX = -50.0, 50.0
DISP_LABEL = "LOS (cm) · + toward satellite (≈ west)"
PHASE_CMAP = "hsv"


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


def show(ax, array, extent, cmap, vmin=None, vmax=None, label="", background=None, alpha=1.0, cbar=True, shrink=0.85,
         minmax=True, fmt="{:+.1f}"):
    """Image on a map with an optional colour bar.

    The colour bar marks the actual minimum and maximum of the displayed (finite) values with a line, and writes them
    at its ends; values beyond ``vmin``/``vmax`` are flagged with an extension triangle and "(off scale)".
    """
    if background is not None:
        ax.imshow(background, extent=extent, cmap="gray", vmin=0, vmax=1, alpha=0.55)
    im = ax.imshow(array, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha)
    if cbar:
        fin = np.asarray(array, dtype=float)
        fin = fin[np.isfinite(fin)]
        lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (np.nan, np.nan)
        v0, v1 = im.norm.vmin, im.norm.vmax
        extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[(lo < v0, hi > v1)]
        cb = ax.figure.colorbar(im, ax=ax, shrink=shrink, label=label, pad=0.01, extend=extend)
        if minmax and fin.size:
            mark_minmax(cb, lo, hi, fmt)
    return im


def mark_minmax(cb, lo: float, hi: float, fmt: str = "{:+.1f}"):
    """Draw the data minimum and maximum on a vertical colour bar and label them at its ends."""
    v0, v1 = cb.mappable.norm.vmin, cb.mappable.norm.vmax
    for val, tag, y, va in ((hi, "max", 1.0, "bottom"), (lo, "min", 0.0, "top")):
        inside = v0 <= val <= v1
        if inside:
            cb.ax.axhline(val, color="k", lw=2.2)
            cb.ax.axhline(val, color="w", lw=0.8)
        cb.ax.annotate(f"{tag} {fmt.format(val)}" + ("" if inside else " (off scale)"), (0.5, y), xycoords="axes fraction",
                       xytext=(0, 9 if tag == "max" else -9), textcoords="offset points", ha="center", va=va, fontsize=7,
                       annotation_clip=False)


def show_disp(ax, array_cm, extent, background=None, label=DISP_LABEL, **kw):
    """Displacement map with the project-wide colormap and limits (identical on every displacement figure)."""
    return show(ax, array_cm, extent, DISP_CMAP, DISP_VMIN, DISP_VMAX, label, background=background, **kw)


def map_events(events=None):
    """Earthquake markers drawn on the maps, as a DataFrame (Label, Magnitude, lat, lon, Source).

    ``cfg.USE_NASA_MAP_EPICENTERS = True``: only the two NASA Earth Observatory map positions (``cfg.NASA_MAP_EPICENTERS``).
    ``False``: the catalogue events passed in (reviewed USGS ComCat), labelled by magnitude.
    """
    import pandas as pd
    if cfg.USE_NASA_MAP_EPICENTERS:
        df = pd.DataFrame.from_dict(cfg.NASA_MAP_EPICENTERS, orient="index")
        df["Source"] = "NASA Earth Observatory map (approximate, not instrumental)"
        return df.rename_axis("Marker")
    if events is None:
        return None
    df = events.copy()
    df["Label"] = df.Magnitude.map(lambda m: f"Mw {m:.1f}")
    df["Source"] = "USGS ComCat (" + df.get("Review status", "reviewed").astype(str) + ")"
    return df


def decorate(ax, places=True, aoi=True, events=None, transects=None, zones=None, reference=True, fontsize=8, extent=None,
             superseded=False):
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
    markers = map_events(events) if events is not None else None
    if markers is not None:
        nasa = cfg.USE_NASA_MAP_EPICENTERS
        for _, e in markers.iterrows():
            if inside(e.lon, e.lat):
                ax.plot(e.lon, e.lat, marker="*", ms=16 if e.Magnitude >= 7 else 10, mfc="gold", mec="k", mew=0.8, ls="none")
                dy = (4 if e.Magnitude >= 7.5 else -11) if nasa else -10       # the two NASA markers are only ~14 km apart
                ax.annotate(e.Label, (e.lon, e.lat), xytext=(7, dy), textcoords="offset points", fontsize=fontsize, weight="bold")
    if superseded and not cfg.USE_NASA_MAP_EPICENTERS:
        q = cfg.EARLY_AUTOMATIC_MAINSHOCK
        if inside(q["lon"], q["lat"]):
            ax.plot(q["lon"], q["lat"], marker="*", ms=12, mfc="none", mec="0.35", mew=1.0, ls="none")
            ax.annotate("early automatic\nlocation (superseded)", (q["lon"], q["lat"]), xytext=(6, 4), textcoords="offset points",
                        fontsize=fontsize - 1, color="0.3", style="italic")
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


# ------------------------------------------------------------------------------------------------
# Colormap choice: quantitative match with the reference figures
# ------------------------------------------------------------------------------------------------
def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    a = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = a @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def match_displacement_cmap(image, bar_rows=(1016, 1030), bar_cols=(472, 979),
                            candidates=("RdYlBu", "RdBu", "PuOr", "coolwarm", "Spectral", "BrBG", "twilight_shifted", "bwr", "seismic")):
    """Mean CIELAB ΔE between the NASA EO colour bar (pixels sampled along its length) and each candidate colormap,
    in both orientations. Lower is closer (ΔE ≈ 2 is a just-noticeable difference)."""
    import matplotlib as mpl
    import pandas as pd
    from PIL import Image as PILImage
    im = np.asarray(PILImage.open(image).convert("RGB")) / 255
    bar = im[bar_rows[0]:bar_rows[1], bar_cols[0]:bar_cols[1]].mean(0)
    ref = _srgb_to_lab(bar)
    x = np.linspace(0, 1, len(bar))
    rows = []
    for c in candidates:
        cm = mpl.colormaps[c]
        for orient, xs in (("as is", x), ("reversed", 1 - x)):
            rows.append({"Colormap": c, "Orientation vs NASA (blue → red)": orient,
                         "Mean ΔE (CIELAB)": float(np.mean(np.linalg.norm(_srgb_to_lab(cm(xs)[:, :3]) - ref, axis=1)))})
    return pd.DataFrame(rows).sort_values("Mean ΔE (CIELAB)").drop_duplicates("Colormap").set_index("Colormap")


def match_phase_cmap(image, candidates=("hsv", "gist_rainbow", "rainbow", "turbo", "jet", "twilight", "twilight_shifted")):
    """Compare the hue distribution of the coloured pixels of a fringe image with that of each candidate colormap.

    A wrapped phase is close to uniformly distributed, so the image's hue histogram should resemble the colormap's.
    Hue is used (not full colour) because the reference rendering is desaturated by speckle and blending, which
    would otherwise favour pastel colormaps. Also reports whether the colormap is cyclic (−π and +π share a colour).
    """
    import matplotlib as mpl
    import pandas as pd
    from matplotlib.colors import rgb_to_hsv
    from PIL import Image as PILImage
    px = (np.asarray(PILImage.open(image).convert("RGB")) / 255).reshape(-1, 3)
    px = px[(px.max(1) - px.min(1)) > 0.25]
    bins = np.linspace(0, 1, 37)
    p = np.histogram(rgb_to_hsv(px)[:, 0], bins)[0] + 1e-9
    p /= p.sum()
    rows = []
    for c in candidates:
        rgb = mpl.colormaps[c](np.linspace(0, 1, 2048))[:, :3]
        hsv = rgb_to_hsv(rgb)
        q = np.histogram(hsv[hsv[:, 1] > 0.15, 0], bins)[0] + 1e-9
        q /= q.sum()
        m = (p + q) / 2
        js = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
        rows.append({"Colormap": c, "Hue Jensen-Shannon divergence": float(js),
                     "Cyclic (|rgb(0) − rgb(1)| < 0.1)": bool(np.linalg.norm(rgb[0] - rgb[-1]) < 0.1)})
    return pd.DataFrame(rows).sort_values("Hue Jensen-Shannon divergence").set_index("Colormap")
