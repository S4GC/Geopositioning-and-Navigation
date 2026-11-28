"""Publication figures and numbers for the report, generated from the cached products of the InSAR pipeline.

Run from anywhere (no SAR processing, no download; ~3 min):

    ../.venv/bin/python InSAR_Project/scripts/figures/fig_insar.py          # from InSAR/

It imports the ``src`` package of the parent ``InSAR/`` folder, reads the terrain-corrected products of the four
pairs in ``proceso/pairs/``, the cached NISAR GUNW subsets and literature files, and writes
``InSAR_Project/figures/insar/*.pdf`` plus ``InSAR_Project/figures/insar/numbers.json`` (every value quoted in the
text). Colour conventions follow the notebook: displacement ``RdYlBu`` with fixed limits ±50 cm (blue = toward the
satellite ≈ westward), wrapped phase ``hsv``, coherence ``gray``. Epicentres are the reviewed USGS solutions.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]                 # InSAR_Project/
INSAR = PROJECT.parent                    # InSAR/ (holds src/ and proceso/)
sys.path.insert(0, str(INSAR))

from src import analysis as an, config as cfg, metadata as md, pipeline, plotting as pl, validation as val  # noqa: E402

OUT = PROJECT / "figures" / "insar"
OUT.mkdir(parents=True, exist_ok=True)
cfg.USE_NASA_MAP_EPICENTERS = False       # report maps: reviewed USGS epicentres (NASA-map positions only in Fig. 1)
cfg.SAVE_FIGURES = False

plt.style.use(HERE.parent / "volta.mplstyle")
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.grid": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.labelweight": "normal", "savefig.dpi": 300,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "image.interpolation": "nearest"})
FS = 5.5                                  # font size of map annotations
W2, W1 = 7.16, 3.5                        # IEEE two-column / one-column widths (in)
NUM: dict = {}


# ------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------
def block(a: np.ndarray, f: int, how: str = "mean") -> np.ndarray:
    """NaN-aware f×f block reduction (display only). ``how="phase"`` averages unit phasors."""
    if f <= 1:
        return a
    r, c = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:r, :c].reshape(r // f, f, c // f, f)
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        if how == "phase":
            z = np.exp(1j * b)
            return np.angle(np.nanmean(np.where(np.isfinite(b), z, np.nan), axis=(1, 3)))
        return np.nanmean(b, axis=(1, 3))


def extent_of(res, f):
    lon, lat = res.grid.lon, res.grid.lat
    dlon, dlat = abs(lon[1] - lon[0]) * f, abs(lat[1] - lat[0]) * f
    n_r, n_c = res.grid.shape[0] // f, res.grid.shape[1] // f
    return [lon[0] - dlon / 2 / f, lon[0] + n_c * dlon, lat[0] - n_r * dlat, lat[0] + dlat / 2 / f]


def show(ax, full, res, cmap, vmin, vmax, label, f=3, how="mean", bg=None, fmt="{:+.1f}", cbar=True, shrink=0.9):
    """Block-reduced image; the colour bar marks the full-resolution min/max (as in the notebook)."""
    ext = extent_of(res, f)
    if bg is not None:
        ax.imshow(block(bg, f), extent=ext, cmap="gray", vmin=0, vmax=1, alpha=0.5)
    im = ax.imshow(block(full, f, how), extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
    if cbar:
        fin = full[np.isfinite(full)]
        lo, hi = float(fin.min()), float(fin.max())
        ext_ = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[(lo < vmin, hi > vmax)]
        cb = ax.figure.colorbar(im, ax=ax, shrink=shrink, pad=0.01, extend=ext_, aspect=14)
        cb.set_label(label, fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        for val_, tag, y in ((hi, "max", 1.0), (lo, "min", 0.0)):
            inside = vmin <= val_ <= vmax
            if inside:
                cb.ax.axhline(val_, color="k", lw=1.6)
                cb.ax.axhline(val_, color="w", lw=0.5)
            cb.ax.annotate(f"{tag} {fmt.format(val_)}" + ("" if inside else "*"), (0.5, y), xycoords="axes fraction",
                           xytext=(0, 6 if tag == "max" else -6), textcoords="offset points", ha="center",
                           va="bottom" if tag == "max" else "top", fontsize=5, annotation_clip=False)
    return im


def map_ax(ax, title, extent):
    ax.set_title(title, fontsize=7.5)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians(10.45)))
    ax.tick_params(labelsize=5.5, length=2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5)); ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.1f}°W"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}°N"))


def deco(ax, extent, **kw):
    kw.setdefault("fontsize", FS)
    pl.decorate(ax, events=EVENTS, extent=extent, **kw)
    for ln in ax.lines:                                   # scale the notebook's screen-sized symbols to print size
        if ln.get_marker() == "*":
            ln.set_markersize(ln.get_markersize() * 0.5); ln.set_markeredgewidth(0.5)
        elif ln.get_marker() == "o":
            ln.set_markersize(2.5)
        elif ln.get_color() in ("#ff7f0e", "k"):
            ln.set_linewidth(0.8 if ln.get_color() == "#ff7f0e" else 0.6)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("  wrote", name)


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
print("Loading cached products ...")
EVENTS = val.usgs_events()
R = {p: an.load_pair(p) for p in ("BC", "AD", "AB", "CD")}
CAL = {p: an.calibrate(r) for p, r in R.items()}
res = R["BC"]
HEADING, _ = md.heading_and_incidence(pipeline.outputs("BC")["flt"])
HS = pl.hillshade(res.grid.data["elevation"])
EXT = pl.valid_extent(res)
ON_BC = {p: (res.los_cm if p == "BC" else an.to_common_grid(res, R[p])) for p in R}
REL_ALL = res.reliable() & np.logical_and.reduce([np.isfinite(v) for v in ON_BC.values()])

# ---- numbers: geometry, coherence, zones, noise, closure, GNSS, NISAR, geolocation ----
NUM["heading_deg"] = HEADING
NUM["geometry"] = {p: {sw: {k: v for k, v in md.interferometric_geometry(cfg.PAIRS[p].folder / f"{sw}_ifg.dim").items()
                            if isinstance(v, (int, float))} for sw in ("IW1", "IW2", "IW3")} for p in R}
NUM["calibration"] = {p: {k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in c.items()} for p, c in CAL.items()}
NUM["coherence"] = {p: an.coherence_summary(r) for p, r in R.items()}
NUM["zones"] = {p: an.zonal_statistics(r).to_dict(orient="index") for p, r in R.items()}
NUM["noise_floor"] = {p: an.noise_floor(r) for p, r in R.items()}
NUM["threshold_sensitivity"] = an.threshold_sensitivity(res).to_dict(orient="index")
NUM["elevation_regression"] = {k: {kk: float(vv) for kk, vv in f.items() if kk not in ("h", "y")}
                               for k, f in {"all": an.elevation_regression(res), "far_field": an.elevation_regression(res, an.far_field_mask(res))}.items()}
closure = ON_BC["AD"] - (ON_BC["AB"] + ON_BC["BC"] + ON_BC["CD"])
_, K_CL, REM = an.integer_cycles(closure, REL_ALL, pl.FRINGE_CM)
_, K_AD, _ = an.integer_cycles(ON_BC["AD"] - ON_BC["BC"], REL_ALL, pl.FRINGE_CM)
NUM["closure"] = {"median_abs_remainder_fringe": float(np.median(np.abs(REM[REL_ALL]))),
                  "zones_closure": an.zone_cycles(K_CL, closure, res, REL_ALL).to_dict(orient="index"),
                  "zones_ad_bc": an.zone_cycles(K_AD, ON_BC["AD"] - ON_BC["BC"], res, REL_ALL).to_dict(orient="index")}
for name, diff in {"ad_minus_bc": ON_BC["AD"] - ON_BC["BC"], "closure": closure}.items():
    coef, plane = an.fit_plane(diff, res.grid, REL_ALL)
    v, vp = diff[REL_ALL], (diff - plane)[REL_ALL]
    NUM["closure"][name] = {"median_raw": float(np.median(v)), "robust_sigma_raw": float(1.4826 * np.median(np.abs(v - np.median(v)))),
                            "median_deramped": float(np.median(vp)), "robust_sigma_deramped": float(1.4826 * np.median(np.abs(vp - np.median(vp)))),
                            **an.ramp_summary(coef)}
NUM["closure"]["r_ad_bc"] = float(np.corrcoef(ON_BC["AD"][REL_ALL], ON_BC["BC"][REL_ALL])[0, 1])
plane = an.fit_plane(ON_BC["AD"] - ON_BC["BC"], res.grid, REL_ALL)[1]
NUM["closure"]["r_ad_bc_deramped"] = float(np.corrcoef((ON_BC["AD"] - plane)[REL_ALL], ON_BC["BC"][REL_ALL])[0, 1])
NUM["gnss"] = {p: val.gnss_check(r, HEADING).drop(columns=["Location"]).to_dict(orient="index") for p, r in R.items()}
nis = val.nisar_comparison(res, HEADING)
NUM["nisar_imageserver_bc"] = nis["table"].to_dict(orient="index")
NUM["nisar_imageserver_ad"] = val.nisar_comparison(R["AD"], HEADING)["table"].to_dict(orient="index")
GUNW = val.nisar_gunw_prediction(res, HEADING)
GUNW_RAW = val.nisar_gunw_prediction(res, HEADING, ionosphere=False)
DEC = val.nisar_decomposition(GUNW, res, "A162 asc 13-25 Jun", "D54 desc 17-29 Jun", "Valencia")
DEC_RAW = val.nisar_decomposition(GUNW_RAW, res, "A162 asc 13-25 Jun", "D54 desc 17-29 Jun", "Valencia")
S1 = {"B–C": np.where(res.reliable(), res.los_cm, np.nan), "A–D": np.where(res.reliable(), ON_BC["AD"], np.nan)}
WEST = ("Valencia", "Maracay - Lake Valencia (south)", "Puerto Cabello - Moron coast", "Coastal range west (Henri Pittier)")
EAST = ("Caracas valley", "Los Teques - Altos Mirandinos", *cfg.AOI_ZONES)
WEST_T = val.relative_levels(S1 | {"NISAR A162": GUNW["single"]["A162 asc 13-25 Jun"], "NISAR D54": GUNW["single"]["D54 desc 17-29 Jun"],
                                   "NISAR asc+desc": DEC[0], "NISAR asc+desc (no iono)": DEC_RAW[0]}, res, "Valencia",
                             zones={z: cfg.ZONES[z] for z in WEST})
EAST_T = val.relative_levels(S1 | {"NISAR A61": GUNW["single"]["A61 asc 18-30 Jun"], "NISAR A61 (no iono)": GUNW_RAW["single"]["A61 asc 18-30 Jun"]},
                             res, "Caracas valley", zones={z: cfg.ZONES[z] for z in EAST})
pc = res.grid.mask_box(*cfg.ZONES["Puerto Cabello - Moron coast"])
NUM["nisar_gunw"] = {"west_rel_valencia": WEST_T.to_dict(orient="index"), "east_rel_caracas": EAST_T.to_dict(orient="index"),
                     "puerto_cabello_dE_dU": [float(np.nanmedian(DEC[1][pc])), float(np.nanmedian(DEC[2][pc]))],
                     "puerto_cabello_dE_dU_no_iono": [float(np.nanmedian(DEC_RAW[1][pc])), float(np.nanmedian(DEC_RAW[2][pc]))],
                     "meta": {k: {kk: v["meta"][0].get(kk) for kk in ("referenceZeroDopplerStartTime", "secondaryZeroDopplerStartTime", "trackNumber", "frameNumber", "productVersion", "wavelength_m")}
                              for k, v in GUNW["layers"].items()},
                     "incidence_median": {k: float(np.nanmedian(v["incidence"])) for k, v in GUNW["layers"].items()}}
geo = val.geolocation_summary(R)
NUM["geolocation"] = {k: v for k, v in geo.items() if k != "table"}
NUM["geolocation"]["sectors"] = geo["table"].to_dict(orient="records")
e_s = an.los_unit_vector(HEADING, res.grid.data["incidence"], "right")
NUM["westward_implied"] = {p: {z: float(np.nanmedian(np.where(R[p].reliable(), -R[p].los_cm / an.los_unit_vector(HEADING, R[p].grid.data["incidence"], "right")[0], np.nan)[R[p].grid.mask_box(*cfg.ZONES[z])]))
                               for z in (*cfg.AOI_ZONES, "Caracas valley", "Puerto Cabello - Moron coast")} for p in ("BC", "AD")}
NUM["los_percentiles_bc"] = {q: float(np.percentile(res.los_cm[res.reliable()], q)) for q in (0.5, 5, 50, 95, 99.5)}
NUM["rewrap"] = {p: json.loads((cfg.PAIRS[p].folder / "summary.json").read_text())["rewrap_check"] for p in R if (cfg.PAIRS[p].folder / "summary.json").is_file()}
NUM["events"] = EVENTS.reset_index().to_dict(orient="records")


# ------------------------------------------------------------------------------------------------
# Fig. 1: study area, frame and bursts, zones, epicentres (+ AOI inset)
# ------------------------------------------------------------------------------------------------
def fig_study_area():
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union
    ne = cfg.LITERATURE / "naturalearth"
    clip = box(-70.0, 9.3, -65.5, 12.8)
    land = gpd.read_file(f"zip://{ne / 'ne_10m_land.zip'}").clip(clip)
    lakes = gpd.read_file(f"zip://{ne / 'ne_10m_lakes.zip'}").clip(clip)
    B = cfg.resolve_scene("B")
    sel = md.bursts_for(B.path, cfg.PROCESSING_REGION)
    fig, (ax, az) = plt.subplots(1, 2, figsize=(W2, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    land.plot(ax=ax, color="#E6E6E6", edgecolor="k", lw=0.4, zorder=0)
    lakes.plot(ax=ax, color="white", edgecolor="k", lw=0.3, zorder=1)
    colors = {"IW1": "#1C8DBB", "IW2": "#00AA00", "IW3": "#EB5E24"}
    used_poly = {}
    for b in md.burst_footprints(B.path):
        used = b.subswath in sel and sel[b.subswath][0] <= b.index <= sel[b.subswath][1]
        x, y = b.polygon.exterior.xy
        ax.fill(x, y, color=colors[b.subswath], alpha=0.22 if used else 0.0, lw=0, zorder=2)
        ax.plot(x, y, color=colors[b.subswath], lw=0.55 if used else 0.3, alpha=0.9 if used else 0.4, zorder=3)
        if used:
            used_poly.setdefault(b.subswath, []).append(b.polygon)
    for sw, polys in used_poly.items():
        u = unary_union(polys)
        x0, y0, x1, y1 = u.bounds
        xs = {"IW1": x0 + 0.25, "IW2": (x0 + x1) / 2, "IW3": x1 - 0.15}[sw]
        ax.text(xs, y1 + 0.02, f"{sw}: bursts {sel[sw][0]}–{sel[sw][1]}", ha="center", va="bottom", fontsize=5.5, weight="bold", color=colors[sw], zorder=6)
    ax.plot(*md.footprint_polygon(B.path).exterior.xy, "k-", lw=0.9, zorder=4, label="Frame, image B (track 33, asc.)")
    ax.plot(*cfg.PROCESSING_REGION.exterior.xy, "k--", lw=0.7, zorder=4, label="Processing region")
    la0, la1, lo0, lo1 = cfg.REFERENCE_ZONE[1]
    ax.add_patch(plt.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, ec="k", lw=0.9, ls="-", zorder=5))
    poly = pl.aoi_polygon()
    ax.plot(*poly.exterior.xy, color="#EB5E24", lw=1.4, zorder=6, label="Group 4 AOI")
    cities = {"Tucacas": (-0.03, 0.0, "right", "center"), "San Felipe": (0.0, -0.04, "center", "top"),
              "Morón": (-0.03, 0.03, "right", "bottom"), "Puerto Cabello": (0.03, 0.03, "left", "bottom"),
              "Valencia": (0.0, -0.06, "center", "top"), "Maracay": (0.0, -0.04, "center", "top"), "Caracas": (0.03, -0.04, "left", "top")}
    pos = {**{k.replace("Moron", "Morón"): v for k, v in cfg.PLACES.items()}, "San Felipe": (-68.7425, 10.3399)}
    for name, (dx, dy, ha, va) in cities.items():
        lo, la = pos[name]
        ax.plot(lo, la, "s", ms=2.3, color="k", zorder=7)
        ax.text(lo + dx, la + dy, name, fontsize=5.5, ha=ha, va=va, zorder=7)
    fs_, ms_ = EVENTS.loc[cfg.USGS_EVENT_IDS["foreshock"]], EVENTS.loc[cfg.USGS_EVENT_IDS["mainshock"]]
    q, nf = cfg.EARLY_AUTOMATIC_MAINSHOCK, cfg.NASA_MAP_EPICENTERS["nasa_map_foreshock"]
    for a_ in (ax, az):
        a_.plot(fs_.lon, fs_.lat, "o", ms=5.5, mfc="#1C8DBB", mec="k", mew=0.6, zorder=9, label="Mw 7.2 epicentre (USGS)")
        a_.plot(ms_.lon, ms_.lat, "D", ms=5, mfc="#EB5E24", mec="k", mew=0.6, zorder=9, label="Mw 7.5 epicentre (USGS)")
    ax.plot(q["lon"], q["lat"], "^", ms=5.5, mfc="white", mec="k", mew=0.6, zorder=9, label="Mw 7.5 early automatic location\n(superseded; NASA EO map marker)")
    ax.plot(nf["lon"], nf["lat"], "o", ms=5.5, mfc="white", mec="k", mew=0.6, zorder=9, label="Mw 7.2 marker on NASA EO map")
    ax.set_xlim(-69.35, -66.0); ax.set_ylim(9.75, 12.45)
    ax.set_aspect(1 / np.cos(np.radians(11)))
    for a_ in (ax, az):
        a_.set_xlabel(""); a_.set_ylabel("")
        a_.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.1f}°W"))
        a_.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}°N"))
        a_.tick_params(labelsize=5.5, length=2)
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.5)); ax.yaxis.set_major_locator(plt.MultipleLocator(0.5))
    ax.text(-67.6, 11.75, "Caribbean Sea", fontsize=6.5, style="italic", color="0.4", ha="center")
    ax.text(lo1 + 0.02, la0, "$\\mathcal{R}$", fontsize=7, va="bottom")
    LATSB, LONSB = 9.86, -69.2
    dl = 50 / (111.32 * np.cos(np.radians(LATSB)))
    for i, c in enumerate(("k", "w")):
        ax.add_patch(plt.Rectangle((LONSB + i * dl / 2, LATSB), dl / 2, 0.025, fc=c, ec="k", lw=0.5, zorder=8))
    for xx, t in ((LONSB, "0"), (LONSB + dl / 2, "25"), (LONSB + dl, "50 km")):
        ax.text(xx, LATSB + 0.04, t, ha="center", fontsize=5)
    ax.annotate("N", xy=(-66.2, 12.38), xytext=(-66.2, 12.15), ha="center", fontsize=6.5, arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k"))
    ax.legend(loc="upper left", fontsize=5, framealpha=1, edgecolor="k", fancybox=False)
    ax.set_title("(a) Sentinel-1 frame, processed bursts and epicentres", fontsize=7)
    # (b) AOI zoom
    z = [-67.25, -66.80, 10.43, 10.66]
    land.boundary.plot(ax=az, color="k", lw=0.5, zorder=1)
    az.imshow(np.where(np.isfinite(res.grid.data["elevation"]), HS, np.nan), extent=res.grid.extent, cmap="gray", vmin=0, vmax=1, alpha=0.6, zorder=0)
    az.plot(*poly.exterior.xy, color="#EB5E24", lw=1.4, zorder=3)
    for k, col in zip((*cfg.AOI_ZONES, "Caracas valley", "Los Teques - Altos Mirandinos"), ("#283747", "#1C8DBB", "#00AA00", "0.35", "0.35")):
        la0_, la1_, lo0_, lo1_ = cfg.ZONES[k]
        az.add_patch(plt.Rectangle((lo0_, la0_), lo1_ - lo0_, la1_ - la0_, fill=False, ec=col, lw=0.9, zorder=4))
        if k in cfg.AOI_ZONES:
            up = k == "Maiquetia airport"
            az.text((lo0_ + lo1_) / 2, (la1_ + 0.004) if up else (la0_ - 0.004), k.replace("Maiquetia", "Maiquetía"), fontsize=5,
                    ha="center", va="bottom" if up else "top", color=col, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    az.text(-66.89, 10.522, "Caracas valley", fontsize=5, ha="center", color="0.25")
    for nm, g in val.GNSS.items():
        az.plot(g["lon"], g["lat"], "^", ms=4, mfc="gold", mec="k", mew=0.5, zorder=6)
    az.text(-66.87, 10.48, "GNSS CCS1, INTU", fontsize=5, va="top")
    for name, ((lo0_, la0_), (lo1_, la1_)) in list(cfg.TRANSECTS.items())[:2]:
        az.plot([lo0_, lo1_], [la0_, la1_], color="k", lw=0.7, ls="--", zorder=5)
        az.text(lo0_ + 0.004, 10.437, name.split()[0], fontsize=5.5, weight="bold")
    az.set_xlim(z[0], z[1]); az.set_ylim(z[2], z[3]); az.set_aspect(1 / np.cos(np.radians(10.55)))
    az.xaxis.set_major_locator(plt.MultipleLocator(0.1)); az.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    az.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    az.set_title("(b) AOI zones, Caracas valley, GNSS, transects", fontsize=7)
    for a_ in (ax, az):
        a_.set_xlabel(""); a_.set_ylabel("")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_study_area_s1")


# ------------------------------------------------------------------------------------------------
# Fig. 2: acquisition timeline and perpendicular baselines
# ------------------------------------------------------------------------------------------------
def fig_timeline():
    t = {k: pd.Timestamp(cfg.resolve_scene(k).product_id.split("_")[5]) for k in "ABCD"}
    plat = {"A": "S1D", "B": "S1A", "C": "S1D", "D": "S1C"}
    g = NUM["geometry"]
    bp = {"A": 0.0}
    bp["B"] = g["AB"]["IW2"]["Perpendicular baseline B⊥ (m)"]
    bp["C"] = bp["B"] - g["BC"]["IW2"]["Perpendicular baseline B⊥ (m)"]
    bp["D"] = bp["C"] + g["CD"]["IW2"]["Perpendicular baseline B⊥ (m)"]
    NUM["baseline_positions_IW2"] = bp
    fig, ax = plt.subplots(figsize=(W1, 2.15))
    ax.axvspan(pd.Timestamp("2026-06-09"), pd.Timestamp("2026-06-23"), color="0.9", lw=0)
    ax.text(pd.Timestamp("2026-06-09 12:00"), 78, "S1C unavailable\n(9–23 Jun)", fontsize=5.5, va="top", color="0.35")
    ax.axvline(pd.Timestamp("2026-06-29"), color="0.45", lw=0.7, ls=":")
    ax.text(pd.Timestamp("2026-06-29 06:00"), 30, "S1A\nops.\nend", fontsize=5.5, color="0.35")
    eq = pd.Timestamp("2026-06-24 22:05")
    ax.axvline(eq, color="#EB5E24", lw=1.2)
    ax.text(eq, 82, " Mw 7.2 + 7.5\n 24 Jun 22:04–22:05", fontsize=5.5, color="#EB5E24", va="top")
    styles = {"BC": ("#EB5E24", "-", "B–C coseismic, 7 d"), "AD": ("#EB5E24", "--", "A–D coseismic, 18 d"),
              "AB": ("#1C8DBB", "-", "A–B pre-seismic, 5 d"), "CD": ("#283747", "-", "C–D post-seismic, 6 d")}
    for p, (c, ls, lab) in styles.items():
        a, b = p[0], p[1]
        ax.plot([t[a], t[b]], [bp[a], bp[b]], color=c, ls=ls, lw=1.2, label=lab)
    for k in "ABCD":
        ax.plot(t[k], bp[k], "o", ms=5, mfc="white", mec="k", mew=0.8, zorder=5)
        ax.annotate(f"{k} ({plat[k]})\n{t[k]:%d %b}", (t[k], bp[k]), xytext={"A": (-30, 3), "B": (4, 2), "C": (5, -12), "D": (-12, 6)}[k], textcoords="offset points", fontsize=5.5)
    ax.set_ylabel("$B_\\perp$ relative to A, IW2 (m)")
    ax.set_xlim(pd.Timestamp("2026-06-08"), pd.Timestamp("2026-07-04")); ax.set_ylim(-55, 85)
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(10, 15, 20, 25, 30)))
    ax.xaxis.set_minor_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.3, ls="--")
    ax.legend(loc="lower left", fontsize=5.5, framealpha=1, edgecolor="k", fancybox=False)
    save(fig, "fig_timeline_baselines")


# ------------------------------------------------------------------------------------------------
# Fig. 3: wrapped phase (B–C) and coherence of the four pairs
# ------------------------------------------------------------------------------------------------
ZOOM = [-67.40, -66.70, 10.38, 10.70]


def fig_phase_coherence():
    fig, axs = plt.subplots(3, 2, figsize=(W2, 4.45), gridspec_kw={"height_ratios": [1.15, 1, 1]})
    a = axs[0, 0]; map_ax(a, "(a) B–C wrapped phase (topography removed)", EXT)
    show(a, np.where(res.valid, res.phase, np.nan), res, pl.PHASE_CMAP, -np.pi, np.pi, "phase (rad)", f=2, how="phase", fmt="{:+.2f}")
    deco(a, EXT, aoi=False, places=False)
    a = axs[0, 1]; map_ax(a, "(b) B–C wrapped phase, AOI and Caracas", ZOOM)
    show(a, np.where(res.valid, res.phase, np.nan), res, pl.PHASE_CMAP, -np.pi, np.pi, "phase (rad)", f=1, fmt="{:+.2f}")
    deco(a, ZOOM, reference=False)
    for ax, p, lab in zip(axs[1:].ravel(), ("BC", "AD", "AB", "CD"), ("(c)", "(d)", "(e)", "(f)")):
        r = R[p]
        s = NUM["coherence"][p]
        map_ax(ax, f"{lab} {p[0]}–{p[1]} coherence: mean {s['Mean coherence']:.2f}, γ>0.4: {s['Pixels with γ > 0.4 (%)']:.0f} %", EXT)
        show(ax, np.where(r.valid, r.coherence, np.nan), r, "gray", 0, 1, "γ", f=3, fmt="{:.2f}")
        deco(ax, EXT, places=False, aoi=True, reference=True)
    fig.tight_layout(h_pad=0.4, w_pad=0.6)
    save(fig, "fig_phase_coherence")


# ------------------------------------------------------------------------------------------------
# Fig. 4: B–C LOS displacement
# ------------------------------------------------------------------------------------------------
def fig_los_bc():
    fig, ax = plt.subplots(figsize=(W2, 2.8))
    map_ax(ax, f"B–C LOS displacement, reliable pixels (γ > {cfg.COHERENCE_THRESHOLD}), relative to Valencia", EXT)
    show(ax, np.where(res.reliable(), res.los_cm, np.nan), res, pl.DISP_CMAP, pl.DISP_VMIN, pl.DISP_VMAX,
         "LOS (cm), + toward satellite (≈ west)", f=2, bg=HS)
    deco(ax, EXT, zones=cfg.ZONES, transects=cfg.TRANSECTS)
    save(fig, "fig_los_bc")


# ------------------------------------------------------------------------------------------------
# Fig. 5: other pairs and the integer-fringe closure
# ------------------------------------------------------------------------------------------------
def fig_multipair():
    fig, axs = plt.subplots(2, 2, figsize=(W2, 2.95))
    panels = [("(a) A–D, 13 Jun → 1 Jul (18 d)", R["AD"], np.where(R["AD"].reliable(), R["AD"].los_cm, np.nan)),
              ("(b) A–B, 13 → 18 Jun (pre-seismic, 5 d)", R["AB"], np.where(R["AB"].reliable(), R["AB"].los_cm, np.nan)),
              ("(c) C–D, 25 Jun → 1 Jul (post-seismic, 6 d)", R["CD"], np.where(R["CD"].reliable(), R["CD"].los_cm, np.nan)),
              ("(d) Closure A–D − (A–B + B–C + C–D), whole fringes k·λ/2", res, np.where(REL_ALL, K_CL * pl.FRINGE_CM, np.nan))]
    for ax, (t, r, f) in zip(axs.ravel(), panels):
        map_ax(ax, t, EXT)
        show(ax, f, r, pl.DISP_CMAP, pl.DISP_VMIN, pl.DISP_VMAX, "cm", f=3, bg=pl.hillshade(r.grid.data["elevation"]))
        deco(ax, EXT, places=False, zones=cfg.ZONES if "Closure" in t else None)
    fig.tight_layout(h_pad=0.5, w_pad=0.6)
    save(fig, "fig_multipair")


# ------------------------------------------------------------------------------------------------
# Fig. 6: zone-by-zone comparison
# ------------------------------------------------------------------------------------------------
SHORT = {"Catia La Mar": "Catia La Mar", "Maiquetia airport": "Maiquetía airport", "La Guaira": "La Guaira", "Caracas valley": "Caracas valley",
         "Los Teques - Altos Mirandinos": "Los Teques", "Maracay - Lake Valencia (south)": "Maracay", "Valencia": "Valencia ($\\mathcal{R}$)",
         "Puerto Cabello - Moron coast": "Puerto Cabello–Morón", "Coastal range west (Henri Pittier)": "Henri Pittier"}


def fig_zones():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw={"width_ratios": [1.55, 1, 1]})
    zones = list(cfg.ZONES)
    y = np.arange(len(zones))
    cols = {"BC": "#EB5E24", "AD": "#FFCC00", "AB": "#1C8DBB", "CD": "#283747"}
    for k, p in enumerate(("BC", "AD", "AB", "CD")):
        vals = [NUM["zones"][p][z]["LOS median (cm)"] for z in zones]
        axs[0].barh(y + (k - 1.5) * 0.2, vals, height=0.2, color=cols[p], label=f"{p[0]}–{p[1]}", edgecolor="k", lw=0.2)
    axs[0].set_yticks(y, [SHORT[z] for z in zones], fontsize=6); axs[0].invert_yaxis()
    axs[0].axvline(0, color="k", lw=0.5); axs[0].set_xlabel("median LOS rel. to Valencia (cm)")
    axs[0].set_title("(a) Zone medians, four pairs"); axs[0].legend(fontsize=5.5, loc="lower right", framealpha=1, edgecolor="k", fancybox=False)
    axs[0].grid(True, axis="x", alpha=0.3, ls="--")
    for ax, tab, ref, title, nis_cols in ((axs[1], EAST_T, "Caracas valley", "(b) East, rel. to Caracas", ("NISAR A61", "NISAR A61 (no iono)")),
                                          (axs[2], WEST_T, "Valencia", "(c) West, rel. to Valencia", ("NISAR asc+desc", "NISAR asc+desc (no iono)"))):
        zs = [z for z in tab.index if z != ref]
        yy = np.arange(len(zs))
        ax.barh(yy - 0.2, tab.loc[zs, "B–C"], height=0.2, color=cols["BC"], edgecolor="k", lw=0.2, label="S1 B–C")
        ax.barh(yy, tab.loc[zs, "A–D"], height=0.2, color=cols["AD"], edgecolor="k", lw=0.2, label="S1 A–D")
        lo = tab.loc[zs, list(nis_cols)].min(axis=1); hi = tab.loc[zs, list(nis_cols)].max(axis=1)
        ax.barh(yy + 0.2, tab.loc[zs, nis_cols[0]], height=0.2, color="#00AA00", edgecolor="k", lw=0.2, label="NISAR GUNW")
        ax.errorbar(tab.loc[zs, nis_cols[0]], yy + 0.2, xerr=[tab.loc[zs, nis_cols[0]] - lo, hi - tab.loc[zs, nis_cols[0]]],
                    fmt="none", ecolor="k", elinewidth=0.6, capsize=1.5)
        ax.set_yticks(yy, [SHORT[z] for z in zs], fontsize=6); ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("S1-LOS level (cm)"); ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3, ls="--")
    axs[1].legend(fontsize=5.5, loc="upper right", framealpha=1, edgecolor="k", fancybox=False)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_zones")


# ------------------------------------------------------------------------------------------------
# Fig. 7: east sector across El Ávila: B–C, A–D, NISAR GUNW (+ profiles)
# ------------------------------------------------------------------------------------------------
EAST_BOX = [-67.22, -66.62, 10.40, 10.65]


def fig_nisar_east():
    cara = res.grid.mask_box(*cfg.ZONES["Caracas valley"])
    nisar = GUNW["single"]["A61 asc 18-30 Jun"]
    panels = [("(a) S1 B–C", S1["B–C"]), ("(b) S1 A–D", S1["A–D"]), ("(c) NISAR A61 → S1 LOS", nisar)]
    fig = plt.figure(figsize=(W1, 5.5))
    gs = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 0.8, 0.8], hspace=0.6)
    for k, (t, f) in enumerate(panels):
        ax = fig.add_subplot(gs[k]); map_ax(ax, t + ", rel. to Caracas", EAST_BOX)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.2)); ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        show(ax, f - np.nanmedian(f[cara]), res, pl.DISP_CMAP, pl.DISP_VMIN, pl.DISP_VMAX, "cm", f=1, bg=HS)
        deco(ax, EAST_BOX, reference=False, zones={z: cfg.ZONES[z] for z in EAST}, transects=dict(list(cfg.TRANSECTS.items())[:2]))
    # profiles T1, T2 (relative to the Caracas-zone median of each field)
    fake = lambda f: dataclasses.replace(res, los_cm=f - np.nanmedian(f[cara]), coherence=np.where(np.isfinite(f), 1.0, np.nan))
    for k, (name, ends) in enumerate(list(cfg.TRANSECTS.items())[:2]):
        ax = fig.add_subplot(gs[3 + k])
        for lab, f, c in (("B–C", S1["B–C"], "#EB5E24"), ("A–D", S1["A–D"], "#C9A100"), ("NISAR A61", nisar, "#00AA00")):
            df = an.transect(fake(f), *ends)
            ax.plot(df.distance_km, df.los_cm, color=c, lw=1.0, label=lab)
        ax.set_title(f"({'de'[k]}) Profile {name.split()[0]} (S→N), rel. to Caracas", fontsize=7)
        ax.set_ylabel("LOS (cm)", fontsize=6.5); ax.tick_params(labelsize=6); ax.grid(True, alpha=0.3, ls="--")
        ax.axhline(0, color="k", lw=0.4)
        if k == 1:
            ax.set_xlabel("distance along profile (km)", fontsize=6.5)
        ax.legend(fontsize=5.5, loc="upper left", ncol=3, framealpha=1, edgecolor="k", fancybox=False)
    save(fig, "fig_nisar_east")


# ------------------------------------------------------------------------------------------------
# Fig. 8 (b): implied westward motion on the NASA EO extent
# ------------------------------------------------------------------------------------------------
def fig_westward():
    NASA_EXT = [-68.75, -66.20, 9.95, 10.95]
    fig, ax = plt.subplots(figsize=(W1, 1.55))
    w = np.where(res.reliable(), -res.los_cm / e_s[0], np.nan)
    map_ax(ax, "S1 B–C implied westward motion −LOS/$e_E$", NASA_EXT)
    show(ax, w, res, pl.DISP_CMAP, pl.DISP_VMIN, pl.DISP_VMAX, "westward (cm)", f=3, bg=HS)
    deco(ax, NASA_EXT, places=False, aoi=True, reference=False)
    save(fig, "fig_westward_bc")


if __name__ == "__main__":
    for f in (fig_study_area, fig_timeline, fig_phase_coherence, fig_los_bc, fig_multipair, fig_zones, fig_nisar_east, fig_westward):
        f()
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o), ensure_ascii=False))
    print("numbers ->", OUT / "numbers.json")
