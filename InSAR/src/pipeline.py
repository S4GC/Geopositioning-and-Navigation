"""End-to-end driver: SNAP chain -> SNAPHU -> geocoding -> GeoTIFF export, for one interferometric pair.

Command line (from ``InSAR/``)::

    uv run --project .. python -m src.pipeline BC          # coseismic pair B-C
    uv run --project .. python -m src.pipeline AB CD AD    # remaining pairs once images A and D exist
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import config as cfg
from . import metadata as md
from . import raster, snap, unwrap


def outputs(pair_name: str) -> dict[str, Path]:
    """Expected final products of a pair (exist only after ``run_pair``)."""
    d = cfg.PAIRS[pair_name].folder
    return {"flt": d / "ifg_deb_mrg_dinsar_ML_flt.dim", "dsp_tc": d / "dsp_TC.dim", "flt_tc": d / "coh_phase_TC.dim",
            "unw_tc": d / "unw_TC.dim", "snaphu": d / "snaphu", "geotiff": d / "geotiff"}


def is_complete(pair_name: str) -> bool:
    o = outputs(pair_name)
    return all(snap.exists(o[k]) for k in ("dsp_tc", "flt_tc", "unw_tc"))


def pair_available(pair_name: str) -> bool:
    p = cfg.PAIRS[pair_name]
    return cfg.resolve_scene(p.reference).available and cfg.resolve_scene(p.secondary).available


def export_geotiffs(pair_name: str) -> dict[str, Path]:
    o = outputs(pair_name)
    dsp = raster.read_dim(o["dsp_tc"], {"displacement": "displacement", "elevation": "elevation", "incidence": "incidenceAngle"})
    cp = raster.read_dim(o["flt_tc"], {"coherence": "coh_", "phase": "Phase_ifg"})
    unw = raster.read_dim(o["unw_tc"], {"unwrapped_phase": "Unw"})
    files = {}
    for name, arr, desc, tr in [("los_displacement_m", dsp.data["displacement"], "LOS displacement (m), SNAP sign", dsp.transform),
                                ("elevation_m", dsp.data["elevation"], "SRTM 1-arcsec elevation (m)", dsp.transform),
                                ("incidence_deg", dsp.data["incidence"], "Incidence angle from ellipsoid (deg)", dsp.transform),
                                ("coherence", cp.data["coherence"], "Interferometric coherence", cp.transform),
                                ("wrapped_phase_rad", cp.data["phase"], "Filtered wrapped phase (rad)", cp.transform),
                                ("unwrapped_phase_rad", unw.data["unwrapped_phase"], "Unwrapped phase (rad)", unw.transform)]:
        files[name] = raster.write_geotiff(o["geotiff"] / f"{pair_name}_{name}.tif", arr, tr, description=desc)
    return files


def run_pair(pair_name: str, cleanup: bool = True) -> dict:
    """Run (or resume) the full chain for one pair and return a summary of timings and outputs."""
    t0 = time.time()
    if not pair_available(pair_name):
        raise FileNotFoundError(f"Pair {pair_name}: input images missing in data/ (see src/download_s1.py).")
    prod = snap.process_pair(pair_name, cleanup=cleanup)
    folder = unwrap.export(pair_name, prod["flt"])
    unw_hdr = unwrap.run(folder)
    geo = snap.geocode(pair_name, prod["flt"], unw_hdr)
    tifs = export_geotiffs(pair_name)
    summary = {"pair": pair_name, "minutes": round((time.time() - t0) / 60, 1),
               "subswath_ifgs": {k: str(v) for k, v in prod.items() if k.endswith("_ifg")},
               "snaphu_folder": str(folder), "geotiffs": {k: str(v) for k, v in tifs.items()},
               "rewrap_check": unwrap.rewrap_check(folder)}
    (cfg.PAIRS[pair_name].folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def prepare(pair_name: str, cleanup: bool = True) -> Path:
    """SNAP chain up to the SNAPHU export (multi-core). Returns the SNAPHU folder."""
    prod = snap.process_pair(pair_name, cleanup=cleanup)
    return unwrap.export(pair_name, prod["flt"])


if __name__ == "__main__":
    # python -m src.pipeline [--stage all|prepare] PAIR [PAIR ...]
    #   all (default): full chain per pair;  prepare: SNAP steps + SNAPHU export only (lets the single-threaded,
    #   ~10 GB SNAPHU runs of several pairs overlap; a later "all" run skips everything already done).
    args = sys.argv[1:]
    stage = "all"
    if args[:1] == ["--stage"]:
        stage, args = args[1], args[2:]
    for name in args or ["BC"]:
        if stage == "prepare":
            print(f"{name.upper()}: SNAPHU input ready in {prepare(name.upper())}")
        else:
            print(json.dumps(run_pair(name.upper()), indent=2))
