"""ESA SNAP ``gpt`` wrapper and the TOPS differential-InSAR processing chain.

Every operator writes a BEAM-DIMAP product (``.dim`` + ``.data/``). A step is skipped when its output
already exists *and* a ``.done`` marker confirms it finished; a half-written product left by an
interrupted run is deleted and recomputed. The chain per pair is::

    per image and sub-swath:  TOPSAR-Split -> Apply-Orbit-File                (shared between pairs)
    per pair and sub-swath:   Back-Geocoding -> Enhanced-Spectral-Diversity -> Interferogram -> TOPSAR-Deburst
    per pair (merged):        TOPSAR-Merge -> TopoPhaseRemoval -> Multilook -> Goldstein filtering
                              -> SNAPHU (see unwrap.py) -> SnaphuImport -> PhaseToDisplacement
                              -> Terrain-Correction (displacement + DEM) and (coherence + wrapped phase)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from . import config as cfg
from . import metadata as md
from .tools import find_gpt

LOG = cfg.PROCESO / "processing_log.jsonl"


def _done(dim: Path) -> Path:
    return dim.with_suffix(".done")


def remove_product(dim: Path) -> None:
    dim = Path(dim)
    for p in (dim, _done(dim)):
        p.unlink(missing_ok=True)
    shutil.rmtree(dim.with_suffix(".data"), ignore_errors=True)


def exists(dim: Path) -> bool:
    return Path(dim).is_file() and _done(Path(dim)).is_file()


def gpt(operator: str, target: Path, sources: list[Path], source_key: str | None = "source",
        force: bool = False, verbose: bool = True, **params) -> Path:
    """Run one SNAP operator. ``source_key=None`` passes the sources positionally (multi-source operators)."""
    target = Path(target)
    if exists(target) and not force:
        if verbose:
            print(f"  {operator:<28} exists  {target.relative_to(cfg.ROOT)}")
        return target
    remove_product(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(find_gpt()), operator] + [f"-P{k}={v}" for k, v in params.items()] + ["-t", str(target)]
    srcs = [str(s) for s in sources]
    cmd += [f"-S{source_key}={srcs[0]}"] if (source_key and len(srcs) == 1) else srcs
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    if r.returncode != 0 or not target.is_file():
        raise RuntimeError(f"gpt {operator} failed ({r.returncode}):\n{(r.stderr or r.stdout)[-2500:]}")
    _done(target).write_text(f"{dt:.1f}\n")
    with LOG.open("a") as f:
        f.write(json.dumps({"operator": operator, "target": str(target.relative_to(cfg.ROOT)), "seconds": round(dt, 1),
                            "params": params, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    if verbose:
        print(f"  {operator:<28} {dt:6.0f} s {target.relative_to(cfg.ROOT)}")
    return target


# ------------------------------------------------------------------------------------------------
# Per-image preparation (shared by all pairs that use the image)
# ------------------------------------------------------------------------------------------------
def prepare_image(label: str, region=cfg.PROCESSING_REGION) -> dict[str, Path]:
    """Split every sub-swath that intersects ``region`` and apply precise orbits. Returns {subswath: .dim}."""
    scene = cfg.resolve_scene(label)
    if not scene.available:
        raise FileNotFoundError(f"Image {label} is not in data/ yet. Run src/download_s1.py first.")
    out = {}
    folder = cfg.IMAGES_DIR / label
    # Image B defines the burst set; every other image uses the bursts covering the same ground (burst numbers
    # differ between frames), so all four pairs share one geographic extent.
    template = cfg.resolve_scene("B").path
    template_ranges = md.bursts_for(template, region)
    ranges = template_ranges if label == "B" else md.matching_bursts(scene.path, template, template_ranges)
    for sw, (first, last) in ranges.items():
        split = gpt("TOPSAR-Split", folder / f"{sw}_split.dim", [scene.path], subswath=sw,
                    selectedPolarisations=cfg.POLARISATION, firstBurstIndex=first, lastBurstIndex=last)
        out[sw] = gpt("Apply-Orbit-File", folder / f"{sw}_split_Orb.dim", [split],
                      orbitType="Sentinel Precise (Auto Download)", polyDegree=3, continueOnFail="false")
    return out


# ------------------------------------------------------------------------------------------------
# Pair processing
# ------------------------------------------------------------------------------------------------
def interferogram_subswath(pair: cfg.Pair, sw: str, ref: Path, sec: Path) -> tuple[Path, Path]:
    """Coregistration, interferogram and deburst for one sub-swath. Returns (ifg before deburst, deburst)."""
    d = pair.folder
    ifg_done, deb_done = d / f"{sw}_ifg.dim", d / f"{sw}_ifg_deb.dim"
    if exists(ifg_done) and exists(deb_done):   # stacks may have been cleaned up already
        print(f"  {'Sub-swath ' + sw:<28} exists  {deb_done.relative_to(cfg.ROOT)}")
        return ifg_done, deb_done
    stack = gpt("Back-Geocoding", d / f"{sw}_stack.dim", [ref, sec], source_key=None, demName=cfg.DEM,
                demResamplingMethod="BICUBIC_INTERPOLATION", resamplingType="BISINC_5_POINT_INTERPOLATION",
                maskOutAreaWithoutElevation="true", outputDerampDemodPhase="false")
    esd = gpt("Enhanced-Spectral-Diversity", d / f"{sw}_stack_esd.dim", [stack])
    ifg = gpt("Interferogram", d / f"{sw}_ifg.dim", [esd], source_key="sourceProduct", subtractFlatEarthPhase="true",
              includeCoherence="true", squarePixel="true", **cfg.COHERENCE_WINDOW)
    deb = gpt("TOPSAR-Deburst", d / f"{sw}_ifg_deb.dim", [ifg])
    return ifg, deb


def process_pair(pair_name: str, cleanup: bool = True) -> dict[str, Path]:
    """Run the SNAP chain for a pair up to the filtered, multilooked interferogram (input for SNAPHU)."""
    pair = cfg.PAIRS[pair_name]
    print(f"Pair {pair.name}: {pair.description}")
    ref, sec = prepare_image(pair.reference), prepare_image(pair.secondary)
    subswaths = sorted(set(ref) & set(sec))
    products: dict[str, Path] = {}
    debs = []
    for sw in subswaths:
        ifg, deb = interferogram_subswath(pair, sw, ref[sw], sec[sw])
        products[f"{sw}_ifg"] = ifg
        debs.append(deb)
    d = pair.folder
    merged = debs[0] if len(debs) == 1 else gpt("TOPSAR-Merge", d / "ifg_deb_mrg.dim", debs, source_key=None,
                                                 selectedPolarisations=cfg.POLARISATION)
    dinsar = gpt("TopoPhaseRemoval", d / "ifg_deb_mrg_dinsar.dim", [merged], source_key="sourceProduct", demName=cfg.DEM)
    ml = gpt("Multilook", d / "ifg_deb_mrg_dinsar_ML.dim", [dinsar], outputIntensity="false", grSquarePixel="false",
             **cfg.MULTILOOK)
    flt = gpt("GoldsteinPhaseFiltering", d / "ifg_deb_mrg_dinsar_ML_flt.dim", [ml], source_key="sourceProduct",
              **cfg.GOLDSTEIN)
    products.update(merged=merged, dinsar=dinsar, ml=ml, flt=flt)
    if cleanup:  # coregistered stacks are the bulkiest intermediates; the interferograms keep everything needed
        for sw in subswaths:
            for name in (f"{sw}_stack", f"{sw}_stack_esd"):
                remove_product(d / f"{name}.dim")
    return products


def geocode(pair_name: str, flt: Path, unwrapped_hdr: Path) -> dict[str, Path]:
    """Import SNAPHU output, convert phase to displacement and terrain-correct both products."""
    d = cfg.PAIRS[pair_name].folder
    # Default map projection (WGS84 geographic). Passing mapProjection="EPSG:4326" explicitly makes SNAP 14
    # fail with "/ by zero" while tiling the target image.
    tc = dict(demName=cfg.DEM, pixelSpacingInMeter=cfg.PIXEL_SPACING_M, demResamplingMethod="BILINEAR_INTERPOLATION")
    unw = gpt("SnaphuImport", d / "ifg_flt_unw.dim", [flt, unwrapped_hdr], source_key=None, doNotKeepWrapped="false")
    dsp = gpt("PhaseToDisplacement", d / "ifg_flt_unw_dsp.dim", [unw])
    dsp_tc = gpt("Terrain-Correction", d / "dsp_TC.dim", [dsp], saveDEM="true", saveIncidenceAngleFromEllipsoid="true",
                 imgResamplingMethod="BILINEAR_INTERPOLATION", **tc)
    bands = md.band_names(flt)
    keep = ",".join(b for prefix in ("coh_", "Phase_ifg_") for b in bands if b.startswith(prefix))
    flt_tc = gpt("Terrain-Correction", d / "coh_phase_TC.dim", [flt], sourceBands=keep,
                 imgResamplingMethod="NEAREST_NEIGHBOUR", **tc)
    unw_bands = ",".join(b for b in md.band_names(unw) if b.startswith("Unw"))
    unw_tc = gpt("Terrain-Correction", d / "unw_TC.dim", [unw], sourceBands=unw_bands,
                 imgResamplingMethod="NEAREST_NEIGHBOUR", **tc)
    return {"unw": unw, "dsp": dsp, "dsp_tc": dsp_tc, "flt_tc": flt_tc, "unw_tc": unw_tc}
