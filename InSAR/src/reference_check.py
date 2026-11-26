"""Verification against the group's SNAP-GUI reference products (step 12, terrain-corrected displacement).

The archives ``B1_PASO_12_*.zip`` (sub-swath IW1, "banda 1") and ``B2_PASO12_*.zip`` (IW2, "banda 2") were
produced interactively in SNAP Desktop for the same B-C pair. This module extracts only the displacement
rasters to a temporary folder, samples our pipeline's displacement on their grid and stores the
statistics in ``proceso/verification/reference_check.json`` (plus a figure), so the notebook can show
the verification even after the bulky archives are removed.

Usage::

    uv run --project .. python -m src.reference_check
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import config as cfg
from .analysis import load_pair
from .raster import read_dim

OUT = cfg.PROCESO / "verification"
ARCHIVE_GLOB = {"IW1 (B1, VV)": "B1_PASO_12_VV.zip", "IW1 (B1, VH)": "B1_PASO_12_VH.zip",
                "IW2 (B2, VV)": "B2_PASO12_VV.zip", "IW2 (B2, VH)": "B2_PASO12_VH.zip"}
SEARCH_DIRS = [cfg.ROOT, cfg.PROCESO / "reference"]


def _find(name: str) -> Path | None:
    return next((d / name for d in SEARCH_DIRS if (d / name).is_file()), None)


def _extract(archive: Path, tmp: Path) -> Path:
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.namelist() if m.endswith((".dim", ".hdr", ".img"))]
        z.extractall(tmp, members)
    return next(tmp.rglob("*.dim"))


def run(pair: str = "BC") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    ours = load_pair(pair)
    ours_cm = ours.grid.data["displacement"] * 100
    results, panels = {}, []
    with tempfile.TemporaryDirectory(dir=cfg.PROCESO) as tmpdir:
        for label, name in ARCHIVE_GLOB.items():
            archive = _find(name)
            if archive is None:
                continue
            dim = _extract(archive, Path(tmpdir) / Path(name).stem)
            ref = read_dim(dim, {"displacement": "displacement"})
            ref_cm = ref.data["displacement"] * 100
            lon, lat = np.meshgrid(ref.lon, ref.lat)
            ours_on_ref = ours.grid.sample_array(ours_cm, lon.ravel(), lat.ravel()).reshape(ref.shape)
            coh_on_ref = ours.grid.sample_array(ours.coherence, lon.ravel(), lat.ravel()).reshape(ref.shape)
            m = np.isfinite(ref_cm) & np.isfinite(ours_on_ref) & (coh_on_ref > cfg.COHERENCE_THRESHOLD)
            d = ours_on_ref[m] - ref_cm[m]
            off = float(np.median(d))
            within = np.abs(d - off)
            results[label] = {"archive": name, "reference grid": f"{ref.shape[0]} x {ref.shape[1]}",
                              "compared pixels (γ>0.4)": int(m.sum()),
                              "Pearson r": float(np.corrcoef(ours_on_ref[m], ref_cm[m])[0, 1]),
                              "median offset ours − reference (cm)": off,
                              "robust σ of difference (cm)": float(1.4826 * np.median(within)),
                              "pixels within 1 cm after offset (%)": float(100 * (within < 1).mean()),
                              "pixels within one fringe 2.77 cm (%)": float(100 * (within < 2.77).mean())}
            if "VV" in label:
                step = max(1, ref.shape[0] // 900)
                panels.append((label, ref_cm[::step, ::step], (ours_on_ref - off)[::step, ::step], ref.extent))
    (OUT / "reference_check.json").write_text(json.dumps(results, indent=2))
    if panels:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(panels), 2, figsize=(11, 5.2 * len(panels)), constrained_layout=True, squeeze=False)
        for (label, r, o, ext), row in zip(panels, axs):
            v = np.nanpercentile(np.abs(r - np.nanmedian(r)), 98)
            for ax, arr, t in zip(row, (r - np.nanmedian(r), o - np.nanmedian(r)), ("SNAP-GUI reference", "This pipeline (offset removed)")):
                im = ax.imshow(arr, extent=ext, cmap="RdBu_r", vmin=-v, vmax=v)
                ax.set_title(f"{label}: {t}", fontsize=10)
                ax.set_aspect(1 / np.cos(np.radians(10.45)))
            fig.colorbar(im, ax=row, shrink=0.8, label="LOS displacement (cm, SNAP sign)")
        fig.savefig(OUT / "reference_check.png", dpi=110)
    return results


def tidy_reference_archives() -> list[Path]:
    """Move the reference/guide archives out of the project root into ``proceso/reference`` (git-ignored)."""
    dest = cfg.PROCESO / "reference"
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for pattern in ("B1_PASO_12_*.zip", "B2_PASO12_*.zip", "Imagenes_banda*.zip"):
        for f in cfg.ROOT.glob(pattern):
            target = dest / f.name
            shutil.move(str(f), target)
            moved.append(target)
    return moved


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
