"""Phase unwrapping with SNAPHU and the re-wrapping consistency check."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

import numpy as np

from . import config as cfg
from .raster import read_envi
from .tools import find_gpt, find_snaphu


def export(pair_name: str, flt: Path) -> Path:
    """Run ``SnaphuExport`` (DEFO cost mode, MCF initialisation). Returns the folder holding ``snaphu.conf``."""
    dest = cfg.PAIRS[pair_name].folder / "snaphu"
    found = list(dest.glob("*/snaphu.conf"))
    if not found:
        dest.mkdir(parents=True, exist_ok=True)
        params = [f"-P{k}={v}" for k, v in cfg.SNAPHU.items()]
        cmd = [str(find_gpt()), "SnaphuExport", f"-Ssource={flt}", f"-PtargetFolder={dest}", *params,
               "-t", str(dest), "-f", "Snaphu"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"SnaphuExport failed:\n{(r.stderr or r.stdout)[-2500:]}")
        found = list(dest.glob("*/snaphu.conf"))
    return found[0].parent


def fix_config(folder: Path) -> tuple[list[str], str]:
    """Fill an empty ``CORRFILE`` entry (SNAP 14 leaves it blank) and return the SNAPHU command line + CORRFILE."""
    conf_file = folder / "snaphu.conf"
    lines = conf_file.read_text().splitlines()
    coh = next(folder.glob("coh_*.snaphu.img")).name
    fixed = [f"CORRFILE        {coh}" if re.match(r"\s*CORRFILE(\s|$)", ln) else ln for ln in lines]
    if not any(re.match(r"\s*CORRFILE\s", ln) for ln in fixed):
        fixed.append(f"CORRFILE        {coh}")
    conf_file.write_text("\n".join(fixed) + "\n")
    command = next(ln for ln in fixed if "snaphu -f" in ln).lstrip("# ").split()
    return command, coh


def _pid_alive(pid: int) -> bool:
    import os
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def run(folder: Path, force: bool = False) -> Path:
    """Run SNAPHU in ``folder``. Returns the ``UnwPhase*.snaphu.hdr`` header to import back into SNAP.

    A ``snaphu.lock`` file (holding the PID of the running SNAPHU) prevents two processes from unwrapping the
    same interferogram; a second caller waits for the first to finish instead.
    """
    import os
    done, lock = folder / "snaphu.done", folder / "snaphu.lock"
    while lock.is_file() and _pid_alive(int(lock.read_text().split()[0] or 0)) and not done.is_file():
        time.sleep(30)
    if done.is_file() and list(folder.glob("UnwPhase*.snaphu.img")) and not force:
        print(f"  SNAPHU                       exists  {folder.relative_to(cfg.ROOT)}")
    else:
        command, coh = fix_config(folder)
        t0 = time.time()
        proc = subprocess.Popen([str(find_snaphu())] + command[1:], cwd=folder, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        lock.write_text(f"{proc.pid}\n")
        out, _ = proc.communicate()
        lock.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"SNAPHU failed:\n{out[-2500:]}")
        done.write_text(f"{time.time() - t0:.0f}\n")
        print(f"  SNAPHU                       {time.time() - t0:6.0f} s  (CORRFILE = {coh})")
    return next(folder.glob("UnwPhase*.snaphu.hdr"))


def rewrap_check(folder: Path) -> dict:
    """Re-wrap the unwrapped phase and compare with SNAPHU's input phase.

    SNAPHU may only add integer multiples of 2π, so ``angle(exp(i(φ_unw − φ_wrap))))`` must be ~0 everywhere.
    This proves internal consistency, not that the number of cycles is the correct one.
    """
    # SNAPHU reads and writes raw native (little-endian) float32, whatever SNAP's .hdr claims.
    wrapped = read_envi(next(folder.glob("Phase*.snaphu.img")), byte_order="<")
    unwrapped = read_envi(next(folder.glob("UnwPhase*.snaphu.img")), byte_order="<")
    valid = (wrapped != 0) & np.isfinite(wrapped) & np.isfinite(unwrapped)
    diff = np.abs(np.angle(np.exp(1j * (unwrapped[valid].astype(np.float64) - wrapped[valid]))))
    cycles = np.round((unwrapped[valid] - wrapped[valid]) / (2 * np.pi))
    return {
        "Valid pixels": int(valid.sum()),
        "Max re-wrapping residual (rad)": float(diff.max()),
        "Pixels with residual > 1e-3 rad": int((diff > 1e-3).sum()),
        "Min 2π cycles added": int(cycles.min()),
        "Max 2π cycles added": int(cycles.max()),
        "Unwrapped phase range (rad)": f"{float(unwrapped[valid].min()):.1f} to {float(unwrapped[valid].max()):.1f}",
    }
