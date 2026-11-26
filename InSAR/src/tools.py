"""Cross-platform discovery of the external programs used by the pipeline (SNAP ``gpt`` and SNAPHU).

Search order for each tool:

1. Environment variable (``SNAP_GPT_PATH`` / ``SNAPHU_PATH``). It may point to the executable or to
   an installation folder.
2. The system ``PATH``.
3. Standard install locations on Linux, macOS and Windows.

For SNAPHU, ``~/.snap/etc/snap.properties`` (``SNAPHU_TOOL_EXE``) is also honoured, because SNAP's
own installer records the folder where it unpacked SNAPHU there.
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
from functools import lru_cache
from pathlib import Path

IS_WINDOWS = platform.system() == "Windows"
EXE = ".exe" if IS_WINDOWS else ""


def _executable(candidate: Path, name: str) -> Path | None:
    """Return ``candidate`` (or ``candidate/bin/name``) if it exists as a file."""
    candidate = Path(candidate).expanduser()
    options = [candidate] if candidate.is_file() else [candidate / "bin" / f"{name}{EXE}", candidate / f"{name}{EXE}"]
    if IS_WINDOWS and candidate.suffix == "":
        options.append(candidate.with_suffix(".exe"))
    return next((o for o in options if o.is_file()), None)


def ensure_executable(path: Path) -> Path:
    """Add the executable bit on POSIX systems (zip-extracted binaries often lose it)."""
    if os.name == "posix":
        mode = path.stat().st_mode
        if not mode & stat.S_IXUSR:
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _snap_properties() -> dict[str, str]:
    props = {}
    f = Path.home() / ".snap" / "etc" / "snap.properties"
    if f.is_file():
        for line in f.read_text(errors="ignore").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip().replace("\\:", ":")
    return props


@lru_cache
def find_gpt() -> Path:
    """Locate the SNAP Graph Processing Tool (``gpt``)."""
    candidates: list[Path] = []
    if env := os.environ.get("SNAP_GPT_PATH"):
        candidates.append(Path(env))
    if which := shutil.which("gpt"):
        candidates.append(Path(which))
    home = Path.home()
    candidates += [home / "esa-snap", home / "snap", Path("/opt/esa-snap"), Path("/opt/snap"), Path("/usr/local/esa-snap"),
                   Path("/Applications/esa-snap.app/Contents/MacOS"), Path("/Applications/snap/bin"), Path("/Applications/esa-snap")]
    for root in (os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA"), r"C:\Program Files"):
        if root:
            candidates += [Path(root) / "esa-snap", Path(root) / "snap", Path(root) / "Programs" / "esa-snap"]
    for c in candidates:
        if (exe := _executable(c, "gpt")) is not None:
            return ensure_executable(exe)
    raise FileNotFoundError("SNAP 'gpt' not found. Install ESA SNAP (https://step.esa.int) or set SNAP_GPT_PATH.")


@lru_cache
def find_snaphu() -> Path:
    """Locate the SNAPHU executable."""
    candidates: list[Path] = []
    if env := os.environ.get("SNAPHU_PATH"):
        candidates.append(Path(env))
    if which := shutil.which("snaphu"):
        candidates.append(Path(which))
    if tool := _snap_properties().get("SNAPHU_TOOL_EXE"):
        candidates.append(Path(tool))
    for aux in (Path.home() / ".snap" / "auxdata", Path(os.environ.get("APPDATA", "~")) / "SNAP" / "auxdata"):
        candidates += sorted(Path(aux).expanduser().glob("snaphu*"), reverse=True)
    candidates += [Path("/usr/local/bin/snaphu"), Path("/opt/homebrew/bin/snaphu"), Path("/usr/bin/snaphu")]
    for c in candidates:
        if (exe := _executable(c, "snaphu")) is not None:
            return ensure_executable(exe)
    raise FileNotFoundError("SNAPHU not found. Install it from SNAP (Tools > Plugins) or set SNAPHU_PATH.")


def describe_tools() -> dict[str, str]:
    """Paths and versions of the external tools, for the notebook's environment table."""
    gpt = find_gpt()
    version = ""
    for f in (gpt.parent.parent / "VERSION.txt", gpt.parent / "VERSION.txt"):
        if f.is_file():
            version = f.read_text().strip().splitlines()[0]
            break
    return {"SNAP gpt": str(gpt), "SNAP version": version or "unknown", "SNAPHU": str(find_snaphu()),
            "OS": f"{platform.system()} {platform.release()}", "CPU cores": str(os.cpu_count())}
