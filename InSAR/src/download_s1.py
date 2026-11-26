"""Search and download Sentinel-1 IW SLC products for the four-image sequence A-B-C-D.

Images B and C are fixed (the group's pair, 18 and 25 June 2026). Image A is the acquisition on the same
relative orbit and pass immediately *before* B; image D is the one immediately *after* C. Both must fully
cover the processing region (``config.PROCESSING_REGION``).

Sources
-------
* Copernicus Data Space Ecosystem (CDSE) OData catalogue: searching needs no account; downloading needs
  a free CDSE account (https://dataspace.copernicus.eu).
* Alaska Satellite Facility (ASF) search API: fallback; downloading needs a NASA Earthdata account.

Credentials
-----------
Set environment variables, or create ``InSAR/.env`` (git-ignored) with::

    CDSE_USERNAME=you@example.org
    CDSE_PASSWORD=********
    # optional fallback
    EARTHDATA_USERNAME=...
    EARTHDATA_PASSWORD=...

Usage (from ``InSAR/``)::

    uv run --project .. python -m src.download_s1                 # search only: show candidates A and D
    uv run --project .. python -m src.download_s1 --download A D  # download images A and D (~17 GB)
    uv run --project .. python -m src.download_s1 --download B C  # re-download B and C if missing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from shapely.geometry import shape

try:  # works both as ``python -m src.download_s1`` and when imported from the notebook
    from . import config as cfg
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import config as cfg

CDSE_CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
CDSE_DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
CDSE_TOKEN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
ASF_SEARCH = "https://api.daac.asf.alaska.edu/services/search/param"
REGISTRY = cfg.PROCESO / "scenes.json"
PARALLEL_CONNECTIONS = 4   # CDSE limit on concurrent downloads per user
SEARCH_CACHE = cfg.LITERATURE / "cdse_search_track33.json"


# ------------------------------------------------------------------------------------------------
# Credentials
# ------------------------------------------------------------------------------------------------
def load_env(path: Path = cfg.ROOT / ".env") -> None:
    """Minimal ``.env`` reader (KEY=VALUE lines); existing environment variables take precedence."""
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _credentials(user_var: str, pass_var: str) -> tuple[str, str] | None:
    load_env()
    u, p = os.environ.get(user_var), os.environ.get(pass_var)
    return (u, p) if u and p else None


# ------------------------------------------------------------------------------------------------
# Search
# ------------------------------------------------------------------------------------------------
def search_cdse(start: str, end: str, aoi_wkt: str = "POINT(-67.0 10.6)", use_cache: bool = True) -> list[dict]:
    """IW SLC products on relative orbit 33 (ascending) intersecting ``aoi_wkt`` between two ISO dates."""
    key = f"{start}|{end}|{aoi_wkt}"
    if use_cache and SEARCH_CACHE.is_file():
        cache = json.loads(SEARCH_CACHE.read_text())
        if cache.get("key") == key:
            return cache["products"]
    flt = (
        "Collection/Name eq 'SENTINEL-1'"
        " and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq 'IW_SLC__1S')"
        f" and Attributes/OData.CSC.IntegerAttribute/any(att:att/Name eq 'relativeOrbitNumber' and att/OData.CSC.IntegerAttribute/Value eq {cfg.TRACK['relative_orbit']})"
        f" and Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'orbitDirection' and att/OData.CSC.StringAttribute/Value eq '{cfg.TRACK['pass']}')"
        f" and OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}')"
        f" and ContentDate/Start gt {start}T00:00:00.000Z and ContentDate/Start lt {end}T00:00:00.000Z"
    )
    r = requests.get(CDSE_CATALOGUE, params={"$filter": flt, "$orderby": "ContentDate/Start asc", "$top": 100,
                                             "$expand": "Attributes"}, timeout=120)
    r.raise_for_status()
    products = []
    for p in r.json()["value"]:
        attrs = {a["Name"]: a["Value"] for a in p["Attributes"]}
        fp = shape(p["GeoFootprint"])
        products.append({
            "label": None,
            "name": p["Name"].removesuffix(".SAFE"),
            "id": p["Id"],
            "start": p["ContentDate"]["Start"],
            "end": p["ContentDate"]["End"],
            "platform": "Sentinel-1" + attrs.get("platformSerialIdentifier", "?"),
            "absolute_orbit": attrs.get("orbitNumber"),
            "relative_orbit": attrs.get("relativeOrbitNumber"),
            "pass": attrs.get("orbitDirection"),
            "polarisations": attrs.get("polarisationChannels"),
            "size_gb": round(p["ContentLength"] / 1e9, 2),
            "md5": next((c["Value"] for c in p.get("Checksum", []) if c.get("Algorithm") == "MD5"), None),
            "online": p.get("Online"),
            "footprint_wkt": fp.wkt,
            "covers_processing_region": covers_region(fp),
        })
    SEARCH_CACHE.write_text(json.dumps({"key": key, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "products": products}, indent=1))
    return products


def needed_region():
    """Part of the processing region imaged by image B: every other image must cover it."""
    from shapely import wkt
    b = cfg.resolve_scene("B")
    if not b.available:
        return cfg.PROCESSING_REGION
    import zipfile, re
    with zipfile.ZipFile(b.path) as z:
        m = z.read(next(n for n in z.namelist() if n.endswith("manifest.safe"))).decode()
    pts = [tuple(map(float, p.split(","))) for p in re.search(r"<gml:coordinates>([^<]+)", m).group(1).split()]
    footprint = wkt.loads("POLYGON((" + ", ".join(f"{lon} {lat}" for lat, lon in pts + pts[:1]) + "))")
    return cfg.PROCESSING_REGION.intersection(footprint)


def covers_region(footprint, tolerance_deg: float = 0.02) -> bool:
    need = needed_region()
    return bool(footprint.buffer(tolerance_deg).contains(need))


def search_asf(start: str, end: str, aoi_wkt: str = "POINT(-67.0 10.6)") -> list[dict]:
    """Fallback search through the ASF API (same criteria)."""
    r = requests.get(ASF_SEARCH, params={"platform": "Sentinel-1", "processingLevel": "SLC", "beamMode": "IW",
                                         "relativeOrbit": cfg.TRACK["relative_orbit"], "flightDirection": cfg.TRACK["pass"],
                                         "intersectsWith": aoi_wkt, "start": start, "end": end, "output": "geojson"},
                     timeout=120)
    r.raise_for_status()
    out = []
    for f in r.json()["features"]:
        p = f["properties"]
        out.append({"label": None, "name": p["sceneName"], "id": p["fileID"], "start": p["startTime"], "end": p["stopTime"],
                    "platform": p.get("platform"), "absolute_orbit": p.get("orbit"), "relative_orbit": p.get("pathNumber"),
                    "pass": p.get("flightDirection"), "polarisations": p.get("polarization"),
                    "size_gb": round(p.get("bytes", 0) / 1e9, 2), "md5": p.get("md5sum"), "online": True,
                    "url": p.get("url"), "footprint_wkt": shape(f["geometry"]).wkt, "covers_processing_region": None})
    return sorted(out, key=lambda x: x["start"])


def find_neighbours(window_days: int = 40, source: str = "cdse") -> dict[str, dict]:
    """Identify images A (just before B) and D (just after C) on the same track, plus B and C themselves."""
    b_start = datetime.fromisoformat(cfg.SCENES["B"].product_id.split("_")[5].replace("T", "")[:8])
    c_start = datetime.fromisoformat(cfg.SCENES["C"].product_id.split("_")[5].replace("T", "")[:8])
    start = (b_start - timedelta(days=window_days)).strftime("%Y-%m-%d")
    end = (c_start + timedelta(days=window_days)).strftime("%Y-%m-%d")
    products = search_cdse(start, end) if source == "cdse" else search_asf(start, end)
    # Keep products that cover the whole processing region (frames on this track are cut differently).
    usable = [p for p in products if p["covers_processing_region"] in (True, None)]
    by_name = {p["name"]: p for p in products}
    b, c = by_name.get(cfg.SCENES["B"].product_id), by_name.get(cfg.SCENES["C"].product_id)
    before = [p for p in usable if p["start"] < (b or {"start": b_start.isoformat()})["start"] and p["name"] != (b or {}).get("name")]
    after = [p for p in usable if p["start"] > (c or {"start": c_start.isoformat()})["start"] and p["name"] != (c or {}).get("name")]
    out = {}
    if before:
        out["A"] = before[-1]
    if b:
        out["B"] = b
    if c:
        out["C"] = c
    if after:
        out["D"] = after[0]
    for k, v in out.items():
        v["label"] = k
    return out


def save_registry(scenes: dict[str, dict]) -> None:
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.is_file() else {}
    reg.update({k: v["name"] for k, v in scenes.items()})
    REGISTRY.write_text(json.dumps(reg, indent=2))


# ------------------------------------------------------------------------------------------------
# Download
# ------------------------------------------------------------------------------------------------
def _cdse_token(user: str, password: str) -> str:
    r = requests.post(CDSE_TOKEN, data={"client_id": "cdse-public", "grant_type": "password", "username": user,
                                        "password": password}, timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


def _md5(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _stream(session: requests.Session, url: str, target: Path, headers: dict | None = None,
            expected_size: int | None = None, quiet: bool = False) -> None:
    """Resumable streaming download to ``target`` (``.part`` file until complete).

    A ``.part`` file is resumed with an HTTP Range request. HTTP 416 only means "complete" when the part
    already has the expected size; otherwise (e.g. servers that refuse ranges) the part is discarded.
    """
    part = target.with_suffix(target.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    if expected_size is not None and done == expected_size:
        part.rename(target)
        return
    h = dict(headers or {})
    if done:
        h["Range"] = f"bytes={done}-"
    with session.get(url, headers=h, stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code == 416:
            part.unlink(missing_ok=True)
            raise requests.exceptions.ConnectionError(f"server refused resuming at byte {done} (HTTP 416): restarting file")
        r.raise_for_status()
        mode = "ab" if (done and r.status_code == 206) else "wb"
        total = int(r.headers.get("Content-Length", 0)) + (done if mode == "ab" else 0)
        got, t0, last = (done if mode == "ab" else 0), time.time(), 0.0
        with part.open(mode) as f:
            for chunk in r.iter_content(chunk_size=1 << 22):
                f.write(chunk)
                got += len(chunk)
                if not quiet and time.time() - last > 15:
                    rate = (got - done) / max(time.time() - t0, 1) / 1e6
                    print(f"    {target.name[:40]}  {got / 1e9:6.2f} / {total / 1e9:.2f} GB  ({rate:.1f} MB/s)", flush=True)
                    last = time.time()
    if expected_size is not None and part.stat().st_size != expected_size:
        raise requests.exceptions.ConnectionError(f"incomplete file {part.name}: {part.stat().st_size} of {expected_size} bytes")
    part.rename(target)


# ------------------------------------------------------------------------------------------------
# CDSE file-by-file download (resumable)
# ------------------------------------------------------------------------------------------------
# CDSE builds the SAFE .zip on the fly and refuses HTTP Range requests on it ("Range requests are not
# supported for multi-object downloads"), so a dropped connection restarts a 7-10 GB transfer. The OData
# Nodes API serves every file of the SAFE folder individually *with* Range support, and manifest.safe
# lists an MD5 checksum for each file. The product is therefore downloaded file by file, verified, and
# packed into ``data/<product>.zip`` (same layout as the CDSE zip: <product>.SAFE/...).
class _CdseSession:
    def __init__(self, creds):
        self.creds, self.t = creds, 0.0
        self.s = requests.Session()

    def get(self) -> requests.Session:
        if time.time() - self.t > 400:          # access tokens live ~600 s
            self.s.headers["Authorization"] = f"Bearer {_cdse_token(*self.creds)}"
            self.t = time.time()
        return self.s


def _node_url(pid: str, parts: list[str], value: bool = False) -> str:
    path = "".join(f"/Nodes({p})" for p in parts)
    return f"https://download.dataspace.copernicus.eu/odata/v1/Products({pid}){path}" + ("/$value" if value else "/Nodes")


def _list_files(cs: _CdseSession, pid: str, parts: list[str]) -> list[tuple[list[str], int]]:
    r = cs.get().get(_node_url(pid, parts), timeout=120)
    r.raise_for_status()
    out = []
    for n in r.json()["result"]:
        child = parts + [n["Name"]]
        if n.get("ChildrenNumber", 0):
            out += _list_files(cs, pid, child)
        else:
            out.append((child, int(n["ContentLength"])))
    return out


def _manifest_md5(manifest: Path) -> dict[str, str]:
    """{relative path: md5} from the dataObjectSection of a manifest.safe."""
    import re
    text = manifest.read_text(errors="ignore")
    out = {}
    for href, md5 in re.findall(r'<fileLocation[^>]*href="\./([^"]+)"[^>]*/>\s*<checksum checksumName="MD5">([0-9a-fA-F]+)<', text):
        out[href] = md5.lower()
    return out


def _is_skipped(rel: str, polarisations) -> bool:
    """Measurement TIFFs of polarisations the pipeline does not use (annotation XMLs are always kept)."""
    import re
    if polarisations is None or not rel.startswith("measurement/"):
        return False
    m = re.search(r"-slc-(vv|vh|hh|hv)-", rel)
    return bool(m) and m.group(1).upper() not in {p.upper() for p in polarisations}


def download_cdse_nodes(product: dict, creds, polarisations=(cfg.POLARISATION,)) -> Path:
    """Download a product file by file. ``polarisations=None`` fetches every measurement TIFF; by default only
    the polarisation the pipeline processes (VV), which SNAP reads fine and saves ~45 % of the volume."""
    import zipfile
    target = cfg.DATA / f"{product['name']}.zip"
    safe_name = f"{product['name']}.SAFE"
    staging = cfg.DATA / f"{safe_name}.download"
    cs = _CdseSession(creds)
    files = _with_retries(lambda: _list_files(cs, product["id"], [safe_name]), staging)
    skipped = [p for p in files if _is_skipped("/".join(p[0][1:]), polarisations)]
    files = [p for p in files if p not in skipped]
    if skipped:
        print(f"    skipping {len(skipped)} measurement file(s) of unused polarisations "
              f"({sum(s for _, s in skipped) / 1e9:.2f} GB)", flush=True)
    total = sum(size for _, size in files)
    print(f"    {len(files)} files, {total / 1e9:.2f} GB (file-by-file, resumable)", flush=True)
    t0 = time.time()

    def fetch(item):
        parts, size = item
        local = staging.joinpath(*parts[1:])
        local.parent.mkdir(parents=True, exist_ok=True)
        if not (local.is_file() and local.stat().st_size == size):
            # one session per file: requests.Session is not thread-safe
            own = _CdseSession(creds)
            _with_retries(lambda: _stream(own.get(), _node_url(product["id"], parts, value=True), local,
                                          expected_size=size, quiet=True), local)
        return parts[-1], size

    # Small files first (manifest, annotation), then the measurement TIFFs in parallel: CDSE throttles each
    # connection, and allows up to 4 concurrent connections per user.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    got = 0
    with ThreadPoolExecutor(max_workers=PARALLEL_CONNECTIONS) as pool:
        futures = [pool.submit(fetch, it) for it in sorted(files, key=lambda x: x[1])]
        for fut in as_completed(futures):
            name, size = fut.result()
            got += size
            if size > 50_000_000:
                print(f"    done {name[:45]}  {got / 1e9:6.2f} / {total / 1e9:.2f} GB  "
                      f"({got / max(time.time() - t0, 1) / 1e6:.2f} MB/s average)", flush=True)
    checks = _manifest_md5(staging / "manifest.safe")
    bad = [rel for rel, md5 in checks.items() if (staging / rel).is_file() and _md5(staging / rel) != md5]
    missing = [rel for rel in checks if not (staging / rel).is_file() and not _is_skipped(rel, polarisations)]
    if bad or missing:
        for rel in bad:
            (staging / rel).unlink()
        raise RuntimeError(f"MD5 check failed for {bad}, missing {missing}; re-run to fetch them again")
    n_checked = sum(1 for rel in checks if (staging / rel).is_file())
    print(f"    MD5 verified for {n_checked} files ({len(checks) - n_checked} skipped measurement files of unused "
          f"polarisations); packing {target.name}", flush=True)
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in sorted(p for p in staging.rglob("*") if p.is_file()):
            rel = f.relative_to(staging).as_posix()
            # SNAP mis-maps bands when only *some* sub-swaths have a polarisation's TIFF: pack a consistent set.
            if not rel.endswith(".part") and not _is_skipped(rel, polarisations):
                z.write(f, f"{safe_name}/{rel}")
    tmp.rename(target)
    import shutil
    shutil.rmtree(staging)
    return target


def _with_retries(attempt, target: Path, max_attempts: int = 30):
    """Call ``attempt`` (returning its value), retrying and resuming ``.part`` files after dropped connections.

    Only attempts that make no progress count against ``max_attempts``: an unstable server that drops the
    connection every few hundred MB still completes the file.
    """
    part = target.with_suffix(target.suffix + ".part")
    last_size, n = -1, 0
    while True:
        size_now = part.stat().st_size if part.exists() else 0
        n = 1 if size_now > last_size and last_size >= 0 else n + 1
        last_size = size_now
        if n > max_attempts:
            break
        try:
            return attempt()
        except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.Timeout, requests.exceptions.HTTPError) as e:
            if isinstance(e, requests.exceptions.HTTPError) and e.response is not None and e.response.status_code in (401, 403, 404):
                raise
            part = target.with_suffix(target.suffix + ".part")
            got = part.stat().st_size / 1e9 if part.exists() else 0
            wait = min(10 * n, 120)
            print(f"    connection problem ({type(e).__name__}); {got:.2f} GB kept, retry {n}/{max_attempts} in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Download of {target.name} failed after {max_attempts} attempts")


def download(product: dict, source: str = "cdse", all_polarisations: bool = False) -> Path:
    """Download one product into ``data/`` and verify its MD5 checksum when the catalogue provides one."""
    target = cfg.DATA / f"{product['name']}.zip"
    if target.is_file():
        print(f"  {target.name}: already in data/")
        return target
    print(f"  Downloading {product['name']} ({product['size_gb']} GB) from {source.upper()}")
    if source == "cdse":
        creds = _credentials("CDSE_USERNAME", "CDSE_PASSWORD")
        if not creds:
            raise RuntimeError("Set CDSE_USERNAME and CDSE_PASSWORD (environment or InSAR/.env).")
        return download_cdse_nodes(product, creds, polarisations=None if all_polarisations else (cfg.POLARISATION,))
    else:
        creds = _credentials("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD")
        if not creds:
            raise RuntimeError("Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD (environment or InSAR/.env).")

        class _EarthdataSession(requests.Session):  # keep credentials across the URS redirect
            def rebuild_auth(self, prepared, response):
                return

        def attempt():
            s = _EarthdataSession()
            s.auth = creds
            _stream(s, product["url"], target)
        _with_retries(attempt, target)
    if product.get("md5"):
        got = _md5(target)
        if got.lower() != product["md5"].lower():
            target.rename(target.with_suffix(".zip.corrupt"))
            raise RuntimeError(f"MD5 mismatch for {target.name}: {got} != {product['md5']}")
        print(f"  MD5 verified ({got})")
    return target


def candidates_table(scenes: dict[str, dict]):
    import pandas as pd
    rows = []
    for k in ("A", "B", "C", "D"):
        if k in scenes:
            p = scenes[k]
            rows.append({"Image": k, "Product": p["name"], "Platform": p["platform"], "Start (UTC)": p["start"][:19],
                         "Abs. orbit": p["absolute_orbit"], "Rel. orbit": p["relative_orbit"], "Pass": p["pass"],
                         "Pol.": p["polarisations"], "Size (GB)": p["size_gb"],
                         "In data/": (cfg.DATA / f"{p['name']}.zip").is_file(), "CDSE id": p["id"]})
    return pd.DataFrame(rows).set_index("Image")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", nargs="*", metavar="LABEL", help="labels to download (A B C D); omit to only search")
    ap.add_argument("--source", choices=["cdse", "asf"], default="cdse")
    ap.add_argument("--refresh", action="store_true", help="ignore the cached catalogue search")
    ap.add_argument("--all-polarisations", action="store_true",
                    help="also download measurement TIFFs of polarisations the pipeline does not use (VH)")
    a = ap.parse_args(argv)
    if a.refresh:
        SEARCH_CACHE.unlink(missing_ok=True)
    scenes = find_neighbours(source=a.source)
    import pandas as pd
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(candidates_table(scenes))
    save_registry({k: v for k, v in scenes.items() if k in ("A", "D")})
    for label in a.download or []:
        label = label.upper()
        if label not in scenes:
            print(f"  No candidate found for image {label}")
            continue
        download(scenes[label], source=a.source, all_polarisations=a.all_polarisations)


if __name__ == "__main__":
    main()
