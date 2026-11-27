# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Context & Scope Boundaries

`InSAR/` is an assignment folder inside the `Geopositioning-and-Navigation` repository (sibling folders include `GNSS/` and `Old/`).

- **Working directory:** Claude is invoked inside `InSAR/`.
- **Allowed parent-folder interactions:** You may interact with the parent directory (`..`) **only** for:
  1. Python environment management via `uv` (`../pyproject.toml`, `../uv.lock`, `../.venv`, Python 3.14).
  2. Git / ignore configuration (`../.gitignore`, `../.git`) when strictly needed for repository hygiene.
- **Strict boundary rule:** Do **not** modify, create, or delete files in any other folder outside `InSAR/` (such as `GNSS/`, `Old/`, or unrelated files in `..`).
- **Language:** Write all new code, docstrings, comments, notebook prose, figure titles, axis labels, and legends in **English** as specified by the project prompt, while keeping factual references to local files, datasets, and geographic features accurate.

## Local Files & Reference Archives in `InSAR/`

- `data/`: Holds raw Sentinel-1 SLC `.zip` products (several GB) and any `.shp` AOI files.
- `Imagenes_banda1.zip` and `Imagenes_banda2.zip`: Located in `InSAR/` (not inside `data/`). Use them as initial reference/guide archives—inspect their contents, extract relevant files/extents/references when needed for verification or comparison, and clean up temporary extracted folders/archives once verified as instructed.
- Other reference files in `InSAR/` may include `Grupo 4 - INSAR.eml`, `area_interes_grupo4.shp` (EPSG:3857, bare `.shp` without `.shx`/`.dbf`—open with `SHAPE_RESTORE_SHX=YES`), `inSAR.jpg`, `B1_PASO_12_*.zip`, `B2_PASO12_*.zip`, and the existing `.ipynb` notebook.

## Environment & External Tools

- **Python environment:** Managed with `uv` from the repo root (`..`), using `../.venv` (Jupyter kernel `.venv`). Run commands via `uv run --project .. ...` or `../.venv/bin/python` / `../.venv/bin/jupyter` as appropriate.
- **ESA SNAP & SNAPHU:** Discover `gpt` and `snaphu` dynamically across platforms (environment variables, `PATH`, and standard install locations such as `~/esa-snap/bin/gpt` and `~/.snap/auxdata/snaphu*/bin/snaphu` on Linux, plus standard macOS/Windows paths), setting executable permissions only on POSIX systems. SNAP downloads SRTM 1Sec DEM and orbit files on demand and requires network access on first run.

## Commands (run from `InSAR/`)

```bash
uv run --project .. python -m src.pipeline BC            # run/resume the full chain for a pair (BC, AB, CD, AD)
uv run --project .. python -m src.download_s1            # search CDSE for images A/D (no download)
uv run --project .. python -m src.download_s1 --download A D   # needs CDSE_USERNAME/CDSE_PASSWORD (env or InSAR/.env)
uv run --project .. python -m src.reference_check        # compare BC with the group's SNAP-GUI products
uv run --project .. python -c "from src import earthdata as ed; print(ed.login_test(cached=False))"   # Earthdata login test (EARTHDATA_USERNAME/PASSWORD)
uv run --project .. jupyter nbconvert --to notebook --execute --inplace insar_venezuela_2026.ipynb
```

## Architecture & Conventions

- **Layout:** `data/` (raw SAFE `.zip` + AOI `.shp`), `src/` (package), `insar_venezuela_2026.ipynb` (English orchestrator, only imports `src`), `proceso/` (all outputs, git-ignored):
  `images/<A-D>/` per-image split+orbit products shared by pairs · `pairs/<XY>/` per-pair SNAP chain, `snaphu/`, `geotiff/`, `summary.json` · `literature/` cached USGS/NASA/CDSE responses and NISAR GeoTIFFs · `verification/` reference-product check · `figures/` · `reference/` group SNAP-GUI archives · `processing_log.jsonl` per-operator timings · `scenes.json` image A/D product IDs written by the downloader.
- **Single source of configuration:** `src/config.py` (scene catalogue, pairs, `PROCESSING_REGION`, multilook/SNAPHU parameters, `ZONES`, `AOI_ZONES`, `REFERENCE_ZONE` = Valencia, `TRANSECTS`, `USGS_EVENT_IDS`, `EARLY_AUTOMATIC_MAINSHOCK`). The group AOI is always reported as three separate zones: Catia La Mar, Maiquetia airport and La Guaira. Never merge them: B–C medians are +10, +25 and +37 cm. Burst ranges are derived from annotation geolocation grids, not hard-coded. Image B's bursts intersecting `PROCESSING_REGION` define the extent, and images A, C and D use the bursts covering the same ground (`metadata.matching_bursts`, centroid-in-burst). Burst numbers differ between frames: A = IW1 5–9, IW2 5–7, IW3 6–7, while B/C = IW1 1–5, IW2 1–3, IW3 1–2.
- **Downloads:** CDSE refuses HTTP Range on whole-product zips. `download_s1` therefore fetches each SAFE file via the OData Nodes API, with resume and retries, checks each against the MD5 in `manifest.safe`, and packs `data/<product>.zip` (ZIP_STORED). The catalogue MD5 does not apply to these repacked zips. VV-only zips must not contain *any* VH measurement TIFF: a partial set (e.g. only IW1 VH) makes SNAP map IW2 to the wrong file ("default product width ... must be greater or equal than the pixel region width").
- **Resumability:** `snap.gpt` skips a step only if `<name>.dim` **and** `<name>.done` exist; SNAPHU uses `snaphu.done`. To recompute a step delete its `.dim/.data/.done` and all downstream products. Per-pair `*_stack*` products are deleted after the interferogram (`cleanup=True`).
- **Known SNAP 14 / SNAPHU problems (already handled in code):**
  - `SnaphuExport` has no `tileExtensionPercent` parameter.
  - `Terrain-Correction` crashes ("/ by zero") if `mapProjection="EPSG:4326"` is passed, so the default projection is used.
  - SNAP labels the SNAPHU input files (`Phase*/coh*.snaphu.hdr`) `byte order = 1`, but they are native little-endian (`unwrap.rewrap_check` forces `<f4`).
  - SNAPHU runs as a **single tile** (`config.SNAPHU`, about 3 h for the 10-burst pair). The 4 × 4-tile run (about 9 min) produced tile-seam cycle errors. The comparison is in `proceso/verification/unwrapping_tiles.*`.
- **Multi-pair result (§12):** All four pairs are processed. Wrapped phases close, so the unwrapped closure AD − (AB + BC + CD) is whole fringes (`analysis.integer_cycles`, remainder about 0.2 cm):
  - 0 at Valencia, ±1 fringe inland;
  - 6–9 fringes on the coastal strip, which is isolated by the decorrelated coastal range.

  GNSS at Caracas, and NISAR GUNW across El Ávila (relative to Caracas), favour the A–D level in the east. B–C AOI values are lower bounds: A–D gives Catia La Mar +38, airport +52 and La Guaira +61 cm. In the west (Puerto Cabello) NISAR lies between B–C and A–D, so neither pair is right there. Null-pair "ramps" are mostly basin-versus-coast steps. `proceso/run_remaining_pairs.sh` runs AB/CD/AD detached (two SNAPHU at a time).
- **Notebook:** edit `insar_venezuela_2026.ipynb` directly, keep all prose in English, and re-execute with nbconvert. Every code cell with output must be followed directly by a markdown cell that interprets it. Those cells quote numbers from the outputs (zone medians, GNSS, NISAR and GUNW statistics, transect values), so re-check them after any reprocessing.
- **Colours (`src/plotting.py`):**
  - Displacement and distance maps go through `pl.show_disp`: `RdYlBu`, positive = toward the satellite ≈ west = blue, as on the NASA EO map; fixed limits ±50 cm.
  - Wrapped phase uses `pl.PHASE_CMAP = "hsv"`.
  - Coherence (grey) and DEM (terrain) keep their own colormaps.
  - `pl.show` marks the data min/max on every colour bar.
  - `pl.match_displacement_cmap` and `pl.match_phase_cmap` hold the quantitative justification.
- **Earthdata (`src/earthdata.py`):**
  - Credentials are sent only to `urs.earthdata.nasa.gov` (`EarthdataSession`). Never let auth headers follow redirects to S3/CloudFront.
  - NISAR L2 GUNW (~2.2 GB each) are read partially through HTTP range requests (`RangeFile` + h5py). Subsets are cached as GeoTIFFs in `proceso/literature/nisar_gunw/`, about 10 min per product on first use.
  - GUNW sign: away = λ/(4π)·(φ − φ_iono), verified against the ImageServer layer (r 0.996). The ionosphere correction changes long-baseline levels by about 15 cm, so only use local level differences.
- **Event facts:** USGS ComCat reviewed origins (event-detail service, cached, last revised 2026-09-04): Mw 7.2 `us6000t7zc` 22:04:31 UTC at 68.556 W 10.371 N; Mw 7.5 `us6000t7zp` 22:05:04 UTC at 67.221 W 10.596 N (20 km W of Catia La Mar). The early automatic mainshock location 10.4351 N 68.4716 W, drawn on the NASA EO map, is superseded. Only show it labelled as such (`pl.decorate(..., superseded=True)`).
- **Map markers:** `config.USE_NASA_MAP_EPICENTERS` controls which earthquake markers maps draw. The notebook sets it at the top of its first cell (currently `True`). All maps draw markers through `pl.decorate` → `pl.map_events`.
  - `True`: only the two NASA EO map bullseyes (`config.NASA_MAP_EPICENTERS`): mainshock 10.4351 N 68.4716 W and foreshock ≈ 10.35 N 68.52 W, calibrated from the image, accurate to about ±10 km. They are labelled "NASA map position".
  - `False`: the reviewed USGS epicentres, plus the M5.0 aftershock and superseded markers where requested. NISAR layers on the NASA ImageServer are positive = *away* from the satellite (left-looking); `validation.NISAR_SIGN` converts them.
- **Pipeline conventions:**
  - Wrap SNAP `gpt` calls cleanly, skipping existing `.dim` targets unless invalidated or forced to recompute.
  - Run SNAPHU (`DEFO` statistical cost mode, `MCF` initialization) outside SNAP, patching empty `CORRFILE` entries in `snaphu.conf` before importing back via `SnaphuImport`.
  - Read ENVI `.img`/`.hdr` bands using endianness from `.hdr` (`>f4` for SNAP) and grid transforms from `.dim` (`IMAGE_TO_MODEL_TRANSFORM`), masking `0` as no-data and using coherence (`coh > 0.4`) to define reliable pixels.
  - Express LOS displacement in **cm** (positive toward the radar/satellite), referenced to the median of reliable pixels in a far-field reference box outside the coseismic deformation zone.
  - Derive band names dynamically from `.dim` metadata rather than hard-coding dates.
- **Large artifacts:** Never stage or commit multi-gigabyte `.zip` archives, `.img` rasters, or bulky `proceso/` outputs to Git.