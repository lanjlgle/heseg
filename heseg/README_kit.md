# heseg_kit — H&E nucleus segmentation (GPU), fully self-contained

Includes its own CPython, all Python packages and the model. No conda, no
system Python, no `--system-site-packages`.

```
heseg_kit/
├── python/              bundled CPython 3.11.10 (python-build-standalone)
├── env/                 venv on top of python/ (all wheels installed here)
├── heseg/               package
├── model/stardist_models/latest/   10x Space Ranger 4.1.0 StarDist model
├── setup_env.sh         rebuild python/ + env/ (downloads ~30 MB + ~1.5 GB)
├── run.sh               run a script inside env/ (sets LD_LIBRARY_PATH)
├── segment_folder.sh    batch entry point
├── segment_folder.py    batch driver
├── make_panels.py       random-region overlays
└── README.md
```

开发过程与关键决策记录见 `log.md`。

## Why CUDA 11.8 / ORT 1.16.3

The node runs CentOS 7 (glibc 2.17), so pip only offers
`onnxruntime-gpu<=1.16.3`, built against CUDA 11.8 + cuDNN 8. The kit installs
user-space CUDA 11.8 libraries **inside `env/`** and points `LD_LIBRARY_PATH`
there (`run.sh`). Nothing outside the kit is touched and the system CUDA 12.x
stays untouched.

## Setup (one command, no prerequisites)

```bash
cd heseg_kit
./setup_env.sh            # first time
./setup_env.sh --force    # full rebuild
```

Downloads come from npmmirror (Python) and the Tsinghua PyPI mirror. After
setup the kit is offline-capable.

## Run

```bash
# segment every image in one or more folders; each gets a sibling <folder>_segment
./segment_folder.sh /path/to/HE_images [more_folders ...] --provider cuda

# options
--tile 1024 --overlap 128 --batch 0 --candidates peaks --dup-dist 2
--nms-procs 0 --regions 5 --region-size 500 --rasterize --geojson --force --limit N --quiet
```

Output layout:

```
parent/
├── HE_images/                 input (untouched)
└── HE_images_segment/
    ├── <image stem>/
    │   ├── run_metrics.json     completion marker (always written last, atomically)
    │   ├── panels.jpg           5 random region overviews (default; --regions 0 = off)
    │   ├── panels_regions.json  picked regions [x, y, nuclei]
    │   ├── nucleus_instance_mask.tif       (only with --rasterize)
    │   └── nucleus_segmentations.geojson   (only with --geojson)
    ├── counts.csv              image,status,nuclei_total,width,height,runtime_s,regions,region_counts
    └── regions.csv             image,region_id,x,y,size,nuclei
```

**Idempotent**: an image is skipped when `<stem>/run_metrics.json` exists. Use
`--force` to redo.

## Live progress

- Terminal (stdout is a TTY): one line refreshed in place with `\r`, throttled
  to once per second; a newline is printed when the image finishes.
- Redirected stdout (`nohup ... > run.nohup`, cron): stdout is line-buffered, so
  each image that is actually segmented logs `[i/N] segment <file>` when it
  starts and `[i/N] done <file>: <nuclei> nuclei in <s>` when it finishes, in
  real time. Images skipped because `run_metrics.json` already exists log
  `[i/N] skip <file> (already segmented)` in real time too, but skipped rows
  are omitted from the final summary. Per-tile progress is still written to
  `<out_dir>/progress.txt`
  (overwritten each time, final line ends with `done`):

```bash
watch -n 2 cat <out>/progress.txt      # e.g. [1234/14362] tiles  nuclei=...  infer=...s  nms=...s
```

`--quiet` also skips console output but still updates `progress.txt` when
stdout is not a terminal.

## Progress monitor

`heseg_monitor.py` scans a root folder that holds date folders (each with
`<project>/` input folders and `<project>_segment/` outputs) and writes
`<root>/HE_SEGMETNT_SUMMARY.xlsx`.

Rules:

- only date folders on/after `--since` (default `2026-12-14`) are counted;
  non-date folders are ignored; older folders used Space Ranger;
- images = top-level `*.tif` / `*.tiff` in each project folder (`X.ome.tif` is
  ignored when `X.tif` exists alongside; an `.ome.tif` without a plain `.tif`
  sibling is still counted); projects with no image are skipped;
- done = `<project>_segment/<stem>/run_metrics.json` exists (the atomic
  completion marker written at the end; mask/GeoJSON are optional);
- sheet columns: `date, project, progress, status, updated_at`
  - TOTAL row first: `progress` = `done/total` (e.g. `3/5`), `status` =
    `complete` when everything is done;
  - then one row per project (`status` = `complete` / `in_progress` / `not_started`);
  - every `status` cell is coloured: `complete` green (`C6EFCE`),
    `in_progress` yellow (`FFEB9C`), `not_started` red (`FFC7CE`);
- the xlsx is written atomically (temp + rename). If the target is open in
  Excel/WPS (locked over the share), the fresh data goes to
  `HE_SEGMETNT_SUMMARY.latest.xlsx`, a `WARNING` is logged, and the next scan
  retries; once the file is closed the main xlsx is replaced and the fallback
  removed.

Requires `openpyxl` (installed in `env/` by `setup_env.sh`), so run it with the
kit's `env/bin/python`:

```bash
# one scan (cron / manual)
./env/bin/python heseg_monitor.py /path/to/spaceranger_cellsegment_out --once

# refresh every 10 minutes (loop mode)
nohup ./env/bin/python heseg_monitor.py /path/to/spaceranger_cellsegment_out --interval 600 \
  > /path/to/spaceranger_cellsegment_out/heseg_monitor.log 2>&1 &

# or cron:
# */10 * * * * /path/to/heseg_kit/env/bin/python /path/to/heseg_kit/heseg_monitor.py /path/to/spaceranger_cellsegment_out --once >> /path/to/monitor.log 2>&1
```

## Verified on this node (RTX 4060 Ti)

| slide | size | nuclei | time |
|---|---|---|---|
| LU4505 HS-T4872 | 50044×32872 | 313,224 | 409 s |
| LU9681 HP-F6340-2 | 60043×31826 | 299,422 | 428 s |

Per-tile inference: ~45–58 ms (GPU) vs ~187 ms (CPU).

## Notes

- Only nuclei are segmented; no bin→cell assignment.
- Mask rasterisation is **off by default**; add `--rasterize` to write
  `nucleus_instance_mask.tif`. Without it only counts/metrics + overview panels
  are written (a stale mask in the output folder is removed). `run_metrics.json`
  alone determines completion.
- Overview panels (`panels.jpg` + `panels_regions.json`) are written **by
  default: 5 random 500×500 regions** (`--regions 5 --region-size 500`; set
  `--regions 0` to disable). They are rendered directly from the kept polygons
  (same green boundary overlay as before), so no full-slide mask is built and
  the cost is only a few seconds per slide (mostly reading 5 small image crops);
  `timing_s.panels` records it. Regions are picked from a deterministic pool of
  random candidates (seed = crc32(filename)), preferring non-overlapping
  regions with ≥30 nuclei, then relaxing like the old `make_panels.py`.
- GeoJSON is **not written by default**; add `--geojson` to emit
  `nucleus_segmentations.geojson` (a stale GeoJSON is removed when disabled).
- `--candidates peaks` (default) is ~3× faster than `dense` with ~1.5% fewer nuclei.
- NMS runs in a small low-priority process pool by default (`--nms-procs 0` = auto 2–4 workers, chosen from CPU affinity/cgroup quota/load average; `nice +10`; bounded in-flight queue; auto mode reduces in-flight concurrency to 1 when the host is busy, but keeps one background worker overlapping inference). `--nms-procs 1` forces serial, `>1` fixes the count. Results are identical to serial (algorithm unchanged). For CPU inference set `--intra-threads` (e.g. 32) so spare cores remain for NMS workers.
- `run_metrics.json` now includes detailed timing buckets: `tile_read`, `inference`, `candidates`, `nms_wait`, `nms_compute`, `nms_polygon_coords`, `nms_setup`, `nms_stage1`, `nms_stage2`, `nms_poly_build`, `nms_intersection`, `nms_grid`, plus config fields `nms_procs`, `nms_pool_size`, `nms_mode`, `cpus_available`, `loadavg_start`.
- Whole-slide masks are ~50–55 MB compressed (uint32 instance ids).
- Malformed JPEG tiles (e.g. SOF height 255 instead of 256 in some KFBIO slides
  taller than 65535 px) are decoded tile-by-tile with zero padding as a
  fallback; a failed image is recorded as `status=failed` in `counts.csv`
  (`error.txt` in its folder) and does not stop the rest of the batch.
- `heseg` does not need the Space Ranger python code; the kit only reuses its
  ONNX model.
