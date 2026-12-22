# heseg

Standalone H&E nucleus segmentation built on the StarDist/ONNX model, **without**
the Martian pipeline. Designed for GPU throughput.

## Why

Space Ranger's nucleus segmentation runs 1024² tiles one at a time on CPU. On a
GPU the same U-Net can process a batch of tiles per call, and the per-tile NMS
and rasterisation can run in parallel. This tool keeps the model math identical
(coordinates, thresholds, min-area overlap NMS) while replacing the scheduler.

## Install

```powershell
# CPU
pip install -e heseg

# NVIDIA (pick one)
pip install onnxruntime-gpu      # CUDA 12.x + cuDNN 9
pip install onnxruntime-directml # any DX12 GPU, Windows (slower than CUDA)
```

With the project-local Python used during development:

```powershell
.tools\python.cmd -m pip install -e heseg
```

If you install `onnxruntime-gpu` on Windows, make sure `cudnn64_9.dll`,
`cublas64_12.dll` etc. are visible (usually by adding the CUDA bin dirs to PATH).

## Usage

```powershell
# without installing (from the workspace root)
$env:PYTHONPATH = "$PWD\heseg"
.tools\python.cmd -m heseg segment -i H_E.tif -o out --provider cuda --batch 16 --workers 4

# or install once
.tools\python.cmd -m pip install -e heseg
heseg segment -i H_E.tif -o out
```

```powershell
# quick sanity run on the first 9 tiles
.tools\python.cmd -m heseg segment -i H_E.tif -o out --limit-tiles 9

# throughput sweep (tiles/s per batch size) for tuning
.tools\python.cmd -m heseg bench -i H_E.tif --provider cuda --batches 1,2,4,8,16,32
```

Outputs:

```
out/
├── run_metrics.json                completion marker: providers, thresholds, timings, nucleus count
├── panels.jpg                      default: 5 random 500×500 region overlays (--regions, 0 = off)
├── panels_regions.json             default: picked regions [x, y, nuclei]
├── nucleus_instance_mask.tif       optional (--rasterize): uint32 instance mask (zlib)
└── nucleus_segmentations.geojson   optional (--geojson): QuPath-compatible polygons, cell_id starts at 1
```

## Options

| flag | default | meaning |
|---|---|---|
| `--tile` | 1024 | tile size; must be a multiple of `grid * 2^depth` (16 for the 10x model) |
| `--overlap` | 128 | context on each side; must exceed the largest nucleus radius |
| `--batch` | 8 | tiles per ONNX call; the main GPU knob |
| `--nms-procs` | 0 | NMS worker processes: 0 = auto (2–4, contention-aware), 1 = serial, >1 = fixed |
| `--workers` | 0 | legacy NMS worker threads (0 = off; prefer `--nms-procs`) |
| `--provider` | auto | `tensorrt` > `cuda` > `dml` > `openvino` > `cpu` |
| `--geojson` | off | also write `nucleus_segmentations.geojson` |
| `--rasterize` | off | also draw polygons into `nucleus_instance_mask.tif` |
| `--regions` / `--region-size` | 5 / 500 | overview panels (`panels.jpg` + `panels_regions.json`) rendered from kept polygons; 0 disables |
| `--prob-thresh` | model | default 0.5 |
| `--nms-thresh` | model | default 0.4 |
| `--min-area` | 0 | drop polygons smaller than N pixels |

## Design

1. **Core-ownership tiling.** Tiles overlap by `--overlap`, and each pixel of
   the image belongs to exactly one tile *core* (split at the midpoint of the
   shared context). A nucleus is emitted only by the tile that owns its centre,
   so no cross-tile de-duplication is needed.
2. **Batched inference.** All tiles of a batch go through one `session.run`.
   The model is NHWC (`YXC`), outputs `prob` at half resolution and `dist` with
   32 rays; candidate coordinates are multiplied by the model grid, distances
   are already in full-resolution pixels (same convention as StarDist).
3. **Per-tile NMS.** Candidates are thresholded, polygons are built from the
   star-convex rays, and greedy NMS uses `intersection / min(area)` > 0.4 — the
   same criterion Space Ranger uses. NMS runs per tile, which makes it
   embarrassingly parallel. By default a small low-priority process pool
   (`--nms-procs 0` = auto, 2–4 workers chosen from affinity/cgroup quota/load
   average; workers `nice +10`) overlaps NMS with the next batch's inference;
   the in-flight queue is bounded and auto mode shrinks concurrency (down to
   1 in-flight tile) when the host is busy, while still overlapping one
   background worker with inference. `--nms-procs 1` is serial, `>1` fixes
   the process count; the
   legacy `--workers` thread pool is still available but GIL-bound.
4. **Streaming output + timing breakdown.** Counts are computed from the
   NMS-kept polygons, and `run_metrics.json` is written atomically as the last
   step (completion marker). Overview panels (`panels.jpg`, default 5 regions)
   are rendered directly from the kept polygons: only polygons intersecting a
   deterministic pool of random candidate windows are retained during the run,
   so no full-slide mask is needed and memory stays small. Rasterising polygons
   into a memmapped mask is opt-in (`--rasterize`); GeoJSON serialisation is
   opt-in (`--geojson`) and streams one feature at a time. `timing_s` records `tile_read`,
   `inference`, `candidates`, `nms_wait`, `nms_compute` and the NMS internals
   (`nms_polygon_coords`, `nms_setup`, `nms_stage1`, `nms_stage2`,
   `nms_poly_build`, `nms_intersection`, `nms_grid`).

## Verified parity

Official `spaceranger-4.1.0` test H&E, 3072×3072 centre crop, CPU (`CPUExecutionProvider`):

| implementation | tiling | nuclei | wall time |
|---|---|---|---|
| repo code (`predict_instances`) | 3×3 tiles, 1024² | 18,083 | 33.5 s |
| repo code (`predict_instances_big`) | block 1024, overlap 256 | 18,083 | 95.8 s |
| **heseg** (`--dup-dist 0`, exact NMS) | 4×4 tiles, overlap 128 | 18,081 | 55.8 s |
| **heseg** (`--dup-dist 2`, default) | 4×4 tiles, overlap 128 | 17,897 | 22.2 s |
| **heseg** (`--dup-dist 4`) | 4×4 tiles, overlap 128 | 17,727 | 13.9 s |

`--dup-dist N` drops candidates within N px of a better one *before* geometric
NMS. It is the main speed/fidelity knob: 2 px keeps 99.1% of the nuclei,
4 px keeps 98.0% but cuts NMS cost by another ~3×.

Inference alone (excluding NMS and masks) went from ~13.5 s to **6.8 s** on CPU.
On CPU, larger `--batch` does *not* help (ORT already saturates the cores);
the batch payoff is on GPU, which is the point of this tool.

## GPU setup (Windows / NVIDIA)

1. Install CUDA 12.x + cuDNN 9, and make sure their `bin` directories are on
   `PATH` (`cudnn64_9.dll`, `cublas64_12.dll`, `cudart64_12.dll`).
2. `pip uninstall onnxruntime && pip install onnxruntime-gpu`
3. Check: `python -c "import onnxruntime as o; print(o.get_available_providers())"`
   must list `CUDAExecutionProvider`.
4. Run with `--provider cuda --batch 16 --workers 4`.

`--provider tensorrt --trt-fp16 --trt-cache cache/trt` usually gives another
1.5–2× after the first run builds the engine (the build is cached).

Memory rule of thumb for `--batch`: a 1024² tile needs ~12 MB input plus
activations; 8 GB of VRAM comfortably fits 16–32 tiles with FP16, 8–16 with FP32.
`heseg` automatically halves a batch and retries if the runtime runs out of
memory.

## Whole-slide images

`open_image` streams tiles from tiled/pyramidal TIFFs (Aperio SVS, KFBIO,
generic BigTIFF) through `tifffile` + `zarr`, so a 1.5 Gpx slide is never loaded
into RAM. Use `--roi x0,y0,w,h` to restrict a run.

Measured on a CentOS 7 node (RTX 4060 Ti 16 GB, ORT 1.16.3 CUDA EP,
Aperio/KFBIO WSI at 0.242 µm/px):

| ROI | tiles | inference | NMS | mask+geojson | total | nuclei |
|---|---|---|---|---|---|---|
| 4096² (dense candidates) | 25 | 1.23 s | 12.70 s | 1.31 s | 16.3 s | 4,269 |
| 4096² (peaks) | 25 | 1.37 s | 1.05 s | 1.21 s | **5.1 s** | 4,204 |
| 4096² (peaks, CPU) | 25 | 4.67 s | 1.10 s | 1.28 s | 8.3 s | 4,205 |
| 8192² (peaks) | 121 | 5.39 s | 4.66 s | 5.56 s | **19.9 s** | 16,680 |

Per-tile inference: **~45-58 ms on GPU vs ~187 ms on CPU** (3.4-4x), and the
whole 50044x32872 slide projects to roughly **8 minutes** at these settings.

Note for old clusters: glibc 2.17 (CentOS 7) limits pip to
`onnxruntime-gpu==1.16.3` (CUDA 11.8). On modern Linux or Windows use the
current `onnxruntime-gpu` with CUDA 12 + cuDNN 9 instead.

## Limitations

- Only nucleus/cell **counts + metrics** by default (optional mask with
  `--rasterize`, optional GeoJSON with `--geojson`); no bin→cell matrix, no clustering.
- No whole-slide formats (`.svs`, `.ndpi`) — convert to TIFF or JPEG first.
- No Rust/numba; NMS is shapely-based. Use `--workers` on many-core CPUs.
- The 10x model expects H&E at Visium HD pixel scale (~0.3 µm/px). Feeding a
  downsampled image produces few or no detections.
