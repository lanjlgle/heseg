"""End-to-end segmentation pipeline."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .export import GeoJsonWriter, write_mask
from .imaging import open_image, plan_tiles, read_tile
from .infer import Engine, candidates_from_tile
from .model import load_model_info
from .panels import MARGIN as PANEL_MARGIN
from .panels import make_candidates, render_panels, select_regions
from .post import nms, polygon_coords, rasterize_into


@dataclass
class SegmentConfig:
    image: str
    out_dir: str
    model_dir: str
    tile: int = 1024
    overlap: int = 128
    batch: int = 8
    workers: int = 0
    nms_procs: int = 0
    provider: str = "auto"
    device_id: int = 0
    intra_threads: int = 0
    prob_thresh: float | None = None
    nms_thresh: float | None = None
    dup_dist: float = 2.0
    candidates: str = "peaks"
    min_area: float = 0.0
    limit_tiles: int | None = None
    dtype: str = "uint32"
    trt_fp16: bool = False
    trt_cache: str | None = None
    keep_work: bool = False
    rasterize: bool = False
    write_geojson: bool = False
    panel_regions: int = 5
    panel_size: int = 500
    panel_seed: int | None = None
    verbose: bool = True
    roi: tuple[int, int, int, int] | None = None


def _post_tile(args):
    points, probs, dists, in_core, nms_thresh, dup_dist = args
    t0 = time.perf_counter()
    coords = polygon_coords(points, dists)
    stats = {"polygon_coords": time.perf_counter() - t0}
    keep = nms(coords, probs, nms_thresh, dup_dist=dup_dist, stats=stats)
    keep = keep[in_core[keep]]
    stats["post_total"] = time.perf_counter() - t0
    return coords[keep], probs[keep], stats


def _nms_worker_init(nice: int) -> None:
    """Make background NMS workers yield to the main inference path/others."""
    if nice and hasattr(os, "nice"):
        try:
            os.nice(nice)
        except OSError:
            pass


def _available_cpus() -> int:
    """CPUs we may actually run on: affinity, capped by cgroup quota."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:  # cgroup v2: "max 100000" or "200000 100000"
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if len(parts) >= 2 and parts[0] != "max":
            q, p = int(parts[0]), int(parts[1])
            if q > 0 and p > 0:
                n = min(n, max(1, q // p))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0 and p > 0:
            n = min(n, max(1, q // p))
    except (OSError, ValueError):
        pass
    return max(1, n)


def _loadavg() -> tuple[float, float, float]:
    try:
        return os.getloadavg()
    except (AttributeError, OSError):
        return (0.0, 0.0, 0.0)


def _choose_nms_procs(avail: int, cpu_only: bool, intra_threads: int) -> int:
    """Auto NMS process-pool size: small (2-4) and contention-aware.

    Never disables the pool on a busy host (only when we truly have 1 CPU):
    even one background NMS worker overlaps post-processing with GPU/ORT
    inference; ``_adaptive_cap`` throttles the number of in-flight tiles.
    """
    if avail <= 1:
        return 1
    ratio = _loadavg()[0] / max(1, avail)
    if cpu_only:
        ort = intra_threads if intra_threads and intra_threads > 0 else avail
        spare = avail - ort
    else:
        spare = avail
    if ratio >= 1.5 or spare <= 0:
        return 2
    if spare >= 8 and ratio < 0.5:
        return 4
    if spare >= 4 and ratio < 0.7:
        return 3
    return 2


def _adaptive_cap(pool_size: int, avail: int) -> int:
    """Runtime in-flight limit for auto mode; shrinks when the host is busy."""
    if pool_size <= 1:
        return 1
    ratio = _loadavg()[0] / max(1, avail)
    if ratio >= 1.5:
        return 1
    if ratio >= 1.0:
        return max(1, min(2, pool_size))
    if ratio >= 0.7:
        return max(1, min(3, pool_size))
    return pool_size


def run_segment(cfg: SegmentConfig) -> dict:
    t_start = time.perf_counter()
    info = load_model_info(cfg.model_dir)
    prob_thresh = cfg.prob_thresh if cfg.prob_thresh is not None else info.prob_thresh
    nms_thresh = cfg.nms_thresh if cfg.nms_thresh is not None else info.nms_thresh

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    engine = Engine(
        cfg.model_dir,
        info,
        provider=cfg.provider,
        device_id=cfg.device_id,
        intr_threads=cfg.intra_threads,
        trt_fp16=cfg.trt_fp16,
        trt_cache=cfg.trt_cache,
    )
    t_model = time.perf_counter() - t0

    t0 = time.perf_counter()
    src = open_image(cfg.image, cfg.roi)
    h, w = src.shape[:2]
    t_load = time.perf_counter() - t0

    if cfg.tile % max(info.div_by) != 0:
        raise ValueError(f"tile size must be a multiple of {max(info.div_by)}")

    specs = plan_tiles(h, w, cfg.tile, cfg.overlap)
    if cfg.limit_tiles:
        specs = specs[: cfg.limit_tiles]

    # batching only pays off on a GPU; on CPU each run already saturates the cores
    batch = cfg.batch if cfg.batch and cfg.batch > 0 else (
        1 if engine.providers == ["CPUExecutionProvider"] else 8
    )

    mask_dtype = np.uint16 if cfg.dtype == "uint16" else np.uint32
    mask_path = out_dir / "nucleus_instance_mask.tif"
    work = out_dir / ".mask.dat"
    if cfg.rasterize:
        mask = np.memmap(work, dtype=mask_dtype, mode="w+", shape=(h, w))
        mask[:] = 0
    else:
        mask = None
        mask_path.unlink(missing_ok=True)
        work.unlink(missing_ok=True)

    # run_metrics.json is the completion marker: remove any previous one before
    # starting, and write the new one atomically only after the whole run succeeds.
    metrics_path = out_dir / "run_metrics.json"
    metrics_tmp = out_dir / "run_metrics.json.tmp"
    metrics_path.unlink(missing_ok=True)
    metrics_tmp.unlink(missing_ok=True)

    geo_path = out_dir / "nucleus_segmentations.geojson"
    if cfg.write_geojson:
        writer = GeoJsonWriter(geo_path)
    else:
        writer = None
        geo_path.unlink(missing_ok=True)

    # Overview panels: 5 random regions drawn straight from kept polygons;
    # no full-slide mask is needed. Old panel files are always replaced.
    panel_n = max(0, int(cfg.panel_regions))
    panel_size = int(cfg.panel_size)
    panel_seed = cfg.panel_seed if cfg.panel_seed is not None else zlib.crc32(Path(cfg.image).name.encode("utf-8"))
    panel_path = out_dir / "panels.jpg"
    panel_json = out_dir / "panels_regions.json"
    panel_path.unlink(missing_ok=True)
    panel_json.unlink(missing_ok=True)
    panel_cands: list[tuple[int, int]] = []
    panel_counts: list[int] = []
    panel_polys: list[list] = []
    tile_cands = None
    if panel_n > 0 and panel_size > 0 and specs:
        panel_cands = make_candidates(h, w, panel_size, panel_seed)
        panel_counts = [0] * len(panel_cands)
        panel_polys = [[] for _ in panel_cands]
        tile_cands = [[] for _ in specs]
        oy_arr = np.array([s.oy for s in specs], dtype=np.int64)
        ox_arr = np.array([s.ox for s in specs], dtype=np.int64)
        for ci, (cx, cy) in enumerate(panel_cands):
            hit = (
                (oy_arr < cy + panel_size + PANEL_MARGIN)
                & (oy_arr + cfg.tile > cy - PANEL_MARGIN)
                & (ox_arr < cx + panel_size + PANEL_MARGIN)
                & (ox_arr + cfg.tile > cx - PANEL_MARGIN)
            )
            for ti in np.nonzero(hit)[0]:
                tile_cands[int(ti)].append(ci)

    next_id = 1
    n_nuclei = 0
    peak_candidates = 0
    t_infer = 0.0
    t_post = 0.0
    t_read = 0.0
    t_cand = 0.0
    t_raster = 0.0
    t_geo = 0.0
    nms_stats: dict[str, float] = {}

    avail = _available_cpus()
    load_start = _loadavg()
    cpu_only = engine.providers == ["CPUExecutionProvider"]
    nms_auto = cfg.nms_procs == 0
    if cfg.workers and cfg.workers > 1 and cfg.nms_procs == 0:
        # Legacy explicit thread pool (kept for backwards compatibility).
        pool = ThreadPoolExecutor(max_workers=cfg.workers)
        nms_mode = "threads"
        nms_pool_size = cfg.workers
    else:
        if cfg.nms_procs == 1:
            nms_pool_size = 1
        elif cfg.nms_procs > 1:
            nms_pool_size = cfg.nms_procs
        else:
            nms_pool_size = _choose_nms_procs(avail, cpu_only, cfg.intra_threads)
            if len(specs) < 4:  # process startup is not worth it for tiny runs
                nms_pool_size = 1
        if nms_pool_size > 1:
            ctx = mp.get_context("forkserver" if os.name == "posix" else "spawn")
            pool = ProcessPoolExecutor(
                max_workers=nms_pool_size,
                mp_context=ctx,
                initializer=_nms_worker_init,
                initargs=(10,),
            )
            nms_mode = "processes"
        else:
            pool = None
            nms_mode = "serial"
    nms_workers = nms_pool_size if pool is not None else 0
    pending: deque = deque()
    pending_cap = nms_pool_size if not nms_auto else _adaptive_cap(nms_pool_size, avail)
    last_cap_check = time.monotonic()

    # Progress reporting: on a terminal refresh one line in place (throttled to
    # 1/s); when stdout is redirected (nohup/log) print nothing per batch and
    # keep the live progress in a small overwritten status file instead.
    is_tty = sys.stdout.isatty()
    progress_path = out_dir / "progress.txt"
    last_emit = 0.0

    def emit_progress(done: int, final: bool = False) -> None:
        nonlocal last_emit
        now = time.monotonic()
        if not final and now - last_emit < 1.0:
            return
        last_emit = now
        msg = (
            f"[{done}/{len(specs)}] tiles  nuclei={n_nuclei}  "
            f"infer={t_infer:.1f}s  nms={t_post:.1f}s"
        )
        if is_tty:
            if cfg.verbose:
                print("\r" + msg + "   ", end="", flush=True)
        else:
            try:
                progress_path.write_text(msg + ("  done\n" if final else "\n"), encoding="utf-8")
            except OSError:
                pass

    def collect_panel_polys(coords: np.ndarray, tile_idx: int | None) -> None:
        if tile_cands is None or tile_idx is None or coords.shape[0] == 0:
            return
        cand_ids = tile_cands[tile_idx]
        if not cand_ids:
            return
        ys, xs = coords[:, 0, :], coords[:, 1, :]
        ymin, ymax = ys.min(axis=1), ys.max(axis=1)
        xmin, xmax = xs.min(axis=1), xs.max(axis=1)
        cy, cx = ys.mean(axis=1), xs.mean(axis=1)
        for ci in cand_ids:
            x, y = panel_cands[ci]
            x1, y1 = x + panel_size, y + panel_size
            inside = (cy >= y) & (cy < y1) & (cx >= x) & (cx < x1)
            if inside.any():
                panel_counts[ci] += int(inside.sum())
            hit = (xmax >= x) & (xmin < x1) & (ymax >= y) & (ymin < y1)
            if hit.any():
                panel_polys[ci].append(coords[hit])

    def consume_result(res, wait_dt: float = 0.0, tile_idx: int | None = None) -> None:
        nonlocal next_id, n_nuclei, t_post, t_raster, t_geo
        t_post += wait_dt
        coords, probs, st = res
        for k, v in st.items():
            nms_stats[k] = nms_stats.get(k, 0.0) + v

        if coords.shape[0] == 0:
            return
        if cfg.min_area > 0:
            from .post import polygon_areas

            areas = polygon_areas(coords)
            keep = areas >= cfg.min_area
            coords, probs = coords[keep], probs[keep]
            if coords.shape[0] == 0:
                return

        collect_panel_polys(coords, tile_idx)

        if mask is not None:
            t1 = time.perf_counter()
            ids = np.arange(next_id, next_id + coords.shape[0], dtype=mask_dtype)
            rasterize_into(mask, coords, ids)
            t_raster += time.perf_counter() - t1
        if writer is not None:
            t1 = time.perf_counter()
            writer.add(coords, next_id)
            t_geo += time.perf_counter() - t1
        next_id += coords.shape[0]
        n_nuclei += coords.shape[0]

    def drain_one() -> None:
        fut, ti = pending.popleft()
        t1 = time.perf_counter()
        res = fut.result()
        consume_result(res, time.perf_counter() - t1, ti)

    def refresh_cap() -> None:
        nonlocal pending_cap, last_cap_check
        if pool is None or not nms_auto:
            return
        now = time.monotonic()
        if now - last_cap_check < 30.0:
            return
        last_cap_check = now
        pending_cap = _adaptive_cap(nms_pool_size, avail)

    t_loop = time.perf_counter()
    for b0 in range(0, len(specs), batch):
        batch_specs = specs[b0 : b0 + batch]
        t1 = time.perf_counter()
        tiles = np.stack([read_tile(src, s.oy, s.ox, cfg.tile) for s in batch_specs])
        t_read += time.perf_counter() - t1

        t1 = time.perf_counter()
        prob, dist = engine.run_batch(tiles)
        t_infer += time.perf_counter() - t1

        t1 = time.perf_counter()
        jobs = []
        for k, spec in enumerate(batch_specs):
            cand = candidates_from_tile(
                prob[k], dist[k], spec, info, prob_thresh,
                image_shape=(h, w), method=cfg.candidates,
            )
            if cand is not None:
                peak_candidates = max(peak_candidates, cand[0].shape[0])
                jobs.append((
                    (cand[0], cand[1], cand[2], cand[3], nms_thresh, cfg.dup_dist),
                    b0 + k,
                ))
        t_cand += time.perf_counter() - t1

        if pool is None:
            for job, ti in jobs:
                t1 = time.perf_counter()
                res = _post_tile(job)
                consume_result(res, time.perf_counter() - t1, ti)
        else:
            refresh_cap()
            for job, ti in jobs:
                refresh_cap()
                while len(pending) >= pending_cap:
                    drain_one()
                pending.append((pool.submit(_post_tile, job), ti))

        emit_progress(min(b0 + batch, len(specs)))

    while pending:
        drain_one()
    if pool is not None:
        pool.shutdown(wait=True)
    if writer is not None:
        writer.close()
    t_loop_total = time.perf_counter() - t_loop

    panel_error = None
    t0 = time.perf_counter()
    if panel_cands and panel_n > 0:
        try:
            idxs = select_regions(panel_cands, panel_counts, panel_n, panel_size)
            selected = [
                (panel_cands[i][0], panel_cands[i][1], panel_polys[i]) for i in idxs
            ]
            render_panels(src, selected, panel_size, out_dir / "panels")
        except Exception as exc:
            panel_error = f"{type(exc).__name__}: {exc}"
            print(f"WARNING: panels failed: {panel_error}", file=sys.stderr, flush=True)
    t_panels = time.perf_counter() - t0

    t0 = time.perf_counter()
    if mask is not None:
        write_mask(mask_path, np.asarray(mask))
    t_mask = time.perf_counter() - t0

    del mask
    if not cfg.keep_work:
        work.unlink(missing_ok=True)

    nms_total = nms_stats.get("nms_total", 0.0)
    nms_setup = nms_stats.get("setup", 0.0)
    nms_stage1 = nms_stats.get("stage1", 0.0)
    nms_stage2 = nms_stats.get("stage2", 0.0)
    nms_poly_build = nms_stats.get("poly_build", 0.0)
    nms_inter = nms_stats.get("intersection", 0.0)
    nms_grid = nms_stats.get("grid", 0.0)
    metrics = {
        "image": str(cfg.image),
        "image_size": [h, w],
        "roi": list(cfg.roi) if cfg.roi else None,
        "model_dir": str(cfg.model_dir),
        "providers": engine.providers,
        "config": {
            "tile": cfg.tile,
            "overlap": cfg.overlap,
            "batch": batch,
            "workers": cfg.workers,
            "nms_procs": cfg.nms_procs,
            "nms_pool_size": nms_workers,
            "nms_mode": nms_mode,
            "cpus_available": avail,
            "loadavg_start": [round(x, 2) for x in load_start],
            "prob_thresh": prob_thresh,
            "nms_thresh": nms_thresh,
            "dup_dist": cfg.dup_dist,
            "candidates": cfg.candidates,
            "min_area": cfg.min_area,
            "dtype": cfg.dtype,
            "rasterize": cfg.rasterize,
            "write_geojson": cfg.write_geojson,
            "panel_regions": panel_n,
            "panel_size": panel_size,
            "panel_seed": panel_seed,
            "tiles": len(specs),
        },
        "nuclei": n_nuclei,
        "peak_candidates_per_tile": peak_candidates,
        "panels_error": panel_error,
        "timing_s": {
            "model_load": round(t_model, 2),
            "image_load": round(t_load, 2),
            "loop_total": round(t_loop_total, 2),
            "tile_read": round(t_read, 2),
            "inference": round(t_infer, 2),
            "candidates": round(t_cand, 2),
            "nms_wait": round(t_post, 2),
            "nms_compute": round(nms_stats.get("post_total", 0.0), 2),
            "nms_polygon_coords": round(nms_stats.get("polygon_coords", 0.0), 2),
            "nms_total": round(nms_total, 2),
            "nms_setup": round(nms_setup, 2),
            "nms_stage1": round(nms_stage1, 2),
            "nms_stage2": round(nms_stage2, 2),
            "nms_poly_build": round(nms_poly_build, 2),
            "nms_intersection": round(nms_inter, 2),
            "nms_grid": round(nms_grid, 2),
            "nms_stage2_other": round(max(0.0, nms_stage2 - nms_poly_build - nms_inter - nms_grid), 2),
            "nms_other": round(max(0.0, nms_total - nms_setup - nms_stage1 - nms_stage2), 2),
            "panels": round(t_panels, 2),
            "rasterize": round(t_raster, 2),
            "geojson_write": round(t_geo, 2),
            "mask_write": round(t_mask, 2),
            "total": round(time.perf_counter() - t_start, 2),
        },
    }
    metrics_tmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    os.replace(metrics_tmp, metrics_path)
    emit_progress(len(specs), final=True)
    if cfg.verbose and is_tty:
        print()
    return metrics


class _Done:
    """Tiny adapter so serial and threaded results share one queue type."""

    __slots__ = ("_v",)

    def __init__(self, value):
        self._v = value

    def result(self):
        return self._v


def run_bench(cfg: SegmentConfig, batch_sizes: list[int], rounds: int = 3) -> dict:
    """Measure tiles/second for different batch sizes."""
    info = load_model_info(cfg.model_dir)
    engine = Engine(
        cfg.model_dir,
        info,
        provider=cfg.provider,
        device_id=cfg.device_id,
        intr_threads=cfg.intra_threads,
        trt_fp16=cfg.trt_fp16,
        trt_cache=cfg.trt_cache,
    )
    img = open_image(cfg.image, cfg.roi)
    specs = plan_tiles(img.shape[0], img.shape[1], cfg.tile, cfg.overlap)[: max(batch_sizes)]

    results = []
    for bs in batch_sizes:
        tiles = np.stack([read_tile(img, s.oy, s.ox, cfg.tile) for s in specs[:bs]])
        try:
            engine.run_batch(tiles)  # warmup
            t0 = time.perf_counter()
            for _ in range(rounds):
                engine.run_batch(tiles)
            dt = time.perf_counter() - t0
        except Exception as exc:
            results.append({"batch": bs, "error": str(exc).splitlines()[0][:120]})
            continue
        results.append(
            {
                "batch": bs,
                "tiles_per_s": round(bs * rounds / dt, 2),
                "ms_per_tile": round(1000 * dt / (bs * rounds), 1),
            }
        )
    return {"providers": engine.providers, "tile": cfg.tile, "results": results}
