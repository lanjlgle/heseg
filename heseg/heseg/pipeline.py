"""End-to-end segmentation pipeline."""

from __future__ import annotations

import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .export import GeoJsonWriter, write_mask
from .imaging import open_image, plan_tiles, read_tile
from .infer import Engine, candidates_from_tile
from .model import load_model_info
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
    verbose: bool = True
    roi: tuple[int, int, int, int] | None = None


def _post_tile(args):
    points, probs, dists, in_core, nms_thresh, dup_dist = args
    coords = polygon_coords(points, dists)
    keep = nms(coords, probs, nms_thresh, dup_dist=dup_dist)
    keep = keep[in_core[keep]]
    return coords[keep], probs[keep]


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

    next_id = 1
    n_nuclei = 0
    peak_candidates = 0
    t_infer = 0.0
    t_post = 0.0
    t_raster = 0.0
    t_geo = 0.0

    pool = ThreadPoolExecutor(max_workers=cfg.workers) if cfg.workers and cfg.workers > 1 else None
    pending: deque = deque()
    max_pending = max(2 * batch, 4)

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

    def drain(block_all: bool = False):
        nonlocal next_id, n_nuclei, t_post, t_raster, t_geo
        while pending and (block_all or len(pending) >= max_pending):
            fut = pending.popleft()
            t1 = time.perf_counter()
            coords, probs = fut.result()
            t_post += time.perf_counter() - t1

            if coords.shape[0] == 0:
                continue
            if cfg.min_area > 0:
                from .post import polygon_areas

                areas = polygon_areas(coords)
                keep = areas >= cfg.min_area
                coords, probs = coords[keep], probs[keep]
                if coords.shape[0] == 0:
                    continue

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

    t_loop = time.perf_counter()
    for b0 in range(0, len(specs), batch):
        batch_specs = specs[b0 : b0 + batch]
        tiles = np.stack([read_tile(src, s.oy, s.ox, cfg.tile) for s in batch_specs])

        t1 = time.perf_counter()
        prob, dist = engine.run_batch(tiles)
        t_infer += time.perf_counter() - t1

        jobs = []
        for k, spec in enumerate(batch_specs):
            cand = candidates_from_tile(
                prob[k], dist[k], spec, info, prob_thresh,
                image_shape=(h, w), method=cfg.candidates,
            )
            if cand is not None:
                peak_candidates = max(peak_candidates, cand[0].shape[0])
                jobs.append((cand[0], cand[1], cand[2], cand[3], nms_thresh, cfg.dup_dist))

        if pool is None:
            for job in jobs:
                t1 = time.perf_counter()
                res = _post_tile(job)
                t_post += time.perf_counter() - t1
                pending.append(_Done(res))
        else:
            for job in jobs:
                pending.append(pool.submit(_post_tile, job))
        drain()

        emit_progress(min(b0 + batch, len(specs)))

    drain(block_all=True)
    if pool is not None:
        pool.shutdown()
    if writer is not None:
        writer.close()
    t_loop_total = time.perf_counter() - t_loop

    t0 = time.perf_counter()
    if mask is not None:
        write_mask(mask_path, np.asarray(mask))
    t_mask = time.perf_counter() - t0

    del mask
    if not cfg.keep_work:
        work.unlink(missing_ok=True)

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
            "prob_thresh": prob_thresh,
            "nms_thresh": nms_thresh,
            "dup_dist": cfg.dup_dist,
            "candidates": cfg.candidates,
            "min_area": cfg.min_area,
            "dtype": cfg.dtype,
            "rasterize": cfg.rasterize,
            "write_geojson": cfg.write_geojson,
            "tiles": len(specs),
        },
        "nuclei": n_nuclei,
        "peak_candidates_per_tile": peak_candidates,
        "timing_s": {
            "model_load": round(t_model, 2),
            "image_load": round(t_load, 2),
            "loop_total": round(t_loop_total, 2),
            "inference": round(t_infer, 2),
            "nms_wait": round(t_post, 2),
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
