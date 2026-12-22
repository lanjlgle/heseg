"""Command line interface for heseg."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .model import load_model_info
from .pipeline import SegmentConfig, run_bench, run_segment

PKG_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PKG_ROOT.parent

_MODEL_CANDIDATES = [
    PKG_ROOT / "model/stardist_models/latest",
    WORKSPACE / "spaceranger/lib/python/cellranger/spatial/stardist/stardist_models/latest",
]


def _default_model() -> str:
    env = os.environ.get("HESEG_MODEL_DIR")
    if env:
        return env
    for p in _MODEL_CANDIDATES:
        if (p / "config.json").exists():
            return str(p)
    return str(_MODEL_CANDIDATES[0])


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-i", "--image", required=True, help="H&E image (TIFF/JPEG/PNG)")
    p.add_argument("-o", "--out", default="heseg_out", help="output directory")
    p.add_argument("--model-dir", default=_default_model(), help="StarDist ONNX model dir")
    p.add_argument("--tile", type=int, default=1024, help="tile size in pixels (default 1024)")
    p.add_argument("--overlap", type=int, default=128, help="tile overlap/context (default 128)")
    p.add_argument("--batch", type=int, default=0, help="tiles per ONNX run; 0 = auto (1 CPU / 8 GPU)")
    p.add_argument("--workers", type=int, default=0, help="legacy NMS worker threads (0 = off; prefer --nms-procs)")
    p.add_argument(
        "--nms-procs",
        type=int,
        default=0,
        help="NMS worker processes: 0 = auto (2-4, contention-aware), 1 = serial, >1 = fixed",
    )
    p.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "cpu", "cuda", "tensorrt", "trt", "dml", "directml", "openvino", "rocm"],
        help="ONNX Runtime execution provider (default auto)",
    )
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--intra-threads", type=int, default=0, help="ORT CPU threads (0 = default)")
    p.add_argument("--prob-thresh", type=float, default=None, help="override prob threshold")
    p.add_argument("--nms-thresh", type=float, default=None, help="override NMS threshold")
    p.add_argument(
        "--dup-dist",
        type=float,
        default=2.0,
        help="cheap centre-duplicate radius in px (0 = exact geometric NMS only)",
    )
    p.add_argument("--min-area", type=float, default=0.0, help="drop nuclei below this area (px)")
    p.add_argument(
        "--regions",
        type=int,
        default=5,
        help="overview panel regions written to panels.jpg (default 5; 0 = off)",
    )
    p.add_argument("--region-size", type=int, default=500)
    p.add_argument("--limit-tiles", type=int, default=None, help="only process first N tiles")
    p.add_argument("--roi", default=None, help="x0,y0,w,h to process only a region of the image")
    p.add_argument(
        "--candidates",
        default="peaks",
        choices=["dense", "peaks"],
        help="peaks = local maxima (default, ~3x faster NMS); dense = every pixel above threshold (Space Ranger style)",
    )
    p.add_argument("--dtype", default="uint32", choices=["uint32", "uint16"])
    p.add_argument("--trt-fp16", action="store_true", help="TensorRT FP16")
    p.add_argument("--trt-cache", default=None, help="TensorRT engine cache dir")
    p.add_argument("--keep-work", action="store_true")
    p.add_argument(
        "--rasterize",
        action="store_true",
        help="also draw polygons into nucleus_instance_mask.tif (off by default)",
    )
    p.add_argument(
        "--geojson",
        action="store_true",
        help="also write nucleus_segmentations.geojson (off by default)",
    )
    p.add_argument("-q", "--quiet", action="store_true")


def make_cfg(a: argparse.Namespace) -> SegmentConfig:
    roi = None
    if getattr(a, "roi", None):
        parts = [int(v) for v in a.roi.split(",")]
        if len(parts) != 4:
            raise SystemExit("--roi must be x0,y0,w,h")
        roi = tuple(parts)
    return SegmentConfig(
        image=a.image,
        out_dir=a.out,
        model_dir=a.model_dir,
        tile=a.tile,
        overlap=a.overlap,
        batch=a.batch,
        workers=a.workers,
        nms_procs=a.nms_procs,
        provider=a.provider,
        device_id=a.device_id,
        intra_threads=a.intra_threads,
        prob_thresh=a.prob_thresh,
        nms_thresh=a.nms_thresh,
        dup_dist=a.dup_dist,
        min_area=a.min_area,
        limit_tiles=a.limit_tiles,
        dtype=a.dtype,
        trt_fp16=a.trt_fp16,
        trt_cache=a.trt_cache,
        keep_work=a.keep_work,
        rasterize=a.rasterize,
        write_geojson=a.geojson,
        panel_regions=a.regions,
        panel_size=a.region_size,
        verbose=not a.quiet,
        roi=roi,
        candidates=a.candidates,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="heseg", description=__doc__)
    ap.add_argument("--version", action="version", version=f"heseg {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("segment", help="segment nuclei from an H&E image")
    _common(sp)
    sp.set_defaults(func=_cmd_segment)

    bp = sub.add_parser("bench", help="measure inference throughput per batch size")
    _common(bp)
    bp.add_argument("--batches", default="1,2,4,8,16", help="comma separated batch sizes")
    bp.add_argument("--rounds", type=int, default=3)
    bp.set_defaults(func=_cmd_bench)

    ip = sub.add_parser("info", help="print model metadata")
    ip.add_argument("--model-dir", default=_default_model())
    ip.set_defaults(func=_cmd_info)

    args = ap.parse_args(argv)
    return args.func(args)


def _cmd_segment(a) -> int:
    m = run_segment(make_cfg(a))
    print(json.dumps({k: m[k] for k in ("providers", "nuclei", "timing_s")}, indent=2))
    print(f"outputs: {Path(a.out).resolve()}")
    return 0


def _cmd_bench(a) -> int:
    sizes = [int(x) for x in a.batches.split(",") if x.strip()]
    res = run_bench(make_cfg(a), sizes, rounds=a.rounds)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_info(a) -> int:
    info = load_model_info(a.model_dir)
    print(json.dumps(info.__dict__, indent=2, default=str))
    return 0
