"""Model metadata and ONNX Runtime session construction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ModelInfo:
    axes: str
    grid: tuple[int, int]
    n_rays: int
    n_channel_in: int
    div_by: tuple[int, int]
    prob_thresh: float
    nms_thresh: float

    @property
    def nms_threshold(self) -> float:
        return self.nms_thresh


def load_model_info(model_dir: str | Path) -> ModelInfo:
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    thresholds_path = model_dir / "thresholds.json"
    thr = (
        json.loads(thresholds_path.read_text())
        if thresholds_path.exists()
        else {"prob": 0.5, "nms": 0.4}
    )
    grid = tuple(int(g) for g in cfg["grid"])
    pool = tuple(int(p) for p in cfg.get("unet_pool", [2, 2]))
    depth = int(cfg.get("unet_n_depth", 3))
    return ModelInfo(
        axes=cfg["axes"],
        grid=(grid[0], grid[1]),
        n_rays=int(cfg["n_rays"]),
        n_channel_in=int(cfg["n_channel_in"]),
        div_by=tuple(g * p**depth for g, p in zip(grid, pool)),
        prob_thresh=float(thr.get("prob", 0.5)),
        nms_thresh=float(thr.get("nms", 0.4)),
    )


# ordered from fastest to slowest; the first available one wins
PROVIDER_ORDER = [
    "CUDAExecutionProvider",
    "TensorrtExecutionProvider",
    "ROCMExecutionProvider",
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
    "CPUExecutionProvider",
]

ALIASES = {
    "auto": None,
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "trt": "TensorrtExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "rocm": "ROCMExecutionProvider",
}


def resolve_providers(provider: str = "auto", device_id: int = 0):
    """Return (providers, provider_options) for onnxruntime.InferenceSession."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    name = ALIASES.get(provider.lower(), provider)

    if name is None:
        # TensorRT is listed by ORT even when libnvinfer is missing, so only use
        # it when explicitly requested.
        chain = [
            p
            for p in PROVIDER_ORDER
            if p in available and p != "TensorrtExecutionProvider"
        ]
        if not chain:
            chain = ["CPUExecutionProvider"]
    elif name in available:
        chain = [name, "CPUExecutionProvider"] if name != "CPUExecutionProvider" else [name]
    else:
        raise RuntimeError(
            f"provider {name!r} is not available; installed providers: {available}. "
            "For NVIDIA install onnxruntime-gpu (CUDA 12 + cuDNN 9) and check "
            "that the CUDA/cuDNN DLLs are on PATH."
        )

    options: list[dict] = []
    for p in chain:
        if p == "CUDAExecutionProvider":
            options.append(
                {
                    "device_id": device_id,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kSameAsRequested",
                }
            )
        elif p == "TensorrtExecutionProvider":
            options.append({"device_id": device_id})
        elif p == "DmlExecutionProvider":
            options.append({"device_id": device_id})
        elif p == "ROCMExecutionProvider":
            options.append({"device_id": device_id})
        else:
            options.append({})
    return list(zip(chain, options))


def create_session(
    model_dir: str | Path,
    provider: str = "auto",
    device_id: int = 0,
    intra_threads: int = 0,
    trt_fp16: bool = False,
    trt_cache: str | None = None,
):
    """Create an ORT session; returns (session, active_providers)."""
    import onnxruntime as ort

    providers = resolve_providers(provider, device_id)
    names = [p for p, _ in providers]

    if "TensorrtExecutionProvider" in names:
        for opt, p in zip((o for _, o in providers), names):
            if p == "TensorrtExecutionProvider":
                opt["trt_fp16_enable"] = trt_fp16
                opt["trt_max_workspace_size"] = 4 * 1024**3
                if trt_cache:
                    opt["trt_engine_cache_enable"] = True
                    opt["trt_engine_cache_path"] = str(trt_cache)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_threads and intra_threads > 0:
        so.intra_op_num_threads = intra_threads
        so.inter_op_num_threads = max(1, intra_threads // 2)

    model_path = Path(model_dir) / "model.onnx"
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    return sess, sess.get_providers()


def session_io(sess):
    inp = sess.get_inputs()[0]
    outs = {o.name: o for o in sess.get_outputs()}
    return inp, outs
