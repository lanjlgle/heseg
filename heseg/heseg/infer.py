"""Batched tile inference with ONNX Runtime."""

from __future__ import annotations

import numpy as np

from .imaging import TileSpec
from .model import ModelInfo, create_session


class OutOfMemory(RuntimeError):
    pass


class Engine:
    def __init__(
        self,
        model_dir,
        info: ModelInfo,
        provider: str = "auto",
        device_id: int = 0,
        intr_threads: int = 0,
        trt_fp16: bool = False,
        trt_cache: str | None = None,
    ):
        self.info = info
        self.session, self.providers = create_session(
            model_dir,
            provider=provider,
            device_id=device_id,
            intra_threads=intr_threads,
            trt_fp16=trt_fp16,
            trt_cache=trt_cache,
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_shape = inp.shape
        names = {o.name for o in self.session.get_outputs()}
        if not {"prob", "dist"} <= names:
            raise RuntimeError(f"model must output 'prob' and 'dist', got {sorted(names)}")
        self.min_batch = 1
        self.last_batch = 0

    def run_batch(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """batch: (B, H, W, 3) uint8 -> prob, dist.

        If the runtime runs out of memory the batch is split in half and retried,
        so a too-large ``--batch`` degrades instead of crashing.
        """
        try:
            return self._run(batch)
        except Exception as exc:  # onnxruntime raises a generic Fail
            msg = str(exc).lower()
            if len(batch) > 1 and ("alloc" in msg or "memory" in msg):
                mid = len(batch) // 2
                p1, d1 = self.run_batch(batch[:mid])
                p2, d2 = self.run_batch(batch[mid:])
                return np.concatenate([p1, p2]), np.concatenate([d1, d2])
            raise

    def _run(self, batch: np.ndarray):
        x = batch.astype(np.float32, copy=False) / 255.0
        prob, dist = self.session.run(["prob", "dist"], {self.input_name: x})
        self.last_batch = len(batch)
        return prob, dist


def candidates_from_tile(
    prob: np.ndarray,
    dist: np.ndarray,
    spec: TileSpec,
    info: ModelInfo,
    prob_thresh: float,
    border: int = 2,
    image_shape: tuple[int, int] | None = None,
    method: str = "dense",
):
    """Threshold one tile's outputs.

    ``method='dense'`` emits every pixel above the threshold (Space Ranger
    style, then NMS removes the plateau); ``method='peaks'`` emits only local
    maxima, which is 5-10x fewer candidates for the same nuclei.

    Returns (points (n,2) full-res y/x, prob (n,), dist (n, rays), in_core (n,)).
    """
    p = prob[:, :, 0] if prob.ndim == 3 else prob

    if method == "peaks":
        from skimage.feature import peak_local_max

        idx = peak_local_max(
            p, min_distance=1, threshold_abs=prob_thresh, exclude_border=border
        )
        if idx.size == 0:
            return None
        gy, gx = idx[:, 0], idx[:, 1]
    else:
        mask = p > prob_thresh
        if border > 0:
            mask[:border, :] = False
            mask[-border:, :] = False
            mask[:, :border] = False
            mask[:, -border:] = False
        gy, gx = np.nonzero(mask)
        if gy.size == 0:
            return None

    y = spec.oy + gy * info.grid[0]
    x = spec.ox + gx * info.grid[1]
    if image_shape is not None:
        inside = (y < image_shape[0]) & (x < image_shape[1])
        if not inside.all():
            gy, gx, y, x = gy[inside], gx[inside], y[inside], x[inside]
            if gy.size == 0:
                return None

    in_core = (
        (y >= spec.core_y0)
        & (y < spec.core_y1)
        & (x >= spec.core_x0)
        & (x < spec.core_x1)
    )

    points = np.stack([y, x], axis=1).astype(np.int32)
    probs = p[gy, gx].astype(np.float32)
    dists = dist[gy, gx].astype(np.float32)
    return points, probs, dists, in_core
