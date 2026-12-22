"""Post-processing: polygons, NMS, rasterisation."""

from __future__ import annotations

import time

import numpy as np
from skimage.draw import polygon as draw_polygon


def ray_angles(n_rays: int) -> np.ndarray:
    return np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)


def polygon_coords(points: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """points (n,2) y/x, dist (n,rays) -> coords (n,2,rays) y/x."""
    phis = ray_angles(dist.shape[1]).astype(np.float32)
    coords = np.empty((dist.shape[0], 2, dist.shape[1]), dtype=np.float32)
    coords[:, 0, :] = points[:, 0:1] + dist * np.sin(phis)[None, :]
    coords[:, 1, :] = points[:, 1:2] + dist * np.cos(phis)[None, :]
    return coords


def polygon_areas(coords: np.ndarray) -> np.ndarray:
    """Shoelace area of closed star polygons, coords (n,2,rays)."""
    y, x = coords[:, 0, :], coords[:, 1, :]
    y2 = np.roll(y, -1, axis=1)
    x2 = np.roll(x, -1, axis=1)
    return np.abs(0.5 * np.sum(x * y2 - x2 * y, axis=1))


def nms(
    coords: np.ndarray,
    probs: np.ndarray,
    thresh: float,
    cell: int = 16,
    dup_dist: float = 3.0,
    stats: dict | None = None,
) -> np.ndarray:
    """Greedy NMS by descending score; overlap = inter / min(area).

    Same criterion as Space Ranger. Two cheap stages keep it fast:
    1. candidates closer than ``dup_dist`` to a better one are dropped without
       geometry (these are the many pixels of the same nucleus plateau);
    2. the survivors are compared against kept polygons only, via a spatial hash.

    If ``stats`` is a dict, per-stage seconds are accumulated into it.
    """
    from shapely.geometry import Polygon

    t_start = time.perf_counter() if stats is not None else 0.0

    def add(key: str, dt: float) -> None:
        stats[key] = stats.get(key, 0.0) + dt

    n = len(probs)
    if n == 0:
        if stats is not None:
            add("nms_total", time.perf_counter() - t_start)
        return np.empty(0, dtype=np.int64)

    ys, xs = coords[:, 0, :], coords[:, 1, :]
    ymin, ymax = ys.min(axis=1), ys.max(axis=1)
    xmin, xmax = xs.min(axis=1), xs.max(axis=1)
    cy, cx = ys.mean(axis=1), xs.mean(axis=1)
    areas = polygon_areas(coords)

    order = np.argsort(-probs, kind="stable")
    if stats is not None:
        add("setup", time.perf_counter() - t_start)

    # stage 1: centre de-duplication
    t1 = time.perf_counter() if stats is not None else 0.0
    survivors: list[int] = []
    if dup_dist and dup_dist > 0:
        d2 = dup_dist * dup_dist
        dup_cells: dict[tuple[int, int], list[int]] = {}
        for i in order:
            r, c = int(cy[i] // dup_dist), int(cx[i] // dup_dist)
            hit = False
            for rr in (r - 1, r, r + 1):
                for cc in (c - 1, c, c + 1):
                    lst = dup_cells.get((rr, cc))
                    if not lst:
                        continue
                    for j in lst:
                        dy, dx = cy[i] - cy[j], cx[i] - cx[j]
                        if dy * dy + dx * dx <= d2:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if not hit:
                dup_cells.setdefault((r, c), []).append(i)
                survivors.append(int(i))
    else:
        survivors = [int(i) for i in order]
    if stats is not None:
        add("stage1", time.perf_counter() - t1)

    poly_cache: dict[int, object] = {}

    def poly(i):
        p = poly_cache.get(i)
        if p is None:
            if stats is not None:
                t0 = time.perf_counter()
                p = Polygon(np.column_stack([xs[i], ys[i]]))
                if not p.is_valid:
                    p = p.buffer(0)
                add("poly_build", time.perf_counter() - t0)
            else:
                p = Polygon(np.column_stack([xs[i], ys[i]]))
                if not p.is_valid:
                    p = p.buffer(0)
            poly_cache[i] = p
        return p

    grid: dict[tuple[int, int], list[int]] = {}
    kept: list[int] = []

    # stage 2: geometric NMS against kept polygons only
    t2 = time.perf_counter() if stats is not None else 0.0
    for i in survivors:
        tg = time.perf_counter() if stats is not None else 0.0
        r0, r1 = int(ymin[i] // cell), int(ymax[i] // cell)
        c0, c1 = int(xmin[i] // cell), int(xmax[i] // cell)

        neighbours: set[int] = set()
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                lst = grid.get((r, c))
                if lst:
                    neighbours.update(lst)
        if stats is not None:
            add("grid", time.perf_counter() - tg)

        hit = False
        if neighbours:
            pi = poly(i)
            ai = areas[i]
            for j in neighbours:
                if xmax[j] < xmin[i] or xmin[j] > xmax[i]:
                    continue
                if ymax[j] < ymin[i] or ymin[j] > ymax[i]:
                    continue
                aj = areas[j]
                if aj <= 0 or ai <= 0:
                    continue
                pj = poly(j)
                if stats is not None:
                    t0 = time.perf_counter()
                    inter = pi.intersection(pj).area
                    add("intersection", time.perf_counter() - t0)
                else:
                    inter = pi.intersection(pj).area
                if inter > 0 and inter / min(ai, aj) > thresh:
                    hit = True
                    break

        if not hit:
            kept.append(i)
            tg = time.perf_counter() if stats is not None else 0.0
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    grid.setdefault((r, c), []).append(i)
            if stats is not None:
                add("grid", time.perf_counter() - tg)
    if stats is not None:
        add("stage2", time.perf_counter() - t2)
        add("nms_total", time.perf_counter() - t_start)

    return np.asarray(kept, dtype=np.int64)


def rasterize_into(mask: np.ndarray, coords: np.ndarray, ids: np.ndarray) -> None:
    """Draw polygons (n,2,rays) into ``mask`` in place, labels = ids."""
    for c, label in zip(coords, ids):
        rr, cc = draw_polygon(c[0], c[1], mask.shape)
        mask[rr, cc] = label
