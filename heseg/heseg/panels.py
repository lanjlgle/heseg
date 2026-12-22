"""Overview panels rendered directly from kept polygons (no full-slide mask).

Panels are a few random region crops of the original image with nucleus
boundaries drawn in green, plus a caption with region coordinates and count.
Only polygons whose bbox intersects one of a fixed pool of candidate regions
are retained during segmentation, so memory stays small even for huge slides.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

DEFAULT_REGIONS = 5
DEFAULT_SIZE = 500
CANDIDATE_TARGET = 400
MARGIN = 256  # a polygon from a tile may extend past the tile read region


def make_candidates(height: int, width: int, size: int, seed: int,
                    target: int = CANDIDATE_TARGET) -> list[tuple[int, int]]:
    """Deterministic random (x, y) top-left positions of candidate regions."""
    rng = random.Random(seed)
    nx = max(1, width - size + 1)
    ny = max(1, height - size + 1)
    cands: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    tries = 0
    limit = max(target * 20, 100)
    while len(cands) < target and tries < limit:
        tries += 1
        x = rng.randrange(0, nx)
        y = rng.randrange(0, ny)
        if (x, y) in seen:
            continue
        seen.add((x, y))
        cands.append((x, y))
    return cands


def select_regions(cands: list[tuple[int, int]], counts: list[int],
                   n: int, size: int, min_nuclei: int = 30) -> list[int]:
    """Pick up to n candidate indices: informative, non-overlapping first."""
    picked: list[int] = []
    used: set[int] = set()
    stages = [
        (min_nuclei, False),
        (min_nuclei, True),
        (max(1, min_nuclei // 3), True),
        (1, True),
    ]
    for floor, allow_overlap in stages:
        for idx, (x, y) in enumerate(cands):
            if len(picked) >= n:
                break
            if idx in used or counts[idx] < floor:
                continue
            if not allow_overlap and any(
                abs(x - cands[j][0]) < size and abs(y - cands[j][1]) < size
                for j in picked
            ):
                continue
            used.add(idx)
            picked.append(idx)
        if len(picked) >= n:
            break
    return picked


def render_panels(src, selected, size: int, prefix: Path | str) -> list[list[int]]:
    """Draw ``selected`` = [(x, y, [coords...])] into <prefix>.jpg + _regions.json."""
    from PIL import Image, ImageDraw
    from skimage.draw import polygon as draw_polygon
    from skimage.segmentation import find_boundaries

    prefix = Path(prefix)
    if not selected:
        return []
    cols = min(5, len(selected))
    rows = (len(selected) + cols - 1) // cols
    cap = 22
    sheet = Image.new("RGB", (cols * size, rows * (size + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    out: list[list[int]] = []
    img_h, img_w = src.shape[:2]
    for i, (x, y, polys) in enumerate(selected):
        ph, pw = min(size, img_h - y), min(size, img_w - x)
        crop = np.ascontiguousarray(src.read(y, x, ph, pw)[..., :3]).copy()
        mask = np.zeros((ph, pw), dtype=np.uint16)
        label = 0
        for arr in polys:
            arr = np.asarray(arr)
            if arr.ndim == 2:
                arr = arr[None, ...]
            for coords in arr:
                label += 1
                rr, cc = draw_polygon(
                    coords[0, :] - y, coords[1, :] - x, shape=(ph, pw)
                )
                if rr.size:
                    mask[rr, cc] = label
        crop[find_boundaries(mask, mode="outer")] = (0, 255, 0)
        k = int(np.unique(mask[mask > 0]).size)
        r, c = divmod(i, cols)
        sheet.paste(Image.fromarray(crop), (c * size, r * (size + cap) + cap))
        draw.text((c * size + 4, r * (size + cap) + 4),
                  f"# {i+1}  x={x} y={y}  n={k}", fill=(0, 0, 0))
        out.append([int(x), int(y), int(k)])
    sheet.save(prefix.with_suffix(".jpg"), quality=90)
    prefix.with_name(prefix.name + "_regions.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    return out
