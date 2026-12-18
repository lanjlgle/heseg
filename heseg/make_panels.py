"""Random 500x500 region panels for a segmentation mask.

Importable (``make_panels``) and usable as a CLI:

    make_panels.py IMAGE MASK OUT_PREFIX [N] [SIZE] [SEED]
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries


def open_store(path, series=False):
    if series:
        f = tifffile.TiffFile(str(path))
        store = f.series[0].aszarr()
    else:
        store = tifffile.imread(str(path), aszarr=True)
    g = zarr.open(store, mode="r")
    try:
        keys = list(g.keys())
    except Exception:
        keys = []
    return g["0"] if keys and "0" in keys else g


def count_labels(m):
    if m.size == 0 or m.max() == 0:
        return 0
    return int(np.unique(m[m > 0]).size)


def pick_regions(msk, height, width, n, size, seed, min_nuclei=30):
    """Return [(x, y, nuclei)] of random regions.

    Tries non-overlapping, informative regions first, then relaxes to overlapping
    ones (small images) and finally to any tissue, with a bounded number of mask
    reads so panel generation stays quick on whole slides.
    """
    rng = random.Random(seed)
    picked = []
    stages = [
        (min_nuclei, False, 400),
        (min_nuclei, True, 400),
        (max(1, min_nuclei // 3), True, 600),
        (1, True, 800),
    ]
    for floor, allow_overlap, max_tries in stages:
        tries = 0
        while len(picked) < n and tries < max_tries:
            tries += 1
            x = rng.randrange(0, max(1, width - size))
            y = rng.randrange(0, max(1, height - size))
            m = np.asarray(msk[y : y + size, x : x + size])
            k = count_labels(m)
            if k < floor:
                continue
            if not allow_overlap and any(
                abs(x - px) < size and abs(y - py) < size for px, py, _ in picked
            ):
                continue
            if any(x == px and y == py for px, py, _ in picked):
                continue
            picked.append((int(x), int(y), int(k)))
        if len(picked) >= n:
            break
    return picked


def render_sheet(img, msk, picked, size, out_path, cols=5, quality=90):
    rows = (len(picked) + cols - 1) // cols
    cap = 22
    sheet = Image.new("RGB", (cols * size, rows * (size + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (x, y, k) in enumerate(picked):
        crop = np.asarray(img[y : y + size, x : x + size])
        crop = np.ascontiguousarray(crop[..., :3]).copy()
        m = np.asarray(msk[y : y + size, x : x + size])
        crop[find_boundaries(m, mode="outer")] = (0, 255, 0)
        r, c = divmod(i, cols)
        sheet.paste(Image.fromarray(crop), (c * size, r * (size + cap) + cap))
        draw.text((c * size + 4, r * (size + cap) + 4),
                  f"# {i+1}  x={x} y={y}  n={k}", fill=(0, 0, 0))
    sheet.save(out_path, quality=quality)
    return out_path


def make_panels(image_path, mask_path, prefix, n=30, size=500, seed=20261207):
    """Write <prefix>.jpg and <prefix>_regions.json; return picked regions."""
    img = open_store(image_path, series=True)
    msk = open_store(mask_path)
    height, width = img.shape[:2]
    picked = pick_regions(msk, height, width, n, size, seed)
    prefix = Path(prefix)
    render_sheet(img, msk, picked, size, prefix.with_suffix(".jpg"))
    prefix.with_name(prefix.name + "_regions.json").write_text(json.dumps(picked, indent=1))
    return picked


def main():
    image, mask, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    size = int(sys.argv[5]) if len(sys.argv) > 5 else 500
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 20261207
    picked = make_panels(image, mask, prefix, n, size, seed)
    print(f"{len(picked)} regions, nuclei per region: {[k for _, _, k in picked]}")


if __name__ == "__main__":
    main()
