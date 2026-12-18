"""Image sources and tile scheduling.

``open_image`` returns an object exposing ``shape`` and ``read(oy, ox, h, w)``.
Tiled/pyramidal TIFFs (Aperio SVS, KFBIO, generic BigTIFF) are read tile by tile
through ``tifffile`` + ``zarr``, so a 1.5 Gpx slide never has to fit in RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TileSpec:
    oy: int
    ox: int
    core_y0: int
    core_y1: int
    core_x0: int
    core_x1: int


def _as_rgb(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    elif a.ndim == 3:
        if a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
            a = np.moveaxis(a, 0, -1)
        a = a[..., :3]
    if a.dtype == np.uint16:
        a = (a / 257.0).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


class ArraySource:
    def __init__(self, arr: np.ndarray):
        self.arr = _as_rgb(arr)
        self.shape = self.arr.shape

    def read(self, oy: int, ox: int, h: int, w: int) -> np.ndarray:
        return self.arr[oy : oy + h, ox : ox + w]


class TiffSource:
    """Lazy reader for (tiled, possibly pyramidal) TIFF/WSI files."""

    def __init__(self, path: str | Path):
        import tifffile

        self.path = Path(path)
        self._f = tifffile.TiffFile(str(self.path))
        series = self._f.series[0]
        self.shape = tuple(series.shape)
        self._page = self._f.pages[0]
        self._ntiles_x = (
            (self._page.imagewidth + self._page.tilewidth - 1) // self._page.tilewidth
            if self._page.tilewidth
            else 0
        )
        self._z = None
        self._arr = None
        try:
            import zarr

            store = series.aszarr()
            group = zarr.open(store, mode="r")
            self._z = group["0"] if hasattr(group, "keys") and "0" in group else group
        except Exception:
            self._arr = tifffile.imread(str(self.path))

    def read(self, oy: int, ox: int, h: int, w: int) -> np.ndarray:
        if self._z is not None:
            try:
                return np.asarray(self._z[oy : oy + h, ox : ox + w])
            except Exception:
                if self._manual_supported():
                    return self._read_manual(oy, ox, h, w)
                raise
        return self._arr[oy : oy + h, ox : ox + w]

    def _manual_supported(self) -> bool:
        page = self._page
        return (
            bool(page.tilewidth)
            and bool(page.tilelength)
            and int(page.compression) == 7  # JPEG
            and int(page.samplesperpixel) == 3
        )

    def _read_manual(self, oy: int, ox: int, h: int, w: int) -> np.ndarray:
        """Tile-by-tile JPEG decode fallback.

        Some scanner files contain JPEG tiles whose SOF height is smaller than
        TileLength (e.g. 255 instead of 256 at row 65280 = 65535 - 255), which
        tifffile refuses to reshape.  Decode each tile here and pad short
        tiles with zeros to the nominal tile size.
        """
        import imagecodecs

        page = self._page
        tw, tl = page.tilewidth, page.tilelength
        img_h, img_w = page.imagelength, page.imagewidth
        y1 = min(oy + h, img_h)
        x1 = min(ox + w, img_w)
        out = np.zeros((h, w, 3), dtype=np.uint8)
        with open(self.path, "rb") as fh:
            for ty in range(oy // tl, (y1 - 1) // tl + 1):
                for tx in range(ox // tw, (x1 - 1) // tw + 1):
                    idx = ty * self._ntiles_x + tx
                    fh.seek(page.dataoffsets[idx])
                    data = fh.read(page.databytecounts[idx])
                    tile = imagecodecs.jpeg_decode(data)
                    if tile.ndim == 2:
                        tile = np.stack([tile] * 3, axis=-1)
                    if tile.shape[0] != tl or tile.shape[1] != tw or tile.shape[2] != 3:
                        pad = np.zeros((tl, tw, 3), dtype=tile.dtype)
                        ph, pw = min(tl, tile.shape[0]), min(tw, tile.shape[1])
                        pad[:ph, :pw] = tile[:ph, :pw, :3]
                        tile = pad
                    gy, gx = ty * tl, tx * tw
                    ya, xa = max(oy, gy), max(ox, gx)
                    yb, xb = min(oy + h, gy + tl), min(ox + w, gx + tw)
                    out[ya - oy : yb - oy, xa - ox : xb - ox] = tile[ya - gy : yb - gy, xa - gx : xb - gx]
        return out


class RoiSource:
    """View on a sub-rectangle of another source."""

    def __init__(self, src, x0: int, y0: int, w: int, h: int):
        sh, sw = src.shape[:2]
        x0 = max(0, min(int(x0), sw - 1))
        y0 = max(0, min(int(y0), sh - 1))
        w = max(1, min(int(w), sw - x0))
        h = max(1, min(int(h), sh - y0))
        self.src, self.x0, self.y0 = src, x0, y0
        self.shape = (h, w, 3)

    def read(self, oy: int, ox: int, h: int, w: int) -> np.ndarray:
        return self.src.read(self.y0 + oy, self.x0 + ox, h, w)


def open_image(path: str | Path, roi: tuple[int, int, int, int] | None = None):
    """Open an image as a tile-readable source (H, W, 3) uint8."""
    path = Path(path)
    src = None
    if path.suffix.lower() in {".tif", ".tiff", ".btf", ".svs"}:
        try:
            src = TiffSource(path)
        except Exception:
            src = None
    if src is None:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        src = ArraySource(np.asarray(Image.open(path).convert("RGB")))
    if roi is not None:
        src = RoiSource(src, *roi)
    return src


def load_image(path: str | Path) -> np.ndarray:
    """Convenience wrapper returning the whole image as an array (small files)."""
    src = open_image(path)
    return src.read(0, 0, *src.shape[:2])


def _origins(n: int, tile: int, stride: int) -> list[int]:
    if n <= tile:
        return [0]
    out = list(range(0, n - tile + 1, stride))
    if out[-1] != n - tile:
        out.append(n - tile)
    return out


def plan_tiles(height: int, width: int, tile: int, overlap: int) -> list[TileSpec]:
    """Grid tiles whose cores partition the image exactly."""
    if overlap * 2 >= tile:
        raise ValueError(f"overlap ({overlap}) must be < tile/2 ({tile / 2})")

    stride = tile - 2 * overlap
    ys = _origins(height, tile, stride)
    xs = _origins(width, tile, stride)

    def cuts(orig: list[int]) -> list[int]:
        return [(orig[i + 1] + orig[i] + tile) // 2 for i in range(len(orig) - 1)]

    y_cuts = cuts(ys)
    x_cuts = cuts(xs)

    specs: list[TileSpec] = []
    for i, oy in enumerate(ys):
        cy0 = 0 if i == 0 else y_cuts[i - 1]
        cy1 = height if i == len(ys) - 1 else y_cuts[i]
        for j, ox in enumerate(xs):
            cx0 = 0 if j == 0 else x_cuts[j - 1]
            cx1 = width if j == len(xs) - 1 else x_cuts[j]
            specs.append(TileSpec(oy, ox, cy0, cy1, cx0, cx1))
    return specs


def read_tile(src, oy: int, ox: int, tile: int) -> np.ndarray:
    """Read one tile from a source, padding right/bottom to tile x tile."""
    h, w = src.shape[:2]
    y1, x1 = min(oy + tile, h), min(ox + tile, w)
    block = _as_rgb(src.read(oy, ox, y1 - oy, x1 - ox))
    ph, pw = y1 - oy, x1 - ox
    if ph == tile and pw == tile:
        return block
    out = np.empty((tile, tile, 3), dtype=np.uint8)
    out[:ph, :pw] = block
    if ph < tile:
        out[ph:, :] = out[ph - 1 : ph, :]
    if pw < tile:
        out[:, pw:] = out[:, pw - 1 : pw]
    return out
