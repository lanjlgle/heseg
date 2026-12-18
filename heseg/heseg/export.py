"""Output writers: instance mask TIFF and streamed GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class GeoJsonWriter:
    """Streams a FeatureCollection without holding all features in memory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.f = self.path.open("w", encoding="utf-8")
        self.f.write('{"type":"FeatureCollection","features":[')
        self.first = True
        self.count = 0

    def add(self, coords: np.ndarray, first_id: int, decimals: int = 1) -> None:
        """coords (n,2,rays) y/x; emits one polygon per nucleus."""
        for k in range(coords.shape[0]):
            c = coords[k]
            xs = np.round(c[1], decimals).tolist()
            ys = np.round(c[0], decimals).tolist()
            ring = [[xs[i], ys[i]] for i in range(len(xs))]
            ring.append(ring[0])
            feat = {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"cell_id": first_id + k},
            }
            if not self.first:
                self.f.write(",")
            self.first = False
            self.f.write(json.dumps(feat, separators=(",", ":")))
            self.count += 1

    def close(self) -> None:
        self.f.write("]}")
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_mask(path: str | Path, mask: np.ndarray, compression: str = "zlib") -> None:
    import tifffile

    tifffile.imwrite(
        str(path),
        mask,
        compression=compression,
        bigtiff=mask.nbytes > 3_500_000_000,
        metadata={"axes": "YX"},
    )
