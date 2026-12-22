# heseg — H&E nucleus segmentation

Standalone H&E nucleus segmentation built on the 10x Space Ranger 4.1.0
StarDist ONNX model. It does not use Martian or Space Ranger's Python code,
and runs on GPU (CUDA) or CPU.

- **Tool source:** [`heseg/`](heseg/) — see [`heseg/README.md`](heseg/README.md)
  and [`heseg/README_kit.md`](heseg/README_kit.md)
- **Development log / decisions:** [`log.md`](log.md)

Quick start on the deployment server:

```bash
cd heseg_kit
./segment_folder.sh /path/to/HE_images --provider cuda
# optional legacy outputs:
./segment_folder.sh /path/to/HE_images --provider cuda --rasterize --geojson
```

By default each image writes `run_metrics.json` (the atomic completion marker)
plus `panels.jpg` / `panels_regions.json` (5 random region overviews rendered
from kept polygons, `--regions 0` disables); `--rasterize` adds
`nucleus_instance_mask.tif` and `--geojson` adds
`nucleus_segmentations.geojson`.

## Notes on intentionally excluded files

This repository was extracted from a larger local working directory. The
following items are **not** part of the repository:

- `spaceranger/` and `spaceranger-4.1.0.tar.gz` — upstream 10x Space Ranger
  4.1.0 source/archive, used only during development to verify the model
  outputs; heseg does not depend on its Python code.
- `.tools/` — local development Python/toolchain on Windows.
- `_verify/`, `_pkg_extract/`, `HE_analysis/` — local test outputs, extracted
  packages and analysis artifacts.
- Local requirement notes and spreadsheets.
- The ONNX model itself (`model/stardist_models/latest/`); `setup_env.sh`
  downloads/prepares the kit environment and model is taken from the Space
  Ranger 4.1.0 distribution as documented in `heseg/README_kit.md`.

See [`.gitignore`](.gitignore) for the matching ignore rules.
