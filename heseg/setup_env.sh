#!/bin/bash
# Rebuild the self-contained runtime: bundled CPython 3.11.10 + GPU venv.
# No conda / system python is required. Use --force to rebuild from scratch.
set -e
KIT="$(cd "$(dirname "$0")" && pwd)"

if [ "${1:-}" != "--force" ] && [ -x "$KIT/env/bin/python" ]; then
  echo "env/ already exists (use --force to rebuild)"
  exit 0
fi

PYREL=20241016
PYNAME="cpython-3.11.10+20241016-x86_64-unknown-linux-gnu-install_only.tar.gz"
PYURL="https://registry.npmmirror.com/-/binary/python-build-standalone/${PYREL}/${PYNAME}"

if [ ! -x "$KIT/python/bin/python3.11" ]; then
  echo "downloading standalone CPython 3.11.10 ..."
  curl -L --fail -o "$KIT/.python.tar.gz" "$PYURL"
  rm -rf "$KIT/python"
  mkdir -p "$KIT/python"
  tar -xzf "$KIT/.python.tar.gz" -C "$KIT/python" --strip-components=1
  rm -f "$KIT/.python.tar.gz"
fi
"$KIT/python/bin/python3.11" -V

rm -rf "$KIT/env"
"$KIT/python/bin/python3.11" -m venv "$KIT/env"

"$KIT/env/bin/python" -m pip install --disable-pip-version-check \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  'numpy==1.26.4' \
  'scipy==1.13.1' \
  'scikit-image==0.24.0' \
  'shapely==2.0.6' \
  'tifffile==2024.12.12' \
  'zarr==2.18.4' \
  'numcodecs==0.12.1' \
  'imagecodecs==2024.9.22' \
  'pillow==10.4.0' \
  tqdm \
  'openpyxl==3.1.5' \
  'onnxruntime-gpu==1.16.3' \
  'nvidia-cudnn-cu11==8.9.6.50' \
  'nvidia-cuda-runtime-cu11==11.8.89' \
  'nvidia-cublas-cu11==11.11.3.6' \
  'nvidia-cufft-cu11==10.9.0.58' \
  'nvidia-curand-cu11==10.3.0.86' \
  flatbuffers coloredlogs

"$KIT/env/bin/python" - <<'PY'
import numpy, scipy, skimage, shapely, tifffile, zarr, imagecodecs
import onnxruntime as ort
print("python stack:", numpy.__version__, scipy.__version__, skimage.__version__,
      shapely.__version__, tifffile.__version__, zarr.__version__, imagecodecs.__version__)
print("onnxruntime:", ort.__version__, ort.get_available_providers())
PY
echo "OK"
