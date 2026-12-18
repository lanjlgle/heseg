#!/bin/bash
# Launch a python script with the kit's GPU environment (CUDA 11.8 user libs).
set -e
KIT="$(cd "$(dirname "$0")" && pwd)"
NVP="$KIT/env/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$NVP/cudnn/lib:$NVP/cublas/lib:$NVP/cufft/lib:$NVP/curand/lib:$NVP/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$KIT/env/bin/python" "$@"
