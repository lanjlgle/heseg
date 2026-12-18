#!/bin/bash
# Batch segment every image in a folder.
#   ./segment_folder.sh /path/to/images [--provider cuda] [--force] ...
set -e
KIT="$(cd "$(dirname "$0")" && pwd)"
exec "$KIT/run.sh" "$KIT/segment_folder.py" "$@"
