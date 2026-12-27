#!/usr/bin/env bash
# This script only provisions the venv and its project-local wheel overlays.
set -euo pipefail
: "${VIRTUAL_ENV:?activate a fresh Python 3.12 venv first}"
: "${MERGE_DATA:?set a private MERGE_DATA directory}"
: "${PILOT_DATA:?set a private PILOT_DATA directory}"
python -c 'import sys; assert sys.version_info[:2] == (3, 12) and sys.prefix != sys.base_prefix'
requirements=experiments/merge/environment.txt
vision="$PILOT_DATA/vision/deps"
pytorch=https://download.pytorch.org/whl/cu126
python -m pip install --no-deps --index-url "$pytorch" torch==2.8.0+cu126
python -m pip install --no-deps -r <(grep -Ev '^(apache-tvm-ffi|diffusers|greenlet|pyarrow|SQLAlchemy|timm|torch|torchvision)==' "$requirements")
python -m pip install --no-deps --target "$vision" --index-url "$pytorch" torchvision==0.23.0+cu126
python -m pip install --no-deps --target "$vision" timm==1.0.20 pyarrow==21.0.0
python -m pip install --no-deps --target "$MERGE_DATA/addons" SQLAlchemy==2.0.45 greenlet==3.3.0 diffusers==0.35.2
python -m pip install --no-deps --target "$MERGE_DATA/ffi" apache-tvm-ffi==0.1.12
python -m pip install --no-deps --target "$MERGE_DATA/ninja" ninja==1.11.1.4
python -m pip install --no-deps --target "$MERGE_DATA/wan" accelerate==1.10.1
python -m pip install --no-deps --target "$MERGE_DATA/pyg" -r experiments/merge/pyg-requirements.txt
python -m pip install --no-deps --target "$MERGE_DATA/ortrt" -r experiments/merge/zoo-requirements.txt
