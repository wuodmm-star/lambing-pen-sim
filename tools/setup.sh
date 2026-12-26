#!/bin/bash
# Set up everything (Ubuntu 22.04 or newer, needs curl and uv: https://docs.astral.sh/uv/). Can be run again; finished parts are skipped.
set -e
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$ROOT"; mkdir -p tools/dl assets/tex yolo runs/det
# 1. Blender 5.3 (rendering)
V=blender-5.3.0-linux-x64
if [ ! -x tools/$V/blender ]; then
  curl -fL -C - -o tools/dl/$V.tar.xz https://download.blender.org/release/Blender5.3/$V.tar.xz
  curl -fsSL https://download.blender.org/release/Blender5.3/blender-5.3.0.sha256 | grep linux-x64.tar.xz > tools/dl/sha
  (cd tools/dl && sha256sum -c sha); tar xf tools/dl/$V.tar.xz -C tools; rm tools/dl/$V.tar.xz
fi
# 2. simulation and tests
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python numpy==2.5.5 scipy==1.18.1 numba==0.68.1 mujoco==4.2.0 opencv-python-headless==5.1.0.95 pillow==13.0.0 imageio==2.39.0 imageio-ffmpeg==0.8.2
# 3. detector (choose the CUDA build that fits your driver)
[ -x .venv-yolo/bin/python ] || uv venv -q --python 3.11 .venv-yolo
uv pip install -q --python .venv-yolo/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install -q --python .venv-yolo/bin/python ultralytics==8.4.260
[ -f yolo/yolo26s-pose.pt ] || curl -fsSL -o yolo/yolo26s-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-pose.pt
# 4. ground, walls and skies from Poly Haven (CC0)
.venv/bin/python src/tex_get.py
echo "ready"
