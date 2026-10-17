# Source this to run the fusion scripts. Uses the repository's .venv when it has a working
# interpreter. Otherwise it falls back to the original machine's setup: the .venv interpreter
# symlink was dangling there, so a system Python 3.10 ran with the venv's site-packages on
# PYTHONPATH, and a shim dir supplied a stdlib extension missing from that build (_bz2,
# needed by torchvision).
_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "$_REPO/.venv/bin/python" ]; then
  export PY="$_REPO/.venv/bin/python"
else
  export PYTHONPATH="$_REPO/.venv/lib/python3.10/site-packages:/tmp/claude-1003/-media-bisg-SSD-8TB-github-polesight-polesight-dataset/7895a749-180d-43f2-a3f9-ffe4528ed802/scratchpad/shim"
  export PY=/usr/local/bin/python3.10
fi
export WANDB_MODE=disabled
# Model scale for run_stage*.sh; override with e.g. MODEL=yolo26m-seg.
export MODEL="${MODEL:-yolo11m-seg}"
