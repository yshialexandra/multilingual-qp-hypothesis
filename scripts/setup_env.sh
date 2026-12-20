#!/usr/bin/env bash
# Create the virtual environment used by the pipeline (called from train_lm_ucloud.ipynb).
#   $WORK_DIR/venv     fairseq + torch (training, preprocessing, evaluation)
#   $WORK_DIR/env.sh   source this to activate it
#
# Usage:  [WORK_DIR=/path/to/qp_lm] [TORCH_VERSION=2.8.0] bash scripts/setup_env.sh
#   WORK_DIR defaults to <repo>/runs; the notebook sets it to /work/qp_lm.
# No TensorFlow: the Wiki40B text is exported locally with export_wiki40b_hf.py and uploaded.
# fairseq 0.12.2 needs Python 3.8-3.10: if the current Python is newer, conda is used to get 3.10.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK_DIR=${WORK_DIR:-$REPO/runs}
mkdir -p "$WORK_DIR"
ENVSH="$WORK_DIR/env.sh"

# Sets PY to a Python 3.8-3.10 interpreter; only needed when a venv has to be created.
find_python() {
  if python -c 'import sys; sys.exit(0 if (3,8) <= sys.version_info[:2] <= (3,10) else 1)'; then
    PY=python
  elif command -v conda >/dev/null 2>&1; then
    conda run -n qp python -V >/dev/null 2>&1 || conda create -y -n qp python=3.10
    PY="$(conda run -n qp which python)"
  else
    echo "Need Python 3.8-3.10 (or conda); the current Python does not qualify." >&2
    exit 1
  fi
}

[ -d "$WORK_DIR/venv" ] || { find_python; $PY -m venv "$WORK_DIR/venv"; }
echo "source $WORK_DIR/venv/bin/activate" > "$ENVSH"
# shellcheck disable=SC1090
source "$ENVSH"
# pip>=24.1 refuses to install fairseq (invalid metadata in omegaconf 2.0.x / hydra-core 1.0.7)
# The pip cache lives in WORK_DIR (not ~/.cache, which may have a small quota) so that a retry
# after a network failure does not download the finished wheels again; it is removed at the end.
# Longer timeout: torch is a ~900 MB wheel and slow links stall for more than pip's default 15 s.
export PIP_CACHE_DIR="$WORK_DIR/pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1 \
       PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

# pip does not resume an interrupted download, so retry the whole install a few times.
pip_retry() {
  local i
  for i in 1 2 3; do
    pip install "$@" && return 0
    echo "pip install failed (attempt $i/3), retrying in 10 s ..." >&2
    sleep 10
  done
  return 1
}

# -U: the venv may start with an old pip (e.g. 22.0) that lacks --dry-run/--report used below.
pip_retry -q -U "pip<24.1" "setuptools<66" wheel cython "numpy<1.24"
echo "installing torch (several GB, this takes a while) ..."
# fairseq 0.12.2 depends on an unpinned torchaudio; the newest torchaudio pins the newest
# torch, so pip would download a second torch. Pin both to the same release.
# torch 2.8 on PyPI is built with CUDA 12.8, which covers Blackwell (B200, sm_100) as well as
# Turing..Hopper (sm_75-sm_90). It no longer covers older GPUs (V100, P100): for those use
# TORCH_VERSION=2.5.1. fairseq 0.12.2 trains, resumes and evaluates with torch 2.8 (tested on
# CPU); train_lm.sh also sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 as a safeguard.
# pip cannot resume an interrupted download, which on a slow link means the ~900 MB torch
# wheel may never arrive. So: let pip resolve only, fetch the files with resume, install offline.
TORCH_VERSION=${TORCH_VERSION:-2.8.0}
TORCH_REQS=("torch==$TORCH_VERSION" "torchaudio==$TORCH_VERSION")
WHEELS="$WORK_DIR/wheels"
mkdir -p "$WHEELS"
pip_retry -q --dry-run --report "$WHEELS/report.json" "${TORCH_REQS[@]}"
python "$REPO/scripts/fetch_wheels.py" "$WHEELS/report.json" "$WHEELS"
pip install --no-index --find-links "$WHEELS" "${TORCH_REQS[@]}"
echo "installing fairseq (builds C extensions) ..."
# Keep pip's default isolated build: the PyPI sdist lacks the sources of the torch C++
# extensions (clib/libbase, clib/libnat, examples/operators); setup.py only skips them when
# torch is not importable at build time. The Cython extensions the LM needs are still built.
pip_retry "fairseq==0.12.2" "sentencepiece>=0.1.99"
python -c "import fairseq.data.data_utils_fast, fairseq.data.token_block_utils_fast"
python -c "import torch, fairseq; print('torch', torch.__version__, '| fairseq', fairseq.__version__)"
rm -rf "$WORK_DIR/pip-cache" "$WHEELS"
echo "environment ready in $WORK_DIR"
