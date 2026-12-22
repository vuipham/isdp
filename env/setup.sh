#!/usr/bin/env bash
# Reproducible CPU environment (Python 3.10.9 as in the upstream README, torch 2.0.0, transformers 4.26.1).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install --user uv
uv python install 3.10.9
uv venv --python 3.10.9 .venv
# setuptools<70: openai/CLIP's setup.py and clip.py import pkg_resources (removed in setuptools>=70)
echo "setuptools<70" > /tmp/isdp-build-constraints.txt
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.0.0 torchvision==0.15.1
uv pip install --python .venv/bin/python --build-constraint /tmp/isdp-build-constraints.txt -r env/requirements.lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
