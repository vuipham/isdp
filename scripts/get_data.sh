#!/usr/bin/env bash
# Flickr30k shard 0/9 (3,532 images, test split) from the Hugging Face mirror lmms-lab/flickr30k.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
F=data/raw/flickr30k-test-00000.parquet
[ -f "$F" ] || curl -L -o "$F" "https://huggingface.co/datasets/lmms-lab/flickr30k/resolve/main/data/test-00000-of-00009.parquet"
echo "d13d9758b0b4a4f8ff46b26c09cc76b7fa40bd40fe556b153a628c95a7ffd931  $F" | sha256sum -c -
# Upstream code (pinned commit) for the equivalence check
[ -d upstream/src ] || git clone https://github.com/razla/I-See-Dead-People-Gray-Box-Adversarial-Attack-on-Image-To-Text-Models.git upstream/src
git -C upstream/src checkout -q e6d69670fb11e205257887f6fa46969b71c0b77c
