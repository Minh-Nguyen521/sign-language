#!/usr/bin/env bash
# Run the full experiment matrix for all three directions.
# Each run writes results/logs/<name>.log, results/checkpoints/<name>.pt,
# results/metrics/<name>_* and results/plots/<name>_*.png.
set -euo pipefail
cd "$(dirname "$0")"

PY=python3

run() {
  local name="$1"; shift
  $PY src/train.py --save --name "$name" "$@"
  $PY src/evaluate.py --ckpt "results/checkpoints/${name}.pt"
}

# Direction 1: CNN
run cnn_baseline     --model cnn --epochs 25 --augment
run cnn_noaug        --model cnn --epochs 25

# Direction 1: pretrained backbones (probe vs fine-tune)
run resnet50_probe      --model resnet50 --freeze --epochs 15 --augment
run resnet50_finetune   --model resnet50 --epochs 15 --augment
run resnet50_smallstem  --model resnet50 --small-stem --epochs 15 --augment
run convnext_probe      --model convnext_tiny --freeze --epochs 15 --augment
run convnext_finetune   --model convnext_tiny --epochs 15 --augment

# Direction 2: Transformer
run vit_small --model vit_small --epochs 30 --augment

# Direction 3: concept-based models
run cbm --model cbm --epochs 25 --augment
run cem --model cem --epochs 25 --augment
run dcr --model dcr --epochs 25 --augment

$PY src/summarize.py
