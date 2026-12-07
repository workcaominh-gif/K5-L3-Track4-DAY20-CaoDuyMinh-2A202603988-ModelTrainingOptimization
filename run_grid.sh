#!/usr/bin/env bash
# Day 20 grid for Cao Duy Minh (Mac M1 Pro, MPS). Usage: ./run_grid.sh stage1 | ./run_grid.sh seed1 <cfg>
# Common: yolo26n, construction-ppe (600/200/200), 20 epochs, imgsz 416, batch 16, AdamW lr0=0.002 (explicit, not auto).
set -euo pipefail
cd "$(dirname "$0")"
source .venv-d20/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
D=data/construction-ppe/data.yaml
C="data=$D epochs=20 imgsz=416 batch=16 optimizer=AdamW lr0=0.002 workers=4"

run() {  # run <name> <extra train.py flags...> -- <extra key=value>; seed taken from the name
  local name=$1; shift
  local seed=${name##*_s}
  [ -d "runs/$name" ] && { echo "skip $name (exists)"; return; }
  python tools/train.py --name "$name" "$@" $C seed=$seed
  python tools/evaluate.py "runs/$name" --data $D
}

cfg_args() {
  case $1 in
    base) echo "";;
    wsd)  echo "--schedule wsd --decay 0.2";;
    hsv)  echo "hsv_v=0.6 hsv_s=0.9";;
    lpft) echo "--lpft 5 --freeze-layers 10";;
    *) echo "unknown cfg $1" >&2; exit 1;;
  esac
}

case ${1:-} in
  stage1) for c in base wsd hsv lpft; do run ${c}_s0 $(cfg_args $c); done;;
  seed1)  for c in base ${2:?cfg}; do run ${c}_s1 $(cfg_args $c); done;;
  seed2)  for c in base ${2:?cfg}; do run ${c}_s2 $(cfg_args $c); done;;
  *) echo "usage: $0 stage1 | seed1 <cfg>"; exit 1;;
esac
