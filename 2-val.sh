#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" NO_ALBUMENTATIONS_UPDATE=1 XFORMERS_DISABLED=1
if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash 2-val.sh {singapore|rainy|night} {swiftnet|dinov2-b|dinov2-l} [epoch]" >&2
    exit 2
fi
args=()
if (( $# == 3 )); then args=(--epoch "$3"); fi
torchrun --nproc_per_node="${GPUS:-4}" --master_port="${PORT:-29503}" \
    scripts/uda.py test "$1" "$2" "${args[@]}"
