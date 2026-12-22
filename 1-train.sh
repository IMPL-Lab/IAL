#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" NO_ALBUMENTATIONS_UPDATE=1 XFORMERS_DISABLED=1

usage() {
    echo "Usage: bash 1-train.sh {singapore|rainy|night} {swiftnet|dinov2-b|dinov2-l} [both|source|uda|resume] [checkpoint]" >&2
    exit 2
}
(( $# >= 2 && $# <= 4 )) || usage
domain=$1
encoder=$2
stage=${3:-both}
checkpoint=${4:-}
case "$domain" in singapore|rainy|night) ;; *) usage ;; esac
case "$encoder" in swiftnet|dinov2-b|dinov2-l) ;; *) usage ;; esac

run_stage() {
    local phase=$1
    shift
    torchrun --nproc_per_node=4 --master_port="${PORT:-29500}" \
        scripts/uda.py "$phase" "$domain" "$encoder" "$@"
}

case "$stage" in
    both|source)
        args=()
        if [[ -n "$checkpoint" ]]; then args=(--init "$checkpoint"); fi
        run_stage source "${args[@]}"
        if [[ "$stage" == both ]]; then run_stage uda; fi
        ;;
    uda)
        [[ -z "$checkpoint" ]] || usage
        run_stage uda
        ;;
    resume)
        if [[ -z "$checkpoint" ]]; then
            checkpoint=$(cat "work_dirs/$domain/$encoder/uda/last_checkpoint")
        fi
        run_stage uda --resume "$checkpoint"
        ;;
    *) usage ;;
esac
