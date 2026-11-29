#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo "Usage: bash scripts/demo.sh [prepared Dolly split directory]" >&2
    exit 2
fi

run_config='ticks=4 seed=17 outages="bursty" dropout-rate=0.3 measure=true'
if (( $# == 1 )); then
    dataset_dir=$(cd -- "$1" && pwd -P)
    dataset_value=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1], ensure_ascii=False))' "$dataset_dir")
    run_config+=" model=\"tinystories-2k\" dataset-dir=$dataset_value max-length=64 eval-max-examples=24 example-cap=3000 clip-norm=0.5"
fi

repo_dir=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$repo_dir"
export FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION=1
exec flwr run ./scripts --stream \
    --federation-config="num-supernodes=5 client-resources-num-cpus=1 client-resources-num-gpus=0 init-args-num-cpus=1" \
    --run-config "$run_config"
