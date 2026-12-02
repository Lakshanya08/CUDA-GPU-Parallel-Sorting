#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts
make
./parallel_sort --n "${1:-1048576}" --seed "${2:-42}" \
  --output artifacts/sort_results.csv
