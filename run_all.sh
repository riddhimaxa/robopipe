#!/usr/bin/env bash
# Reproduce every number in README.md (about 3 minutes on a laptop CPU)
set -e
cd "$(dirname "$0")/scripts"
python generate_demos.py
python validate_benchmark.py
python train_eval.py
