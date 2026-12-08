#!/usr/bin/env bash
set -euo pipefail

runner="$(dirname "$0")/run_ftn.py"
python "$runner" --tasks KS
python "$runner" --tasks SID
python "$runner" --tasks ER
python "$runner" --tasks IC
python "$runner" --tasks KS SID
python "$runner" --tasks KS ER
python "$runner" --tasks KS IC
python "$runner" --tasks SID ER
python "$runner" --tasks SID IC
python "$runner" --tasks ER IC
python "$runner" --tasks KS SID ER
python "$runner" --tasks KS SID IC
python "$runner" --tasks KS ER IC
python "$runner" --tasks SID ER IC
# python "$runner" --tasks KS SID ER IC
