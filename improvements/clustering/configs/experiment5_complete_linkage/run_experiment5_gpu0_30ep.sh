#!/usr/bin/env bash
# Usage: bash configs/experiment5_complete_linkage/run_experiment5_gpu0_30ep.sh
# Three sequential KS+SI+ER runs on GPU 0.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clustering_dir="$(cd "${script_dir}/../.." && pwd)"
repository_dir="$(cd "${clustering_dir}/../.." && pwd)"
gpu_index="0"
log_dir="${clustering_dir}/logs/epoch30/6_complete_linkage/logs"
if [[ ! -f "${repository_dir}/.venv/bin/activate" ]]; then
  echo "Virtual environment not found: ${repository_dir}/.venv/bin/activate" >&2
  exit 1
fi
source "${repository_dir}/.venv/bin/activate"
cd "${clustering_dir}"
mkdir -p "${log_dir}"
configs=(
  "configs/experiment5_complete_linkage/run01_gate0p30_0p50_beta0p04_seed42_30ep.yml"
  "configs/experiment5_complete_linkage/run02_gate0p30_0p50_beta0p02_seed42_30ep.yml"
  "configs/experiment5_complete_linkage/run03_gate0p30_0p50_beta0p01_seed42_30ep.yml"
)
for config in "${configs[@]}"; do
  run_name="$(basename "${config}" .yml)"
  run_log="${log_dir}/${run_name}_gpu0_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "Starting ${run_name} on GPU ${gpu_index}; console log: ${run_log}"
  echo "Config: ${config}"
  if "${PYTHON_BIN:-python}" -u run.py --task_type ks_si_er \
      --config "${config}" --device_index "${gpu_index}" \
      > "${run_log}" 2>&1; then
    echo "Completed ${run_name}"
  else
    status=$?
    echo "${run_name} failed with exit status ${status}; inspect ${run_log}" >&2
    exit "${status}"
  fi
done
echo "All three experiment 5 runs on GPU 0 completed."
