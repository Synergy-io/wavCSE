#!/usr/bin/env bash
# Usage: bash configs/task_combinations/complete_linkage_run06/run_gpu1_30ep.sh
# Run 06 settings; all six pairs plus SI-only for balanced runtime.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clustering_dir="$(cd "${script_dir}/../../.." && pwd)"
repository_dir="$(cd "${clustering_dir}/../.." && pwd)"
gpu_index="1"
task_types=(ks_si ks_er ks_ic si_er si_ic er_ic si)
source "${repository_dir}/.venv/bin/activate"
cd "${clustering_dir}"
mkdir -p logs
for task_type in "${task_types[@]}"; do
  run_log="logs/${task_type}_complete_linkage_run06_gpu1_seed42_30ep_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "Starting ${task_type} on GPU ${gpu_index}; console log: ${clustering_dir}/${run_log}"
  if "${PYTHON_BIN:-python}" -u run.py --task_type "${task_type}" \
      --config configs/task_combinations/complete_linkage_run06/run06_gpu1_seed42_30ep.yml \
      --device_index "${gpu_index}" > "${run_log}" 2>&1; then
    echo "Completed ${task_type}"
  else
    status=$?
    echo "Failed ${task_type}; inspect ${run_log}" >&2
    exit "${status}"
  fi
done
echo "All Run 06 task combinations assigned to GPU 1 completed."
