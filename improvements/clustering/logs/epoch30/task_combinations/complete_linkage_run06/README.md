# Run 06 settings across KS, SI, ER, IC combinations

Run 06 uses complete linkage with full-sharing distance 0.25, independent
distance 0.40, and beta-change tolerance 0.02. All runs use seed 42,
30 epochs, and the same architecture/training settings as the KS+SI+ER study.

Configs and scripts are under `configs/task_combinations/complete_linkage_run06/`
relative to `improvements/clustering`.

- GPU 0: `ks_si_er_ic`, `ks_si_ic`, `ks_er_ic`, `si_er_ic`, `ks`, `er`, `ic`.
- GPU 1: `ks_si`, `ks_er`, `ks_ic`, `si_er`, `si_ic`, `er_ic`, `si`.

SI-only is assigned to GPU 1 to balance the previous measured runtimes:
approximately 3h38m on GPU 0 and 3h40m on GPU 1. New runtimes may differ.

Each GPU runs sequentially, with no overlapping task selection. KS+SI+ER is
excluded because its seed42 Run 06 is already complete at
`../../6_complete_linkage/results/run06_gate0p25_0p40_beta0p02/ks_si_er/2026_12_08_09_19_39/`
relative to this directory. Combine that existing run with these 14 new runs
to report all 15 combinations.

Outputs use `results/<task>/<timestamp>/` and `checkpoints/<task>/<timestamp>/`
under this directory. Console/application logs stay in `clustering/logs/`;
per-run console filenames contain `complete_linkage_run06` and the GPU.

From `improvements/clustering`:

```bash
nohup bash configs/task_combinations/complete_linkage_run06/run_gpu0_30ep.sh \
  > logs/complete_linkage_run06_gpu0_launcher.log 2>&1 < /dev/null &
disown
nohup bash configs/task_combinations/complete_linkage_run06/run_gpu1_30ep.sh \
  > logs/complete_linkage_run06_gpu1_launcher.log 2>&1 < /dev/null &
disown
```

Beta stability is enabled for every multi-task run, including pairs, so the
old pairwise epoch-4 compatibility shortcut does not apply. Both grouping
and mean beta change must pass for two transitions, with minimum 3 and maximum
10 warm-up epochs. Single-task runs bypass sharing. Report validation-selected
`opt` checkpoints consistently and distinguish cap-forced from stable freezes.
Run 06 was selected on KS+SI+ER; improvement on other task sets is untested.
