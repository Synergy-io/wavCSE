# Experiment 5: complete-linkage gate and beta-stability study

All six runs use KS+SI+ER, seed 42, 30 epochs, and all WavLM Large layers.
Training, architecture, dataset splits, alpha, and regularization match the
previous complete-linkage run. Existing configs and results are preserved.

| Run | GPU | Full-sharing distance | Independent distance | Mean beta-change tolerance |
| --- | --- | --- | --- | --- |
| 01 | 0 | 0.30 | 0.50 | 0.04 |
| 02 | 0 | 0.30 | 0.50 | 0.02 |
| 03 | 0 | 0.30 | 0.50 | 0.01 |
| 04 | 1 | 0.30 | 0.45 | 0.02 |
| 05 | 1 | 0.25 | 0.45 | 0.02 |
| 06 | 1 | 0.25 | 0.40 | 0.02 |

Configs and launchers are in `configs/experiment5_complete_linkage/`, relative
to `improvements/clustering`. Each launcher runs three configs sequentially.

Launch from `improvements/clustering`:

```bash
nohup bash configs/experiment5_complete_linkage/run_experiment5_gpu0_30ep.sh \
  > logs/epoch30/6_complete_linkage/gpu0_launcher.log 2>&1 < /dev/null &
disown
nohup bash configs/experiment5_complete_linkage/run_experiment5_gpu1_30ep.sh \
  > logs/epoch30/6_complete_linkage/gpu1_launcher.log 2>&1 < /dev/null &
disown
```

## Output layout

All paths below are relative to this directory:

- `results/<run_name>/ks_si_er/<timestamp>/`: metrics, predictions, config
  snapshot, per-row clusters and beta, and warm-up diagnostics.
- `checkpoints/<run_name>/ks_si_er/<timestamp>/`: model checkpoints.
- `logs/`: per-run timestamped console logs, including application log messages.
- `gpu0_launcher.log`, `gpu1_launcher.log`: launch progress from the commands above.

The application's default logger also creates its usual duplicate
`clustering/logs/run_<timestamp>.log`. No new application logging options are
introduced; the redirected console log here captures those same messages.

## How to interpret the experiment

Beta stability is enabled for every run. At each warm-up epoch, both groupings
and beta are recalculated from current training weights. Freeze when at least
90% of complete row partitions agree and mean absolute beta change is within
the run's tolerance for two consecutive eligible transitions. Minimum warm-up
is 3 epochs; the hard cap is epoch 10. Grouping and beta freeze together;
sharing begins next epoch. Beta changes are averaged over all 6000 task-row
memberships, not constrained separately for every cluster.

Runs 01–03 isolate the beta-stability tolerance with the previous 0.30/0.50
gate. Compare them with the completed assignment-only baseline at
`../task_combinations/complete_linkage/results/ks_si_er/2026_11_29_18_41_45/`.
Runs 04–06 examine more selective gates at tolerance 0.02. Runs 04 and 05
have the same merge cutoff but different beta scaling. Changing the gate also
changes beta dynamics; equal tolerances need not produce equal freeze times.

Choose settings using validation macro accuracy and evaluate the selected
checkpoint consistently (`opt`). Report `best` separately if needed. Check
the freeze reason and epoch, beta-change history, cluster sizes, and sharing
coverage. If several runs freeze at the cap, the cap may determine their
timing rather than genuine beta stability. These are heuristic settings and
single-seed screening runs; confirm promising settings on additional seeds.
