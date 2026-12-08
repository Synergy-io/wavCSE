# Run 06: seeds 43 and 44

Repeat the seed-42 KS+SI+ER experiment with seed 43 on GPU 0 and seed 44 on
GPU 1. Each uses 30 epochs, all layers, complete linkage, distance thresholds
0.25/0.40, and mean beta-change tolerance 0.02. Architecture, optimizer,
regularization, dataset splits, and warm-up settings match Run 06.

Configuration files are in `configs/experiment5_complete_linkage/different_seeds/`
relative to `improvements/clustering`. The configured global seed controls
initialization, dropout, and data shuffling. The unused matrix-mode K-means seed
is retained unchanged; complete linkage does not run K-means.

Output layout relative to this directory:

- `seed43/results/ks_si_er/<timestamp>/` and `seed44/results/ks_si_er/<timestamp>/`
- `seed43/checkpoints/ks_si_er/<timestamp>/` and `seed44/checkpoints/ks_si_er/<timestamp>/`
- `run06_seed43_gpu0.log` and `run06_seed44_gpu1.log` when using the commands below.

From `improvements/clustering`:

```bash
nohup ../../.venv/bin/python -u run.py --task_type ks_si_er \
  --config configs/experiment5_complete_linkage/different_seeds/run06_gate0p25_0p40_beta0p02_seed43_30ep.yml \
  --device_index 0 \
  > logs/epoch30/6_complete_linkage/different_seeds/run06_seed43_gpu0.log 2>&1 < /dev/null &
disown
nohup ../../.venv/bin/python -u run.py --task_type ks_si_er \
  --config configs/experiment5_complete_linkage/different_seeds/run06_gate0p25_0p40_beta0p02_seed44_30ep.yml \
  --device_index 1 \
  > logs/epoch30/6_complete_linkage/different_seeds/run06_seed44_gpu1.log 2>&1 < /dev/null &
disown
```

After completion, compare seeds 42/43/44 using validation-macro-selected `opt`
checkpoints. Report individual task accuracies, macro mean and sample standard
deviation, freeze epochs/reasons, and cluster coverage. A cap-forced freeze is
not evidence of beta stability. Do not pick the highest test-scoring seed.
These runs assess repeatability on three tasks; extending the settings to
four tasks still needs a separate comparison with the four-task baseline.
