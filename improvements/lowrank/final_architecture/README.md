# Final low-rank architecture: fixed-threshold RAMUSA

This folder contains the selected original RAMUSA-style low-rank approach for
the `ks`, `si` (speaker identification), and `er` tasks. It keeps the original
stage-wise truncated nuclear-norm penalty and fixed rank threshold. It does
not include adaptive tau, lambda scheduling, transformer-layer reduction,
task-combination experiments, or experiment-specific helpers.

## Selected settings

The selected hyperparameters are based on the provided best-settings image:

| Setting | Value |
| --- | --- |
| RAMUSA lambda | `0.1` |
| Layer pooling | `weighted` |
| Fixed tau threshold | `1.0` |
| Number of stages | `8` |

The selected code is the original implementation from the initial RAMUSA
implementation (`8164b12`), rather than the later adaptive-tau, layer-reduction,
or task-combination variants. The supplied image did not include a metric value,
so no test score is claimed.

The repository's existing 32-epoch training budget is retained, giving four
epochs per stage. The model uses all WavLM Large transformer layers, matching
the original approach.

## Prerequisites and paths

Use the repository's existing Python environment and dependencies. Configure
`paths.root_data_path` and `paths.root_emb_path` in
[`configs/config.yml`](./configs/config.yml) for the local dataset and
precomputed embeddings. `~` is expanded by the runner. Results and checkpoints
are written to this folder's `results/` and `checkpoints/` directories, not to
the original experiment locations.

This implementation supports the `ks_si_er` task set only. Its runner reuses
the shared dataset loader, evaluator, downstream model base, and utilities.

## Run

From the repository root:

```bash
python -u improvements/lowrank/final_architecture/run.py
```

Or from this folder:

```bash
python -u run.py --task_type ks_si_er --device_index 0 --seed 42
```

To select another config, pass `--config PATH`. Relative explicit config paths
are resolved from the caller's current directory. Supported overrides are
`--task_type`, `--device_index`, and `--seed`.

Run the focused model checks from the repository root:

```bash
python -m unittest discover -s improvements/lowrank/final_architecture/tests
```
