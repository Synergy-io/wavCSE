# Final decomposition architecture

This folder contains a dedicated copy of the current FTN-inspired decomposition
implementation. Selection is **provisional**: it preserves the current working
model, trainer and configuration; no winning experiment or accuracy result is
asserted by this restructuring.

Sources retained in `improvements/decomposition/`:

- `models/ftn_model.py` → `models/model.py`
- `trainers/ftn_trainer.py` → `trainers/trainer.py`
- `run_ftn.py` → `run.py`
- `configs/ftn_config.yml` → `configs/config.yml`

The model uses shared FC2 weights and bias plus private, bias-free rank-16
updates (`W_shared + U_t V_t`). It retains frozen WavLM Large embeddings with
all 25 hidden states, SMP pooling, the same dropout, optimizer, regularization,
scheduler, diagnostics and ER-only label smoothing. The custom trainer and the
runner's MLflow reporting and label-smoothed evaluator are preserved. Model
parameter names are unchanged, so original state-dict checkpoints remain
compatible for matching task combinations and model settings.

## Environment and data

Use the repository's Python 3.9 environment and `pyproject.toml` dependencies.
Run commands below after activating that environment, from the `wavCSE/`
repository root unless otherwise stated. The default config retains CUDA device
0, seed 42 and tasks `ks_si_er`. Data paths remain `~/voice_dataset` and
`~/dataset/embedding`; they are expanded by the shared embedding loader. Configure
these for your existing datasets and cached `(25, 1024)` embeddings. Existing
repository `.env` loading and MLflow tracking configuration are retained.

## Run

```bash
python improvements/decomposition/final_architecture/run.py
python improvements/decomposition/final_architecture/run.py --task_type ks_si_er_ic --device_index 0 --seed 42

cd improvements/decomposition/final_architecture
python run.py --config configs/config.yml --task_type ks_er
```

All 15 nonempty task subsets are supported in canonical order `ks`, `si`, `er`,
`ic`, joined by underscores. `si` means speaker identification (SID). Unknown,
duplicate or out-of-order task names are rejected. The existing `--tasks KS SID
ER IC` alias remains supported; use either `--tasks` or `--task_type`.

The default config is always this folder's `configs/config.yml`. Explicit
relative `--config` paths resolve from the caller's working directory. Omitted
task, device-index and seed arguments preserve their config values; supplied
arguments override them and are recorded in the run configuration. To invoke
from another directory, use an absolute path to this `run.py` with the same
repository environment.

Default outputs are isolated in this folder:

- `logs/`: timestamped runner logs.
- `results/<COMBINATION>/<timestamp>/`: configuration, training curves, reports,
  predictions and `eval_metrics_{opt,best,epoch}.json`.
- `results/summary.csv`: combined task accuracies.
- `checkpoints/<COMBINATION>/<timestamp>/`: model checkpoints.

Relative output roots in custom configs also resolve from this folder; absolute
output roots are preserved. Generated logs, results and checkpoints are ignored
by Git. Shared model bases, loaders, evaluators, pooling and generic helpers
continue to come from the repository's downstream infrastructure. Local
architecture imports use the full `improvements.decomposition.final_architecture`
package path to avoid collisions with legacy top-level imports.

## Verification

```bash
# From the repository root:
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m unittest discover -s improvements/decomposition/final_architecture/tests -v

# From this folder:
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The checks cover all 15 combinations, exact original/new forward and gradient
parity with matching state dicts, input/output shapes, one CPU training epoch,
checkpoint loading and evaluation, CLI task validation, config defaults and
shared imports. A complete runner smoke test uses synthetic embeddings, a tiny
model, temporary outputs and disabled external tracking. These checks do not
measure accuracy on real datasets or start a full production training run.
