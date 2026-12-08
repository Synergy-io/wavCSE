# Row-wise complete-linkage soft sharing

This folder contains the selected NCMTL complete-linkage architecture, its own
runner, a minimal configuration, and focused checks. It lives inside wavCSE
and reuses the shared downstream infrastructure. Architecture-specific runtime
imports stay inside this folder; the old experiment implementations are not
imported or modified.

## Selected settings and evidence

The selected settings are **distance thresholds 0.25/0.40 and mean beta-change
tolerance 0.02**, provided in [configs/config.yml](configs/config.yml).

These settings were selected by validation macro accuracy among six tested
settings for variable-size task groups. On the three-task KS+SI+ER
seed-42 run, validation macro accuracy was 0.921726 and test macro accuracy at
the validation-macro-selected checkpoint was 0.912522. Across seeds 42/43/44,
mean test macro accuracy was 0.908619 with sample SD 0.003381; two seeds reached
beta stability and the third reached the warm-up cap. Earlier confidence-based
sharing remains a performance reference but is not included in this folder.

## Files and dependencies

```text
final_architecture/
├── README.md
├── __init__.py
├── run.py
├── configs/config.yml
├── models/
│   ├── __init__.py
│   └── model.py
├── trainers/
│   ├── __init__.py
│   └── trainer.py
├── utils/
│   ├── __init__.py
│   ├── row_cluster_sharing.py
│   └── candidate_row_distances.py
└── tests/
    ├── __init__.py
    └── test_model.py
```

Use the existing repository `.venv` and dependency declarations. Shared
`downstream/model`, `trainer`, `dataset`, `evaluator`, `pooling`, and `utils`
provide base behavior. The shared seed, TensorBoard, and MLflow helpers remain
under `improvements/`. No separate dependency installation or embedding
extraction is needed when the cached embeddings are available.

The default data paths are `~/voice_dataset` and `~/dataset/embedding`, matching
the selected experiment. Dataset metadata and mean-pooled WavLM Large embeddings
must exist for every selected task. Data paths retain the shared loader's
tilde expansion behavior.

## Network and task support

The model consumes all 25 saved WavLM Large embedding rows, each with 1024
features. Mean frame pooling happened during extraction. Training uses a
shared 1024→512 projection, automatic layer pooling with initial parameter
0.01, and a shared 512→2000 layer. Shared activations are identity; shared
dropout rates are 0.4 and 0.6. Each task has its own bias-free 2000→2000
candidate layer and classifier. Candidates start with identical values but
remain separate parameters. Their initialization order matches the selected
implementation, including classifier construction in the shared base model.

Supported task tokens are KS (`ks`, 12 classes), speaker identification
(`si`, 1251 classes), emotion recognition (`er`, 4 classes), and intent
classification (`ic`, 31 classes). Any nonempty subset in any order is allowed;
duplicate, empty, and unknown tokens are rejected. The default is `ks_si_er`.
The clustering helper accepts arbitrary task counts; supporting additional
application tasks still requires corresponding mappings, data, and embeddings.

## Complete-linkage sharing

For each corresponding candidate row, calculate the normalized distance

`q(i,j) = ||w_i - w_j||_2 / max(||w_i||_2 + ||w_j||_2, 1e-12)`.

Start from singleton task groups. Repeatedly merge the closest groups using
the maximum distance between their members, stopping at distance 0.40.
Ties are deterministic and use task names. For every nonsingleton group G:

`diameter_G = max(q(i,j) for i,j in G)`

`beta_G = clip((0.40 - diameter_G) / (0.40 - 0.25), 0, 1)`.

Singleton beta is zero. Distances <=0.25 yield full sharing, distances between
0.25 and 0.40 yield partial sharing, and distances >=0.40 do not merge.
Rows can have multiple pairs, triples, one group containing all selected tasks,
and independent singletons. No fixed K or relative-margin confidence is used.

After every optimizer update, calculate each cluster's current mean C_G and
apply `w_i <- w_i + beta_G * (C_G - w_i)` to all its members simultaneously.
Add the selected beta-weighted, detached-centre cluster penalty with alpha
0.001, alongside the shared task losses and configured L1/L2 terms. Task losses
are averaged over selected tasks as in the source implementation.

## Warm-up and beta freezing

During adaptive warm-up, candidates learn independently. Proposed groups and
beta values are recomputed at each training epoch end. Freeze both together
when these conditions hold for two consecutive eligible transitions:

- At least 90% of candidate rows retain the same complete task grouping.
- Mean absolute beta change <=0.02, averaged over all row/task memberships.

Minimum warm-up is 3 epochs and maximum is 10. At the maximum, freeze even if
stability conditions fail and record that reason. Projection starts in the
next epoch, including the initial projection. Thereafter groups and beta stay
fixed while the network weights and cluster centres continue changing.

The same partition-and-beta check applies to two-task runs. Single-task runs
bypass clustering. Validation/test do not change groups or beta. A two-epoch
test cannot verify post-warm-up sharing under the default settings.

## Configuration

`configs/config.yml` includes only settings consumed by this final runner,
model, trainer, and their shared infrastructure. There are no K-means options,
matrix/row strategy selectors, fixed-warm-up settings, old pair-confidence
thresholds, or hard-sharing alternatives. Identical initialization, identity
activation, complete linkage, and adaptive soft sharing are the selected
behavior and need no selector variables.

The default is 30 epochs, seed 42, CUDA index 1, batch size 2048, learning rate
0.0025, and label smoothing 0.1. The beta-change tolerance remains visible as
`ncmtl.row_warmup_beta_change_threshold: 0.02`. Change tasks, seed, GPU, or
training budget through the documented config/CLI when starting a new run.

`mlflow.enabled` controls optional external tracking; set it to `false` for
local-only checks. Tracking failures are logged and local training continues.
TensorBoard is disabled by default. Optional gradient clipping is null.

### Variables added to the base wavCSE configuration

The reference configuration is
[base_alllayers_config.yml](../../base/configs/base_alllayers_config.yml).
The following keys are present in this architecture's configuration and absent
from that base configuration. Scheduler keys are renamed equivalents of base
settings, rather than new clustering parameters.

| Variable | Default | Responsibility |
| --- | --- | --- |
| `task_type` | `ks_si_er` | Selects the tasks to train when `--task_type` is omitted. |
| `ncmtl.alpha` | `0.001` | Scales the beta-weighted cluster penalty in the training loss; does not directly set projection strength. |
| `ncmtl.cluster_full_share_max_relative_distance` | `0.25` | Cluster diameters at or below this distance receive beta = 1, giving full sharing. |
| `ncmtl.cluster_independent_min_relative_distance` | `0.40` | Stops merges at this distance; together with the lower gate, defines the linear decrease in beta from 1 to 0. |
| `ncmtl.row_warmup_beta_change_threshold` | `0.02` | Maximum mean absolute change in beta between successive epoch-end proposals for a stable transition. Beta is represented per row/task membership, so this is an average, not a limit on each cluster individually. |
| `ncmtl.row_warmup_min_epochs` | `3` | Earliest epoch at which a transition can count toward warm-up stability. |
| `ncmtl.row_warmup_max_epochs` | `10` | Caps independent warm-up; freezes the latest groups and beta even if stability has not been reached. |
| `ncmtl.row_warmup_stability_threshold` | `0.90` | Minimum fraction of rows whose complete grouping is unchanged between successive proposals. |
| `ncmtl.row_warmup_stability_patience` | `2` | Number of consecutive eligible transitions satisfying both grouping and beta stability before freezing. |
| `ncmtl.row_cluster_chunk_size` | `128` | Number of candidate rows processed together for distance calculations; controls temporary memory use, not the clustering threshold. |
| `ncmtl.log_candidate_row_distances` | `true` | Enables raw candidate-row distance diagnostics for multitask runs; does not control sharing. |
| `training.label_smoothing` | `0.1` | Smooths training cross-entropy targets to reduce overconfidence; validation uses unsmoothed cross-entropy. |
| `training.gradient_clip_norm` | `null` | Optional maximum gradient norm before the optimizer update; null disables clipping. |
| `training.scheduler_patience` | `3` | Learning-rate scheduler patience; replaces the base key `training.patience` (value 1). |
| `training.scheduler_factor` | `0.5` | Learning-rate reduction multiplier; replaces the base key `training.factor` (also 0.5). |
| `tensorboard.enabled` | `false` | Enables or disables optional TensorBoard tracking. |
| `mlflow.enabled` | `true` | Enables or disables optional MLflow tracking. |

The `ncmtl` block controls complete-linkage soft sharing. Single-task runs bypass
clustering. After warm-up, group membership and beta remain frozen; weights and
cluster centres continue learning. The chunk size and diagnostic flag are
implementation controls, while the gates and stability criteria determine
sharing behavior.

## Running

From the repository root:

```bash
source .venv/bin/activate
nohup python -u improvements/clustering/final_architecture/run.py \
  > /tmp/clustering_final_default.log 2>&1 < /dev/null &
disown
```

From this folder:

```bash
source ../../../.venv/bin/activate
nohup python -u run.py --task_type ks_si_er_ic --device_index 0 --seed 42 \
  > /tmp/clustering_final_four_tasks_seed42.log 2>&1 < /dev/null &
disown
```

The runner can also be invoked by absolute path from any other directory.
`--config` defaults to this folder's `configs/config.yml`, regardless of caller
directory. An explicit relative `--config` path is resolved from the caller's
directory. `--task_type`, `--device_index`, and `--seed` override their configured
values only when supplied. The existing shared device helper may fall back
to CPU when CUDA is unavailable; confirm the startup device message.

## Output and checkpoint policy

Relative output roots are resolved from `final_architecture/`, never from the
caller's directory. Task names and a timestamp are appended automatically:

```text
logs/final_<tasks>_<timestamp>.log
results/<tasks>/<timestamp>/
checkpoints/<tasks>/<timestamp>/
```

Outputs are distinct from old experiments. They are ignored by the local
`.gitignore`. A resolved configuration and actual selected device are saved in
`run_configuration.json`. Training reports, plots, test metrics and prediction
CSVs use the shared formats. Cluster artifacts include per-row membership,
diameter, beta, grouping counts, warm-up histories, freeze reason, and raw and
normalized pre-projection distances.

- `best`: highest sample-weighted validation accuracy.
- `opt`: highest equal-task-weight validation macro accuracy.
- `epoch`: final training checkpoint.

Test all three for descriptive reporting, and compare methods using one
consistent validation-based checkpoint policy. Do not choose a checkpoint by
its test score. Model checkpoints contain weights; exported cluster JSON is
for analysis and is not automatically restored for training resume. The final
model removes unused matrix-clustering buffers, so old experiment checkpoints
are not a promised strict-loading interface; use checkpoints from this runner.

## Verification

```bash
# From final_architecture/:
python -m unittest discover -s tests -q

# From the repository root:
python -m unittest discover -s improvements/clustering/final_architecture/tests -q
```

Tests cover all 15 supported subsets, identical but separate candidate
initialization, deterministic complete linkage, threshold boundaries, cluster
projection and gradients, beta stability and forced freeze, path/CLI behavior,
and short local training/checkpoint evaluation through the freeze boundary.
The runner test uses supplied in-memory data with external tracking disabled.

During extraction into this folder, controlled CPU checks against the original
complete-linkage implementation matched losses, every learned parameter, frozen groups,
and beta exactly through three training epochs and the freeze/projection step
for one, two, three, and four tasks. These parity checks included dropout and
automatic layer pooling. This establishes migration equivalence under those
conditions, not a guarantee of bit-identical full GPU experiments.
