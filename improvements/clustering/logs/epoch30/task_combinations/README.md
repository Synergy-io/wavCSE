# Task combination runs (30 epochs)

## Consolidated results including IC

`task_combinations_30_epoch_analysis.json` and
`task_combinations_30_epoch_results.csv` contain the 15 main combinations:
six pairs using distance gate 0.30/0.50, one four-task run, four triples,
and four singles. Gated pairs appear first in the CSV. Each run has separate
`best`, `opt`, and `epoch` checkpoint rows (45 rows in total). IC accuracy
has explicit validation and test columns. Three/four-task runs retain the
closest-pair confidence method; they do not use hierarchical clustering.

`task_combinations_alternative_pair_gates_30_epoch_analysis.json` and
`task_combinations_alternative_pair_gates_30_epoch_results.csv` preserve the
six earlier KS/SI/ER pairwise comparisons: three with gate 0.05/0.20 and three
with full sharing (18 checkpoint rows). These are additional runs, not new
unique task combinations. Together the files cover 21 completed runs:
one four-task, four triples, twelve pairs, and four singles.

Regenerate with `.venv/bin/python improvements/clustering/analysis/summarize_task_combinations.py`
from the repository root. The script follows all five launcher logs, resolves
relocated console logs, reads their recorded result directories, and verifies
test accuracies and sample counts against prediction exports. It also checks
sharing counts and that every result directory is represented exactly once.
Validation checkpoint epochs are inferred from rounded histories and can be
ambiguous at ties; final validation summaries retain their recorded precision.

Use a consistent checkpoint-selection policy: `best` is selected by weighted
validation accuracy; `opt` is selected by validation task macro accuracy.
Compare task-specific accuracy across task sets; macro accuracies over
different task sets are not directly comparable. These are seed-42 results,
not evidence of reliability across seeds.

## Original KS/SI/ER launcher

Run `bash configs/task_combinations/run_task_combinations_30ep.sh 0` from
`improvements/clustering`, or launch it with `nohup` and `disown`.
The script runs `ks_si_er` first, then `ks_si`, `si_er`, `ks_er`, `ks`, `si`,
and `er` sequentially on the selected GPU. Console logs are named by task and
start time under `improvements/clustering/logs/`. The application logger also
writes its timestamped files directly there.
Training metrics, predictions, and cluster summaries are under
`logs/epoch30/task_combinations/results/<task_type>/<timestamp>/`; checkpoints
are under `checkpoints_ncmtl_task_combinations_30ep/<task_type>/<timestamp>/`.

The three-task soft sharing rule compares the three candidate pairs. A two-task
run has one pair; after adaptive warm-up, each row is gated by its pair distance
divided by the sum of the two row norms. A distance at or below 0.05 shares
fully, at or above 0.20 remains independent, and between them shares partially.
A single-task run has no clustering or sharing; its candidate layer remains.
These runs use seed 42 and all 25 WavLM Large embedding rows.
