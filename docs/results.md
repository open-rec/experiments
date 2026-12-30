# Report results

[OpenRec Experiments](../README.md)

## Scope and research rules

The full protocol is defined in
[protocols/baseline-v1.md](../protocols/baseline-v1.md). The current implementation
is an in-memory reference runner with optional CUDA training. It calls the
production feature aggregation logic for each time bucket; it is not an
incremental feature engine or a large-scale training implementation.

Confirm the memory budget before running the full KuaiRand-1K dataset. Evaluation
feedback is frozen by default. Delayed replay represents an assumed feedback
visibility policy over public logs and must not be interpreted as an online CTR
measurement or as a simulation of user response.

Small synthetic datasets in the test suite validate pipeline behavior only;
they are not research results. Real-data acquisition, official scorer parity,
strong external baselines, statistical inference, and serving replay remain on
the [research plan](../docs/RESEARCH_PLAN.md). A SOTA claim requires evidence under
the same protocol against strong baselines on an untouched test set.

## Running a trial

Keep `datasets/<dataset>/` for documented inputs, stable configurations and
organizer references. Put trial configurations, ablations, checkpoints,
predictions, logs and comparison tables in `runs/`. Git ignores this directory.
Shared prepared inputs and embeddings stay under `data/processed/`.

From `experiments/`, use a CLI override or copy a preset into `runs/` before
editing it. A run records its effective configuration. The default output
for a checked-in preset is `runs/<dataset-id>/<preset>-<UTC timestamp>/`.
For an explicit destination, use a fresh path below `runs/`.

```bash
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/ebnerd/baseline.json --model lr --seed 43
```

## Exporting result tables

After running the two [ranking baselines](baselines.md) with their documented
output paths, export a local CSV. Omit `--output` for a timestamped file
under `runs/reports/`.

```bash
.venv/bin/python -m openrec_experiments.cli report \
  --runs runs/ebnerd/fm-seed42 runs/kuairand/fm-seed42 \
  --output runs/reports/baselines.csv
```

The report command verifies artifact digests before export. Every run occupies
one row and retains its protocol and dataset identity. Results from different
datasets or incompatible evaluation protocols are never averaged into a single
score automatically.

## Publishing a result

Runs and exports never update the published files automatically. Compare
the primary metric under the same split, candidate population, feedback
cutoff and evaluator. Check the full seed series or task breakdown and
verify the run manifest before publishing an improvement.

Update the dataset's `best.json`, its existing CSV and the
[results index](../results/README.md) together. Keep one selected OpenRec
configuration per dataset. Record any changes that affect reproducibility,
as in the [EB-NeRD study](EBNERD_OPTIMIZATION.md). Leave exploratory runs in
`runs/` and use Git history for earlier published results.
