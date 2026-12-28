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

Reviewable summaries from completed real-data runs are published under
[results](../results/README.md). Each summary states its protocol and maturity;
preliminary local results are kept separate from official leaderboard claims.
The feature-engineering path that raises the causal EB-NeRD LightGBM baseline
from 0.680 to 0.822 impression-macro AUC is documented in
[EB-NeRD ranking optimization](../docs/EBNERD_OPTIMIZATION.md).

## Exporting result tables

Use options such as `run --model lr --seed 43` to override the model and seed.
The effective values are still recorded in the run manifest.

```bash
.venv/bin/python -m openrec_experiments.cli report \
  --runs runs/ebnerd/fm-seed42 runs/kuairand/fm-seed42 \
  --output artifacts/baselines.csv
```

The report command verifies artifact digests before export. Every run occupies
one row and retains its protocol and dataset identity. Results from different
datasets or incompatible evaluation protocols are never averaged into a single
score automatically.
