# Prepare data and run baselines

[OpenRec Experiments](../README.md)

## Data preparation

Review each provider's terms and obtain the files from its official entry point.
Download instructions and expected file layouts are documented under
[datasets/ebnerd](../datasets/ebnerd/README.md) and
[datasets/kuairand](../datasets/kuairand/README.md). Datasets are not included in
this repository or in the OpenRec distribution.

Access overseas data hosts through caller-provided `HTTPS_PROXY` and
`HTTP_PROXY` settings. Download scripts must not contain personal proxy
addresses. Prefer a provider's domestic mirror when one is available, and
always verify the provider's published digest.

Run all commands from the repository root. Relative paths in configuration
files are resolved from the current working directory.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/ebnerd/prepare.json --output data/processed/ebnerd-small-content.parquet
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/kuairand/prepare.json --output data/processed/kuairand-1k-content.parquet
```

The adapters preserve observed exposure labels and candidate identities; they
do not fabricate negative exposures. Each prepared dataset receives a companion
manifest containing source-file SHA-256 digests, row counts, the observed time
range, and the output digest. Preparation fails if the output already exists,
which prevents accidental replacement of experiment inputs.

## Baseline experiments

For EB-NeRD see the [complete in-view audit](../results/ebnerd-inview.md).
It pairs Binary and LambdaRank across three seeds, checks raw candidate and
label identity, and reports a separate result without article metadata.

The two newer datasets have a separate positive-only local retrieval protocol.
See [Synerise 2025](../datasets/synerise_2025/README.md) and
[Music-CRS 2026](../datasets/music_crs_2026/README.md) for acquisition, commands,
and the limits of comparison with each official challenge. Their runner uses
OpenRec's `Hot` and `ItemBasedI2I` recall implementations, with train-only
models and observed prior events as triggers. It reports full train-catalog
Recall@20 and MRR@20; no unobserved item is labeled a negative exposure.

```bash
.venv/bin/python -m openrec_experiments.cli run \
  --config studies/baselines/ebnerd.json --output runs/ebnerd/fm-seed42
.venv/bin/python -m openrec_experiments.cli run \
  --config studies/baselines/kuairand.json --output runs/kuairand/fm-seed42
```

The `model` setting accepts `popularity`, `lr`, `fm`, `lightgbm`, or `transformer`. The popularity
baseline is a smoothed item click-rate estimate fitted on the training split.
`studies/baselines/ebnerd-content.json` enables OpenRec's cold-start content
features (hashed title/topic/subcategory and point-in-time content age) while
keeping the baseline split, labels and optimizer fixed for a controlled
ablation. Run it with both `--model lr` and `--model fm` to reproduce the full
behavior/content model matrix.
`studies/baselines/ebnerd-semantic.json` replaces the title hash with frozen
multilingual E5 title vectors for LR/FM. `studies/baselines/ebnerd-transformer.json`
uses those vectors for both candidates and the official click history, applies
candidate-aware Transformer attention, and fuses OpenRec's existing global
features. Generate the ignored embedding artifact with:

```bash
HF_ENDPOINT=https://hf-mirror.com .venv/bin/python -m openrec_experiments.cli \
  embed-titles --articles data/raw/ebnerd_small/articles.parquet \
  --output data/processed/ebnerd-small-title-e5.parquet
```
`studies/baselines/kuairand-content.json` provides the equivalent controlled
ablation using static basic video metadata. It deliberately excludes aggregate
video statistics and static user snapshots. KuaiRand has no suitable text field
for a semantic-language ablation. `studies/baselines/kuairand-transformer.json`
therefore represents items with OpenRec's structured video type, upload type,
and tag features, and attends to the last 50 eligible clicks. Random-policy
clicks never enter history, and frozen evaluation exposes no post-training
feedback.
Formal baseline runs use seeds 42, 43, and 44, a separate output directory for
every run, and a preserved copy of the effective configuration.

The earlier body-embedding and large-to-small body-embedding runs remain in the
results directory as historical evidence, but their active study configurations
and embedding command have been removed. EB-NeRD body coverage and measured
gain did not justify carrying that feature into the production roadmap.

The dates in the sample configurations define a local temporal holdout and must
be checked against the acquired dataset version before the first real-data run.
For EB-NeRD, the official validation data acts as the local test split and the
tail of the official training data acts as local validation. These local scores
must not be compared directly with the official hidden-test leaderboard.

LR and FM use OpenRec historical event counts, click rates, and scene features;
EB-NeRD additionally uses article category. They do not consume future
popularity aggregates, post-impression outcomes, static user-statistic
snapshots, or candidate position. Normalization statistics and categorical
vocabularies are fitted only on training samples. The selected epoch minimizes
validation LogLoss.

Every run produces:

- `manifest.json`: configuration, data and code versions, environment, split
  sizes, run status, and artifact digests.
- `metrics.json`: validation and test metrics, with KuaiRand results stratified
  by exposure policy and interface.
- `predictions.parquet`: validation and test predictions with sample and group
  identities.
- `learning_curve.json`: validation results for every epoch.
- `environment.txt`: the effective Python dependency environment.
- An LR/FM/Transformer checkpoint and fitted `FeatureSpace`, or popularity
  parameters.
