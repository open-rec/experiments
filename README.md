# OpenRec Experiments

Reproduce offline recommendation experiments on **EB-NeRD**, **KuaiRand-1K**,
**RecSys 2025 Synerise** and **RecSys 2026 Music-CRS**. Compare baselines and study
how feature freshness and training-serving consistency affect quality and cost.

[OpenRec quick start](https://github.com/open-rec/openrec#quick-start) · [Install](#installation) · [Run baselines](#baseline-experiments) · [Share results](https://github.com/open-rec/openrec/discussions/categories/show-and-tell) · [Ask a question](https://github.com/open-rec/openrec/discussions/categories/q-a)

Music-CRS recommendation metrics use the official development set. Synerise user
profiles were compared with the organizer's example baseline in its local six-task
pipeline. Both results are local evaluations and have no official leaderboard ranking.

The experiments reuse feature aggregation, `FeatureSpace`, LR and FM from
[rec-algorithm](https://github.com/open-rec/rec-algorithm). Checkpoints use OpenRec model
formats and remain offline unless you deploy them explicitly.

## Code layout

`openrec_experiments/data.py`, `evaluation.py`, `retrieval.py`, and `runner.py`
own shared schemas, metrics, recall, and training workflows. Dataset adapters
live under `openrec_experiments/datasets/`:

| Dataset | Owned code |
| --- | --- |
| `ebnerd/` | Impression projection, ranking metrics, article/history features, title embeddings |
| `kuairand/` | Exposure projection and policy/scene metrics |
| `music_crs_2026/` | Session projection, split, and official devset evaluation |
| `synerise_2025/` | Purchase projection, split, and official profile training/comparison |

The CLI commands and configuration files keep their existing names. Historical
results remain tied to the source revision and digests recorded in their run
manifests; a refactor does not change those recorded measurements.

## Installation

Python 3.10 or newer is required; Python 3.12 is recommended. Check out this
repository next to the other OpenRec repositories:

```text
openrec/
├── experiments/
└── rec-algorithm/
```

```bash
python -m venv .venv
.venv/bin/python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ -e '.[test]'
.venv/bin/python -m pytest -q
```

Local installation commands use the Aliyun mirror; GitHub Actions uses default
PyPI access. The runner explicitly loads the
`rec-algorithm` source tree specified by each experiment configuration, verifies
the actual import path, and records repository commits, working-tree status, a
diff digest, and environment versions. Versions used in the current workspace
are listed in `requirements-tested.txt`; this file is not a complete
cross-platform lock file.

### CI installation

The [compatibility lock](openrec_experiments/compatibility.json) targets
[OpenRec v0.2.4](https://github.com/open-rec/openrec/blob/v0.2.4/release/openrec.json).
CI checks both pinned commits, the catalog and the bootstrap build. Experiment manifests
record the actual algorithm checkout alongside this target. A modified checkout or
a different commit sets `matches_target` to false. Historical reports keep their own
revisions, datasets and protocols.

With the OpenRec checkout alongside this repository, verify the target locally with
`python -m openrec_experiments.compatibility ../openrec`. After a distribution release,
fetch its tag and append `--update vX.Y.Z` to regenerate the lock. Review the changes
and run the suite with the matching algorithm checkout before publishing new results.
Keep dataset-specific research here. When porting an algorithm, compare both its final
recommendations and serving cost in the distribution on the same held-out cohort.

CI follows the rank-engine installation pattern: cache pip downloads, install
recorded dependencies before the editable project, and upgrade pip first. The
cache key includes `pyproject.toml` and `requirements-tested.txt`; the latter
keeps major dependency versions stable without changing the experiment runtime
to CPU-only PyTorch. CI uses pip's default PyPI index rather than the Aliyun
mirror. `requirements-tested.txt` contains versions only; local installations
can select Aliyun with `--index-url` as shown above.

Installation steps have separate names, verbose project-install output, bounded
network retries and disabled pip version checks. Superseded runs are cancelled.
These changes reduce repeat downloads and make stalled installation phases easier
to identify; cold-cache timing and mirror connectivity must be verified on the
GitHub runner, not inferred from local tests.

Use the Aliyun mirror explicitly when installing an individual package as well:

```bash
.venv/bin/python -m pip install \
  --index-url https://mirrors.aliyun.com/pypi/simple/ <package>
```

## Data preparation

Review each provider's terms and obtain the files from its official entry point.
Download instructions and expected file layouts are documented under
[datasets/ebnerd](datasets/ebnerd/README.md) and
[datasets/kuairand](datasets/kuairand/README.md). Datasets are not included in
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

For EB-NeRD see the [complete in-view audit](results/ebnerd-inview.md).
It pairs Binary and LambdaRank across three seeds, checks raw candidate and
label identity, and reports a separate result without article metadata.

The two newer datasets have a separate positive-only local retrieval protocol.
See [Synerise 2025](datasets/synerise_2025/README.md) and
[Music-CRS 2026](datasets/music_crs_2026/README.md) for acquisition, commands,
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

## Scope and research rules

The full protocol is defined in
[protocols/baseline-v1.md](protocols/baseline-v1.md). The current implementation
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
the [research plan](docs/RESEARCH_PLAN.md). A SOTA claim requires evidence under
the same protocol against strong baselines on an untouched test set.

Reviewable summaries from completed real-data runs are published under
[results](results/README.md). Each summary states its protocol and maturity;
preliminary local results are kept separate from official leaderboard claims.
The feature-engineering path that raises the causal EB-NeRD LightGBM baseline
from 0.680 to 0.822 impression-macro AUC is documented in
[EB-NeRD ranking optimization](docs/EBNERD_OPTIMIZATION.md).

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


Experiment encoder support is broader than the production training pipeline.
`rec-algorithm` exposes `training_models` separately from catalog capabilities;
session, interaction and logged candidate-context features require their own
production materializers before cluster release. Sparse retrieval and
`CandidateRankingFeatureBuilder` experiments do not automatically install a
trained candidate reranker into rank-engine. See the distribution's
[feature and model lifecycle](../openrec/docs/architecture.md#feature-and-model-lifecycle) for production rollout boundaries.
The [common-feature result audit](results/ebnerd-small-common-features-v2.md#feature-ownership-audit)
separately identifies the experimental features that still lack online materialization.

## Algorithm-specific query recall names

The Music CRS strategy and active configuration keys now use `query_qwen_emb`
(`query_qwen_emb_recall`, `_dir`, `_device`, `_candidates`, and feature weight
`query_qwen_emb`). It uses frozen `Qwen/Qwen3-Embedding-8B`, last-token pooling,
L2 normalization and 4096-dimensional query/catalog vectors. The OpenRec adapter is
`algorithm.recall.query_qwen_emb.QueryQwenEmbeddingRecall`; generic history and sequence
retrieval retains the generic `QueryEmbeddingRecall` and does not imply Qwen encoding.

Upstream cache filenames (`query_embeddings.npy`, `query_meta.parquet`), published result
reports and baseline config filenames retain their historical names for reproducibility.
Migrate custom configuration keys and regenerate rank features/models when changing the
channel name; existing recorded metrics are not results of a rerun under the new names.
