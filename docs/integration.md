# From research to serving

[OpenRec Experiments](../README.md)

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

## Moving a strategy into production

Experiment encoder support is broader than the production training pipeline.
`rec-algorithm` exposes `training_models` separately from catalog capabilities;
session, interaction and logged candidate-context features require their own
production materializers before cluster release. Sparse retrieval and
`CandidateRankingFeatureBuilder` experiments do not automatically install a
trained candidate reranker into rank-engine. See the distribution's
[feature and model lifecycle](https://github.com/open-rec/openrec/blob/master/docs/architecture.md#feature-and-model-lifecycle) for production rollout boundaries.
The [common-feature result audit](../results/ebnerd-small-common-features-v2.md#feature-ownership-audit)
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
