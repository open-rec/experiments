# RecSys 2026 Music-CRS

[Challenge](https://www.recsyschallenge.com/2026/) · [Official evaluator](https://github.com/nlp4musa/music-crs-evaluator) · [Recorded result](../../results/README.md#music-crs-2026)

Use the organizer's authorized `talkpl-ai` files under CC BY-NC 4.0.
Keep the original bytes under `data/raw/music_crs/` and exclude them from Git.

| Local name | Source |
| --- | --- |
| `train.parquet` | `TalkPlayData-Challenge-Dataset/data/train-00000-of-00001.parquet` |
| `test.parquet` | `TalkPlayData-Challenge-Dataset/data/test-00000-of-00001.parquet` |
| `tracks.parquet` | `TalkPlayData-Challenge-Track-Metadata/data/all_tracks-00000-of-00001.parquet` |

## Official devset

Run from `experiments/` with the evaluator at commit
`3dd7455179fe69a0396f6007c89c078824498415` checked out at
`/tmp/openrec-music-crs-evaluator`. Both configurations score 20 recommendations
per turn over 8,000 turns. Empty responses leave conversational quality
unmeasured. [Published baselines](official_baselines.csv) use this devset.

The Hot and ItemBasedI2I baseline uses the three raw files directly.

```bash
.venv/bin/python -m openrec_experiments.cli official-music \
  --config datasets/music_crs_2026/baseline.json \
  --evaluator /tmp/openrec-music-crs-evaluator \
  --output runs/music-crs-2026/baseline
```

The LightGBM study adds BM25 and Qwen3 embeddings and requires CUDA. Place
the existing `Qwen__Qwen3-Embedding-8B` cache directory under
`data/cache/music-crs-2026/` or link it there. Its [configured paths](best.json)
cover the track vectors, public dev queries and five separate training
and reranker-validation folds. Use the [clean split](../../docker/recsys2026-champion/README.md#public-devset)
when generating these inputs. Preparing the split alone does not produce embeddings.

```bash
.venv/bin/python -m openrec_experiments.cli official-music \
  --config datasets/music_crs_2026/best.json \
  --evaluator /tmp/openrec-music-crs-evaluator \
  --output runs/music-crs-2026/best
```

For a weighted combination of recall channels without LightGBM, pass
[`multi-recall.json`](multi-recall.json) to `official-music` with a fresh
output directory. It uses only the track and dev query caches.

## Local retrieval

This separate experiment predicts the next recorded track from previous music
turns. Recall@20 measures agreement with the log. It cannot establish listener
preference or be compared directly with devset nDCG.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/music_crs_2026/prepare.json \
  --output data/processed/music-crs-2026.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/music_crs_2026/retrieval.json \
  --output runs/music-crs-2026/retrieval
```
