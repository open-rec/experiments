# EB-NeRD

[Official dataset and terms](https://recsys.eb.dk/) · [Benchmark](https://github.com/jppol-ai/ebnerd-benchmark) · [Recorded result](../../results/README.md#eb-nerd-small)

Obtain the labeled small dataset under the provider's terms. Put
`articles.parquet`, `train/behaviors.parquet` and `validation/behaviors.parquet`
under `data/raw/ebnerd_small/`. Keep `history.parquet` in both split
directories for the history models. The tail of training supplies local
validation. The public validation week supplies the local test set.

## Run the small split

From `experiments/`, prepare the input once and use separate output directories.
The baseline fits FM on event counts, click rates, scene and article category.
The best configuration adds history, exposure and past engagement features
and fits 500 LambdaRank trees with early stopping disabled.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/ebnerd/prepare.json --output data/processed/ebnerd-small-context-v2.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/ebnerd/baseline.json --output runs/ebnerd/fm-seed42
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/ebnerd/best.json --output runs/ebnerd/best-seed42
```

The [historical peak](../../docs/EBNERD_OPTIMIZATION.md) used 197 encoded
inputs including logged display position and position ratio. Subsequent
pruning removed five redundant inputs. The current runner also excludes
both position inputs, which are unavailable for new lists. Record the new
score and feature dimension from each run separately.

## Other protocols

- [Exposure history](exposures.json) and [article metadata](no-position.json)
  compare LambdaRank and binary classification without logged position or
  past engagement. Use `run` with `--ranking-objective lambdarank` or
  `--ranking-objective binary` on the same split.
- The [history Transformer](transformer.json) uses multilingual E5 title
  vectors and CUDA. Install the `semantic` extra and generate the vectors
  below before training. The same configuration accepts `--model fm` or
  `--model lr` to test title vectors without sequence attention.
- The [large-to-small study](large-to-small.json) samples negatives from
  large training impressions and scores complete small validation impressions.
  It needs `data/raw/ebnerd_large/train/behaviors.parquet` and
  `data/raw/ebnerd_large/articles.parquet`. Its training population differs
  from the small split.

```bash
# Optional title-vector experiment
.venv/bin/python -m openrec_experiments.cli embed-titles \
  --articles data/raw/ebnerd_small/articles.parquet \
  --output data/processed/ebnerd-small-title-e5.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/ebnerd/transformer.json --output runs/ebnerd/transformer-seed42

# Optional scale experiment
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/ebnerd/prepare-large-to-small.json --output data/processed/ebnerd-large-to-small.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/ebnerd/large-to-small.json --output runs/ebnerd/large-to-small-seed42
```
