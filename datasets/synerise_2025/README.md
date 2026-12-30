# RecSys 2025 Synerise

[Data and terms](https://recsys.synerise.com/data-set) · [Official evaluator](https://github.com/Synerise/recsys2025) · [Recorded result](../../results/README.md#synerise-2025)

Run from `experiments/`. Keep the CC BY-NC 4.0 data under `data/raw/synerise_2025/`
and exclude it from Git.

## Official local profiles

Extract `challenge_dataset.tar.gz` under `data/raw/synerise_2025/challenge/`.
Keep `input/`, `target/` and `product_properties.parquet`. Check out evaluator
commit `e91c1a62f84611151a399ce157e6031a4a73618f` at
`/tmp/openrec-synerise-recsys2025` and install the optional training dependencies.

```bash
.venv/bin/python -m pip install -e '.[synerise-official]'
.venv/bin/python -m openrec_experiments.cli official-synerise-profiles \
  --config datasets/synerise_2025/baseline.json \
  --output runs/synerise-2025/official-profiles-v1
```

The baseline builds OpenRec purchase and cart features. Its dimension
depends on the algorithm revision. Check `manifest.json` after generation.
The v2 profile adds conversion, category and price features to the organizer's
320 dimensions. Generate the organizer profiles and align the rows to the
official client order before running `best.json`. Reuse the aligned
directory if it already exists for this split.

```bash
PYTHONPATH=/tmp/openrec-synerise-recsys2025 .venv/bin/python \
  -m baseline.aggregated_features_baseline.create_embeddings \
  --data-dir data/raw/synerise_2025/challenge \
  --embeddings-dir runs/synerise-2025/official-baseline-profiles-v1
.venv/bin/python -m openrec_experiments.datasets.synerise_2025.align \
  --baseline-profiles runs/synerise-2025/official-baseline-profiles-v1 \
  --relevant-clients data/raw/synerise_2025/challenge/input/relevant_clients.npy \
  --output runs/synerise-2025/official-baseline-aligned-v1
.venv/bin/python -m openrec_experiments.cli official-synerise-profiles \
  --config datasets/synerise_2025/best.json \
  --output runs/synerise-2025/official-profiles-v2
```

Validate and score both OpenRec versions and the organizer profiles with the
same six tasks. The wrapper indexes labels and checks them against the
official calculator. The organizer controls splits, models, epochs and metrics.

```bash
for profile in official-profiles-v1 official-profiles-v2 official-baseline-aligned-v1; do
  PYTHONPATH=/tmp/openrec-synerise-recsys2025 .venv/bin/python -m validator.run \
    --data-dir data/raw/synerise_2025/challenge \
    --embeddings-dir "runs/synerise-2025/$profile"
  .venv/bin/python -m openrec_experiments.datasets.synerise_2025.train \
    --evaluator /tmp/openrec-synerise-recsys2025 \
    --data-dir data/raw/synerise_2025/challenge \
    --embeddings-dir "runs/synerise-2025/$profile" \
    --tasks churn propensity_category propensity_sku conversion propensity_new_sku propensity_price \
    --log-name "$profile" --num-workers 0 --accelerator cpu --devices auto \
    --score-dir "runs/synerise-2025/$profile-scores" --hidden-logging-mode
done
.venv/bin/python -m openrec_experiments.datasets.synerise_2025.compare \
  --openrec-scores runs/synerise-2025/official-profiles-v2-scores/scores.json \
  --baseline-scores runs/synerise-2025/official-baseline-aligned-v1-scores/scores.json \
  --openrec-profiles runs/synerise-2025/official-profiles-v2 \
  --baseline-profiles runs/synerise-2025/official-baseline-aligned-v1 \
  --evaluator /tmp/openrec-synerise-recsys2025 \
  --output runs/synerise-2025/profile-comparison
```

The [published baseline](official_baselines.csv) uses the
[final leaderboard's](https://recsys.synerise.com/results/final-leaderboard)
hidden target windows. Local scores cannot establish a leaderboard rank.

## Local retrieval

Extract `product_buy.parquet` from `synerise_dataset.tar.gz` to
`data/raw/synerise_2025/product_buy.parquet`. The separate purchase study
predicts new-to-recent SKUs using only strictly earlier purchases. Events
within the same second stay hidden from each other. Item co-occurrence cost
grows quadratically with each client's history, so check memory first.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/synerise_2025/prepare.json \
  --output data/processed/synerise-2025-v2.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/synerise_2025/retrieval.json \
  --output runs/synerise-2025/retrieval
```
