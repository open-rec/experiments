# EB-NeRD small · complete in-view ranking

Use the [exposure-only study](ebnerd-exposures.json) to compare objectives
without relying on article metadata. A second [metadata study](ebnerd-no-position.json)
tests how much signal could be added if trustworthy publication-time snapshots
are available. This public validation week cannot establish hidden-test leaderboard
performance. It also cannot measure retrieval from an open catalog.

| Inputs | Objective | Macro AUC | MRR | NDCG@5 | NDCG@10 |
|---|---|---:|---:|---:|---:|
| Exposure history and request, 54 columns | Binary | 0.769423 | 0.544010 | 0.616573 | 0.648225 |
| Same | LambdaRank | 0.774604 | 0.551658 | 0.624002 | 0.654002 |
| With article metadata and affinities, 172 columns | Binary | 0.788676 | 0.574873 | 0.643505 | 0.671007 |
| Same | LambdaRank | 0.790908 | 0.578749 | 0.647096 | 0.673817 |

Each cell averages three independent fits with seeds 42, 43 and 44. Each impression
has equal weight. The mean LambdaRank gain on NDCG@10 is 0.00578 with the smaller
input set and 0.00281 with the larger one. Their paired 95% intervals are
[0.00525, 0.00632] and [0.00232, 0.00329]. We averaged within each impression
over seeds, then resampled users 1,000 times with seed 42, preserving all of a
user's impressions. The intervals describe this week's users only.

## What was available

* Train on 1,508,160 rows starting May 18 at 07:00 UTC. The local development
  split begins May 22 at 07:00 and has 1,077,587 rows. Use all 244,647 public
  validation impressions from May 25 to June 1 at 07:00 for the final check.
  This covers 15,342 users and 2,928,942 candidates. The raw 246,289 clicks
  give 245,622 distinct positive impression–article labels.
* Freeze label-derived event aggregates at the training boundary with a one-hour
  feedback delay and daily updates. Exposure counters see strictly earlier
  impressions. The same user cannot see another exposure at the same timestamp.
  The smaller model uses event counts, click rates, request attributes, session
  repetition and exposure counts. Neither model consumes dwell, scroll, logged
  display position or normalized display position as features.
* Adding position and position divided by candidate count back to LambdaRank at
  seed 42 changed NDCG@10 by +0.00023 and −0.00030 respectively for the two
  input sets. Both intervals span zero. The logged order is unavailable for
  new lists and remains excluded. Raw order is restored only for score ties.
* The larger study uses the supplied article snapshot and weekly fixed histories.
  Their latest history timestamps precede each corresponding week. Across all
  splits 702 candidate rows have publication times later than the impression,
  and text may have been revised. Treat this arm as diagnostic. The smaller
  model excludes article fields and fixed histories altogether.

## Reproduction

Start in the experiments checkout with the raw files and a sibling rec-algorithm
checkout. Keep prediction files private. Use a new output directory for every fit.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/ebnerd/prepare.json --output data/processed/ebnerd-small-context-v2.parquet
for study in ebnerd-exposures ebnerd-no-position; do
  for seed in 42 43 44; do
    for objective in binary lambdarank; do
      .venv/bin/python -m openrec_experiments.cli run --config "studies/baselines/$study.json" \
        --seed "$seed" --ranking-objective "$objective" --output "runs/$study/$objective-$seed"
    done
    .venv/bin/python -m openrec_experiments.datasets.ebnerd.official \
      --behaviors data/raw/ebnerd_small/validation/behaviors.parquet \
      --predictions "runs/$study/lambdarank-$seed/predictions.parquet" \
      --reference "runs/$study/binary-$seed/predictions.parquet"
  done
done
```

The runs here reused the same materialized feature matrix for all fits, including
column selection for the smaller model. Each fit used 120 trees without early
stopping. The audit rejects missing, duplicate, mislabeled or extra candidates.
The generic runner resolves ties by sample ID. For this report the audit uses
the organizer's NumPy ordering, half credit for AUC ties and the average reciprocal
rank of all positives. We checked all 244,647 groups of each seed-42 LambdaRank
model against the [organizer's metric code](https://github.com/jppol-ai/ebnerd-benchmark/tree/5164e2ce7c92b99cbcb853d5f804cc95f0232b2f/src/ebrec/evaluation/metrics)
with absolute tolerance 1e-12. Both passed.
