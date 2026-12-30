# Prepare data and run experiments

[OpenRec Experiments](../README.md) · [Environment](setup.md) · [Results](../results/README.md)

Run commands from `experiments/`. Each dataset directory contains the input
layout, runnable configurations and its own instructions. Obtain the data
under the provider's terms. Keep raw files, credentials and generated
artifacts out of Git.

For a trial, omit `--output` on `run`, `official-music` or
`official-synerise-profiles` to get a fresh timestamped directory under
`runs/`. The runner prints the path to stderr. Use the explicit paths in
the guides when a later command needs a known input directory.

| Dataset | `baseline.json` | `best.json` | Command for both |
|---|---|---|---|
| [EB-NeRD](../datasets/ebnerd/README.md) | FM with behavior and category | LightGBM LambdaRank with past engagement | `run` |
| [KuaiRand-1K](../datasets/kuairand/README.md) | FM with video metadata | History Transformer | `run` |
| [Synerise 2025](../datasets/synerise_2025/README.md) | OpenRec profile v1 | Expanded profile v2 with organizer features | `official-synerise-profiles` |
| [Music-CRS 2026](../datasets/music_crs_2026/README.md) | Hot and ItemBasedI2I | Sparse and dense recall with LightGBM | `official-music` |

## Choose a protocol

For EB-NeRD and KuaiRand, `prepare.json` creates the shared input for the
baseline and best configuration. The runner checks the prepared file against
its manifest. Use a new output directory for each run. Keep the original
temporal split and feedback cutoff when comparing models. For repeated fits
use `--seed 42`, `--seed 43` and `--seed 44`.

For Synerise and Music-CRS, the official tasks use the organizer's inputs
directly. Each dataset also provides `prepare.json` and `retrieval.json` for
a separate, positive-only recall experiment. This measures Recall@20 and
MRR@20 on recorded purchases or music turns. Keep those scores separate
from profile evaluation and public devset nDCG.

## Inspect a run

Ranking runs save the effective configuration, input digests, source versions,
split sizes and artifact hashes in `manifest.json`. Use `metrics.json` for
validation and test metrics and `predictions.parquet` for per-example scores.
KuaiRand reports exposure policies and scenes separately. The
[report command](results.md) verifies the digests before export.

Each `best.json` identifies the strategy behind the [best historical result](../results/README.md).
Check the dataset notes for input requirements and feature changes before
comparing a new run with that record.
