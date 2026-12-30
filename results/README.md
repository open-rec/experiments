# Best recorded OpenRec results

Each CSV covers the highest-scoring OpenRec configuration for the listed
evaluation, including all recorded seeds or tasks. These historical local
evaluations do not establish a public leaderboard rank or online uplift.
Keep intermediate reports under `runs/`. Follow the
[publication steps](../docs/results.md#publishing-a-result) when replacing a result.

| Dataset | Configuration | Evaluation | Primary result | Details |
| --- | --- | --- | --- | --- |
| [EB-NeRD small](#eb-nerd-small) | LightGBM LambdaRank with past engagement | Public validation week | Impression-macro AUC **0.822243** | [Metrics](ebnerd-small.csv) |
| [KuaiRand-1K](#kuairand-1k) | History Transformer with video metadata | Temporal holdout, three seeds | Standard AUC **0.75846**, Random AUC **0.68197** | [Seeds](kuairand-1k.csv) |
| [Synerise 2025](#synerise-2025) | OpenRec v2 with organizer features | Official local split | Six-task sum **4.4947** | [Tasks](synerise-2025.csv) |
| [Music-CRS 2026](#music-crs-2026) | LightGBM LambdaRank with BM25 and Qwen3 embeddings | Official public devset | nDCG@20 **0.19091** | [Metrics](music-crs-2026.csv) |

## EB-NeRD small

The [stage 14 study](../datasets/ebnerd/best.json)
ranked 2,928,942 displayed candidates in 244,647 impressions from May 25 to
June 1, 2023. Both boundaries are at 07:00 UTC. The historical peak used seed
42, 500 trees and 197 encoded inputs. The [optimization history](../docs/EBNERD_OPTIMIZATION.md)
explains the five inputs later removed from the active implementation.

The [current runner](../datasets/ebnerd/README.md) also excludes the logged
display position and position ratio used by the historical model. These
inputs are unavailable for new lists. Expect a different feature matrix
when rerunning the study.

Run directory `runs/ebnerd-stage14-past-engagement-lightgbm-seed42/`.

## KuaiRand-1K

The [Transformer](../datasets/kuairand/best.json) attends to
the last 50 eligible clicks using video type, upload type and tags. Evaluation
freezes feedback at the training cutoff with a one-hour delay. Random-policy
events are excluded from training, validation and history.

Across seeds 42, 43 and 44, Standard AUC was 0.75846 ± 0.00123 on 6,654,709
exposures and Random AUC was 0.68197 ± 0.00313 on 43,028 exposures. Values
after ± are sample standard deviations. Random-policy LogLoss varied
across seeds, so probabilities need calibration. The
[paper's global-feature study](https://github.com/open-rec/experiments/blob/v0.1.0/results/kuairand-1k-pit-global-v1.md)
used a different feature set.

Run directories `runs/kuairand/transformer-content-seed{42,43,44}/`.

## Synerise 2025

The [v2 profile](../datasets/synerise_2025/best.json)
appends 71 OpenRec features to the organizer's 320 dimensions for 1,000,000
clients. The official evaluator at `e91c1a62f84611151a399ce157e6031a4a73618f`
kept the best validation score over three epochs for each task. The total
covers this single local run. The final leaderboard uses hidden target windows.

Run directory `runs/synerise-2025/official-local-comparison-v2/`.

## Music-CRS 2026

The [sparse recall study](../datasets/music_crs_2026/best.json)
used 40,000 training requests, 12,000 validation requests and 300 candidates
per dev turn. The official evaluator at `3dd7455179fe69a0396f6007c89c078824498415`
scored 20 recommendations per turn across 1,000 sessions and 8,000 turns.
Empty responses leave conversation quality unmeasured.

For context, the [external Hallucinated recipe](../docker/recsys2026-champion/README.md#public-devset)
retrained on 15,199 disjoint train sessions achieved **0.32371** nDCG@20
with XGBoost on this same devset. Blind-B uses private labels.

Run directory `runs/music-crs-2026-openrec-lightgbm-sparse-v1/`.
