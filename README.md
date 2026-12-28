# OpenRec Experiments

Reproduce offline recommendation experiments on **EB-NeRD**, **KuaiRand-1K**,
**RecSys 2025 Synerise** and **RecSys 2026 Music-CRS**. Compare baselines and study
how feature freshness and training-serving consistency affect quality and cost.

| Dataset | Question |
|---|---|
| [EB-NeRD](datasets/ebnerd) | Which articles rank highest within an impression? |
| [KuaiRand-1K](datasets/kuairand) | How do retrieval and ranking vary by exposure policy and scene? |
| [Synerise](datasets/synerise_2025) | How well do user profiles transfer across tasks? |
| [Music-CRS](datasets/music_crs_2026) | How well do session recommendations match the development set? |

[Recorded results](results) are local evaluations. Each report retains its own dataset,
protocol and revisions. The [compatibility lock](openrec_experiments/compatibility.json)
tracks the distribution used for new experiments.

| Guide | What you can do |
|---|---|
| [Environment and compatibility](docs/setup.md) | Install the runner and verify the pinned OpenRec and algorithm revisions. |
| [Prepare data and run baselines](docs/baselines.md) | Build dataset inputs and run retrieval and ranking comparisons. |
| [Report results](docs/results.md) | Check protocol compatibility, export metrics and trace artifact digests. |
| [From research to serving](docs/integration.md) | Locate adapters, check feature availability and map query encoders. |

[Research plan](docs/RESEARCH_PLAN.md) · [EB-NeRD study](docs/EBNERD_OPTIMIZATION.md) · [Baseline protocol](protocols/baseline-v1.md)

[OpenRec quick start](https://github.com/open-rec/openrec#quick-start) · [Share results](https://github.com/open-rec/openrec/discussions/categories/show-and-tell) · [Q&A](https://github.com/open-rec/openrec/discussions/categories/q-a)
