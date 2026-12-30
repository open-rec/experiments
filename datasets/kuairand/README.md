# KuaiRand-1K

Official documentation: https://kuairand.com/
Official archive record: https://zenodo.org/records/10439422
Domestic provider mirror: use the current "Chinese site" link published on
https://kuairand.com/ rather than copying a possibly stale deep link here.
File: KuaiRand-1K.tar.gz
Provider MD5: 6b0b9c8222d67fcd4c676218edca3f1f

Use 1K, not Pure: Pure removes out-of-pool interactions and has incomplete history.
Read provider terms, download the named archive and verify MD5 before extraction.
Expected layout is data/raw/KuaiRand-1K/data/; see prepare.json for the three CSVs.
Prepared manifests additionally record each used file's SHA-256.

Prefer the provider's domestic mirror. If it is unavailable, configure
`HTTPS_PROXY` and `HTTP_PROXY` in the download shell before accessing Zenodo.
Never store proxy credentials in this repository. Always verify the provider
MD5 before extracting, regardless of which endpoint supplied the archive.

Exposure rows use user_id, video_id, time_ms, is_click, is_rand and tab. The
content projection joins `video_features_basic_1k.csv` and maps video type,
upload type, tag, and upload date to OpenRec item content fields. User features
and `video_features_statistic_1k.csv` are intentionally excluded because their
historical availability has not been established. Ordinary/random exposure
strata remain separate. Inspect tab semantics before interpreting is_click.

## Run the comparisons

From `experiments/`, prepare one input for all models. The FM baseline
and the [best recorded Transformer](../../results/README.md#kuairand-1k)
use the same video metadata. The Transformer requires CUDA and attends to
the last 50 eligible clicks. Use all three seeds to reproduce the reported
mean and sample standard deviation.

```bash
.venv/bin/python -m openrec_experiments.cli prepare \
  --config datasets/kuairand/prepare.json --output data/processed/kuairand-1k-content.parquet
.venv/bin/python -m openrec_experiments.cli run \
  --config datasets/kuairand/baseline.json --output runs/kuairand/fm-seed42
for seed in 42 43 44; do
  .venv/bin/python -m openrec_experiments.cli run \
    --config datasets/kuairand/best.json --seed "$seed" \
    --output "runs/kuairand/best-seed$seed"
done
```

For a ranking model limited to global point-in-time features, use
[`pit-global.json`](pit-global.json) with `run`. Its explicit feature list
excludes video metadata even though the shared input contains it. The
[original paper configuration](https://github.com/open-rec/experiments/blob/v0.1.0/studies/baselines/kuairand-pit-global.json)
used a separate behavior-only input. Random exposures stay out of training,
model selection and history. Report Standard and Random AUC separately.
