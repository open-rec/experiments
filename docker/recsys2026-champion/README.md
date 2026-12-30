# RecSys 2026 Hallucinated

Both targets use the local `openrec/experiments-gpu:local` base image.
Run the commands from the root of `experiments/`.

| Docker target | Purpose | Workspace |
| --- | --- | --- |
| `champion` (default and Compose) | Verify the published Blind-B submission | Read-only source and separate output directory |
| `clean` | Prepare disjoint training folds and run public devset experiments | Disposable writable copy of the winner source |

## Blind-B final assembly

The [first-place Hallucinated source](https://github.com/remaplab/recsys-challenge-2026-music-crs)
is pinned to commit `3bc859dd716d0891f12311e6547d41a57b041b8e`.
Its [published Hugging Face artifact set](https://huggingface.co/datasets/NicoloLocatelli/RecSys_ACM_2026_Hallucinated)
includes the final Blind-B `src/heuristic/LAST.json` and two intermediate
outputs at revision `a187aa513434c5169aec8ecfffeda8c6b04aaf45`. The
Docker adapter fetches them through `hf-mirror.com`, checks their SHA-256 hashes,
and reruns the winner's `96_graft_turn1.py`, `98_top1_graft.py`, and
`merge_submission.py` with its committed response file. The reconstructed
submission must be byte-identical to `LAST.json`. The adapter downloads only
the three required JSON artifacts and recomputes both public diversity metrics.

| Metric | Recomputed from final artifact | [Official leaderboard](https://nlp4musa.github.io/music-crs-challenge/results.html) |
| --- | ---: | ---: |
| Catalog Diversity | 0.027490387 | 0.027490387 |
| Lexical Diversity | 0.957074025 | 0.957074025 |

Blind-B relevance labels and the official LLM judge outputs are private, so
nDCG@20, the LLM-as-a-Judge score, and the composite cannot be independently
recomputed from the published files. The leaderboard reports 0.618486308,
4.75, and 0.688949595 respectively. This adapter reproduces the winner's final
assembly from its published stage outputs. The upstream retrieval, reranker
training, and 26B language-model generation are not rerun here.

Use a checkout of the pinned winning commit.

```bash
git clone https://github.com/remaplab/recsys-challenge-2026-music-crs.git /tmp/recsys2026-hallucinated
git -C /tmp/recsys2026-hallucinated checkout 3bc859dd716d0891f12311e6547d41a57b041b8e
export RECSYS2026_WINNER_SOURCE=/tmp/recsys2026-hallucinated
export RECSYS2026_OUTPUT=$PWD/runs/recsys2026-champion
export RECSYS2026_UID=$(id -u)
export RECSYS2026_GID=$(id -g)
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p "$RECSYS2026_OUTPUT"
docker compose -f docker/recsys2026-champion/compose.yaml build
docker compose -f docker/recsys2026-champion/compose.yaml run --rm champion verify
```

The output contains `LAST.json`, the two intermediate outputs, the recreated
`prediction.json`, and `verification.json` with source and artifact hashes.
Keep the outputs under the ignored `runs/` directory.

## Public devset

Build the `clean` target for the [eight helper scripts](clean). This target
adds training dependencies and installs the scripts under `/opt/clean/`.
Use a fresh copy of the pinned source for each study. Some helpers patch
source files in place. Keep the Blind-B checkout clean for verification.

Set `RECSYS2026_CLEAN_WORKSPACE` to the absolute path of the writable copy.
Place the authorized `train-00000-of-00001.parquet` and
`test-00000-of-00001.parquet` files under
`data/talkpl-ai/TalkPlayData-Challenge-Dataset/data/` in that copy.

```bash
docker build --target clean -t openrec/recsys2026-champion-clean:local docker/recsys2026-champion
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=${RECSYS2026_CLEAN_WORKSPACE:?set RECSYS2026_CLEAN_WORKSPACE},dst=/workspace" \
  --entrypoint /opt/conda/bin/python openrec/recsys2026-champion-clean:local \
  /opt/clean/prepare_clean_split.py
```

This step writes five training folds and the official dev holdout to
`data/splitK/` and checks for overlapping sessions. Candidate generation
and reranker training are separate steps. See the
[Music-CRS result](../../results/README.md#music-crs-2026) for the evaluation scope.
