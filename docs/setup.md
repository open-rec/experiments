# Environment and compatibility

[OpenRec Experiments](../README.md)

## Installation

Python 3.10 or newer is required; Python 3.12 is recommended. Check out this
repository next to the other OpenRec repositories. Run the commands from the `experiments` directory.

```text
openrec/
├── experiments/
├── openrec/         # for the distribution compatibility check
└── rec-algorithm/
```

```bash
python -m venv .venv
.venv/bin/python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ -e '.[test]'
.venv/bin/python -m pytest -q
```

Local installation commands use the Aliyun mirror; GitHub Actions uses default
PyPI access. The runner explicitly loads the
`rec-algorithm` source tree specified by each experiment configuration, verifies
the actual import path, and records repository commits, working-tree status, a
diff digest, and environment versions. Versions used in the current workspace
are listed in `requirements-tested.txt`; this file is not a complete
cross-platform lock file.

### CI installation

The [compatibility lock](../openrec_experiments/compatibility.json) pins the distribution commit and algorithm revision. Read `release/openrec.json` at that distribution commit to reproduce the full environment.
CI checks both pinned commits, the catalog and the bootstrap build. Experiment manifests
record the actual algorithm checkout alongside this target. A modified checkout or
a different commit sets `matches_target` to false. Historical reports keep their own
revisions, datasets and protocols.

With the OpenRec checkout alongside this repository, verify the target locally with
`python -m openrec_experiments.compatibility ../openrec`. Before publishing a distribution,
create its local tag and append `--update vX.Y.Z` to regenerate the lock. Review the changes
and run the suite with the matching algorithm checkout before publishing new results.
Keep dataset-specific research here. When porting an algorithm, compare both its final
recommendations and serving cost in the distribution on the same held-out cohort.

CI follows the rank-engine installation pattern: cache pip downloads, install
recorded dependencies before the editable project, and upgrade pip first. The
cache key includes `pyproject.toml` and `requirements-tested.txt`; the latter
keeps major dependency versions stable without changing the experiment runtime
to CPU-only PyTorch. CI uses pip's default PyPI index rather than the Aliyun
mirror. `requirements-tested.txt` contains versions only; local installations
can select Aliyun with `--index-url` as shown above.

Installation steps have separate names, verbose project-install output, bounded
network retries and disabled pip version checks. Superseded runs are cancelled.
These changes reduce repeat downloads and make stalled installation phases easier
to identify; cold-cache timing and mirror connectivity must be verified on the
GitHub runner, not inferred from local tests.

Use the Aliyun mirror explicitly when installing an individual package as well:

```bash
.venv/bin/python -m pip install \
  --index-url https://mirrors.aliyun.com/pypi/simple/ <package>
```
