"""Exercise the checked-in experiment inputs without requiring licensed data."""

import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

from openrec_experiments.datasets import MODULES


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"


@pytest.mark.parametrize("dataset,folder", MODULES.items())
def test_dataset_configs_share_inputs_and_protocol(dataset, folder):
    configs = {
        path.stem: json.loads(path.read_text())
        for path in (DATASETS / folder).glob("*.json")
    }
    prepare, baseline, best = (configs[key] for key in ("prepare", "baseline", "best"))
    assert prepare["dataset"] == dataset
    assert baseline["openrec_algorithm"] == best["openrec_algorithm"]
    for name, config in configs.items():
        if "dataset" in config:
            assert config["dataset"] == dataset, name
        for key, value in config.items():
            items = value if isinstance(value, list) else [value]
            assert not any(isinstance(item, str) and Path(item).is_absolute()
                           for item in items), (name, key)

    if prepare.get("task") != "implicit_retrieval_v1":
        for key in ("data", "train_start", "validation_start", "test_start", "test_end",
                    "evaluation_feedback", "feedback_delay_ms", "update_interval_ms"):
            assert baseline[key] == best[key], key
        return

    assert configs["retrieval"]["task"] == prepare["task"]
    if dataset == "music-crs-2026":
        for key in ("train_events", "test_events", "tracks"):
            assert baseline[key] == best[key] == prepare[key]
    elif dataset == "synerise-2025":
        assert baseline["challenge_data_dir"] == best["challenge_data_dir"]
        assert best["profile_version"] == 2 and best["official_base_embeddings"]


def test_documented_configs_resolve_from_their_entry_points():
    guides = [ROOT / "README.md", ROOT / "results/README.md",
              *(ROOT / "docs").glob("*.md"), *DATASETS.glob("*/README.md")]
    for guide in guides:
        text = guide.read_text()
        for path in re.findall(r"--config\s+([^\s]+\.json)", text):
            assert (ROOT / path).is_file(), (guide, path)
        for link in re.findall(r"\]\(([^)]+\.json)\)", text):
            if "://" not in link:
                assert (guide.parent / link).is_file(), (guide, link)


def test_only_documented_dataset_files_and_selected_results_are_published():
    assert {p.name for p in DATASETS.iterdir()} == set(MODULES.values())
    results = ROOT / "results"
    index = (results / "README.md").read_text()
    expected = {"README.md"}
    for dataset, folder in MODULES.items():
        directory = DATASETS / folder
        guide = (directory / "README.md").read_text()
        for path in directory.iterdir():
            if path.name != "README.md":
                assert path.suffix in {".json", ".csv"} and path.name in guide, path
        csv_name = "ebnerd-small.csv" if dataset == "ebnerd" else f"{dataset}.csv"
        expected.add(csv_name)
        assert f"]({csv_name})" in index
        assert f"](../datasets/{folder}/best.json)" in index
    assert {p.name for p in results.iterdir()} == expected


def test_runs_are_ignored_and_untracked():
    subprocess.run(["git", "check-ignore", "--quiet", "--no-index", "runs/trial/metrics.json"],
                   cwd=ROOT, check=True)
    assert not subprocess.check_output(["git", "ls-files", "--", "runs/"], cwd=ROOT)


def test_published_tables_keep_one_strategy_and_its_breakdown():
    results = ROOT / "results"
    for name in ("ebnerd-small", "kuairand-1k", "music-crs-2026"):
        with (results / f"{name}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len({row.get("model") or row["method"] for row in rows}) == 1
        assert len({row.get("seed") for row in rows}) == len(rows)
        if name == "kuairand-1k":
            assert {"42", "43", "44"} <= {row["seed"] for row in rows}

    with (results / "synerise-2025.csv").open(newline="") as stream:
        table = csv.DictReader(stream)
        task, strategy = table.fieldnames
        rows = list(table)
    scores = {row[task]: float(row[strategy]) for row in rows}
    assert len(rows) == len(scores) == 7
    total = scores.pop("sum_of_task_scores")
    assert total == pytest.approx(sum(scores.values()))
