import json
import sys
from pathlib import Path

import pytest

from openrec_experiments import cli, outputs
from openrec_experiments.data import prepare
from openrec_experiments.report import report
from openrec_experiments.runner import run


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(outputs, "ROOT", tmp_path)
    for folder in ("datasets", "results", "runs"):
        (tmp_path / folder).mkdir()
    return tmp_path


@pytest.mark.parametrize("command", [
    ["run", "--config", "missing.json"],
    ["report", "--runs", "missing"],
    ["official-music", "--config", "missing.json", "--evaluator", "missing"],
    ["official-synerise-profiles", "--config", "missing.json"],
    ["prepare", "--config", "missing.json"],
    ["embed-titles", "--articles", "missing.parquet"],
])
def test_cli_rejects_curated_output_before_loading_inputs(workspace, monkeypatch, capsys, command):
    monkeypatch.setattr(sys, "argv", ["openrec-experiment", *command, "--output", "results/trial"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "results/" in capsys.readouterr().err
    assert not (workspace / "results/trial").exists()


def test_output_checks_follow_links_and_parent_directories(workspace):
    (workspace / "runs/link").symlink_to(workspace / "datasets", target_is_directory=True)
    with pytest.raises(ValueError, match="datasets/"):
        prepare({}, "runs/link/output.parquet")
    with pytest.raises(ValueError, match="results/"):
        report([], "runs/../results/trial.csv")
    with pytest.raises(ValueError, match="runs/"):
        run({}, "artifacts/trial")
    assert outputs.output_path("data/processed/a.parquet", prepared=True) == workspace / "data/processed/a.parquet"
    assert outputs.output_path("runs/trial", cli=True) == workspace / "runs/trial"


def test_repeated_trials_get_distinct_paths_and_keep_the_preset(workspace, monkeypatch, capsys):
    config = Path("datasets/kuairand/baseline.json")
    config.parent.mkdir()
    config.write_text('{"seed": 42}')
    trials = []

    def record_trial(settings, output):
        trials.append((settings["seed"], output))
        return {"ok": True}

    monkeypatch.setattr("openrec_experiments.runner.run", record_trial)
    monkeypatch.setattr(sys, "argv", ["openrec-experiment", "run", "--config", str(config), "--seed", "43"])
    for _ in range(2):
        cli.main()
        captured = capsys.readouterr()
        assert json.loads(captured.out) == {"ok": True}
        assert str(trials[-1][1]) in captured.err
    assert len({path for _, path in trials}) == 2
    assert all(seed == 43 and path.parent == workspace / "runs/kuairand-1k" for seed, path in trials)
    assert json.loads(config.read_text()) == {"seed": 42}
    assert outputs.default_output("report").parent == workspace / "runs/reports"
