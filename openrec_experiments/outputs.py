"""Separate generated runs from the maintained configurations and score tables."""

from datetime import datetime, timezone
from pathlib import Path

from .datasets import MODULES


ROOT = Path(__file__).resolve().parents[1]


def _workspace():
    cwd = Path.cwd()
    return ROOT if cwd.is_relative_to(ROOT) else cwd


def output_path(path, *, prepared=False, cli=False):
    """Resolve links before writing. Library callers can also use external workspaces."""
    target = Path(path).resolve()
    workspace = _workspace()
    for root in {ROOT, workspace}:
        for name in ("datasets", "results"):
            if target.is_relative_to((root / name).resolve()):
                raise ValueError(f"{name}/ is maintained by hand. Write experiment outputs under runs/")
    if not prepared and (cli or target.is_relative_to(ROOT)):
        runs = (workspace / "runs").resolve()
        if runs not in target.parents:
            raise ValueError("Choose a destination below runs/")
    return target


def default_output(command, config=None):
    """Keep repeated trials separate even when they use the same preset and seed."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    runs = _workspace() / "runs"
    if command == "report":
        return runs / "reports" / f"{stamp}.csv"
    dataset = next((name for name, folder in MODULES.items()
                    if folder == config.parent.name), command)
    return runs / dataset / f"{config.stem}-{stamp}"
