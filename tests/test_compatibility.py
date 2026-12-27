from openrec_experiments import provenance
from openrec_experiments.compatibility import target


def test_manifests_distinguish_research_from_release(monkeypatch):
    revision = target()["algorithm_commit"]
    for commit, status, expected in [
        (revision, "", True),
        (revision, " M file", False),
        ("0" * 40, "", False),
    ]:
        state = {"commit": commit, "status": status, "diff_sha256": "abc"}
        monkeypatch.setattr(provenance, "git_state", lambda path, record=state: record)
        record = provenance.algorithm_state("algorithm")
        assert record["matches_target"] is expected
        assert record["commit"] == commit
        assert record["distribution_target"] == target()
