"""Check the experiment target against an immutable OpenRec distribution."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

LOCK = Path(__file__).with_name("compatibility.json")
CATALOG = "model/feature/catalog/feature.catalog.json"


def target():
    return json.loads(LOCK.read_text(encoding="utf-8"))


def distribution(root, ref):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    release = json.loads(git("show", f"{commit}:release/openrec.json"))
    if (
        release["schema_version"] != 1
        or release["distribution"] != "openrec"
        or release["status"] != "released"
    ):
        raise ValueError("expected a released OpenRec v1 manifest")
    catalog = git("show", f"{commit}:{CATALOG}")
    return {
        "version": release["version"],
        "distribution_commit": commit,
        "algorithm_commit": release["components"]["rec-algorithm"]["ref"],
        "bootstrap_artifacts": release["contracts"]["bootstrap_artifacts"],
        "catalog_version": json.loads(catalog)["catalog_version"],
        "catalog_sha256": hashlib.sha256(catalog).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--update", metavar="RELEASE", help="regenerate the lock from this Git tag")
    args = parser.parse_args()
    wanted = distribution(args.checkout, args.update or target()["distribution_commit"])
    if args.update:
        if args.update != "v" + wanted["version"]:
            parser.error("release tag and distribution version must agree")
        LOCK.write_text(json.dumps(wanted, indent=2) + "\n", encoding="utf-8")
    elif wanted != target():
        parser.error("experiment compatibility lock differs from the pinned distribution")
    print(f"OpenRec {wanted['version']} / rec-algorithm {wanted['algorithm_commit']}")


if __name__ == "__main__":
    main()
