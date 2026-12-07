"""Run one arm of the final Test evaluation once, outside any study root.

    uv run python scripts/run_test_arm.py --config configs/skillevo/example.json \
        --manifest configs/skillevo/subsets-0.2.0.json --candidate empty \
        --out runs/test-vanilla-20261123

``--candidate empty`` is vanilla Claude Code. The output directory must not
exist unless --resume continues the same interrupted arm: Test runs once per arm. Keep it outside every study root; the proposer
workspace is built only from its study's Dev search records and runs in a
container that mounts nothing else.
"""

import argparse
import json
import tempfile
from pathlib import Path

from nika_learning.skillevo import bundle, executor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--candidate", required=True, help="bundle directory, or 'empty'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue an interrupted arm in place (finished trials are kept)",
    )
    ap.add_argument(
        "--shard",
        default=None,
        help="K/N or K1,K2/N: run the trial ids at positions K (mod N), 0-based, into its own --out "
        "(several K weight a faster host)",
    )
    ap.add_argument(
        "--skip-scored",
        type=Path,
        default=None,
        help="summary.json of an earlier run of this arm: skip its scored trial ids",
    )
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    manifest = json.loads(a.manifest.read_text())
    if a.candidate == "empty":
        cand = bundle.create_empty(Path(tempfile.mkdtemp()) / "baseline")
    else:
        cand = Path(a.candidate).resolve()
    only = None
    if a.shard:
        ks, n = a.shard.split("/")
        n, ks = int(n), {int(k) for k in ks.split(",")}
        ids = executor.trial_ids(manifest["test"], cfg.get("test_trials", 3))
        only = [t for i, t in enumerate(ids) if i % n in ks]
    if a.skip_scored:
        done = {
            executor.trial_key(r)
            for r in json.loads(a.skip_scored.read_text())["trials"]
            if r.get("rca_f1") is not None
        }
        ids = (
            only
            if only is not None
            else executor.trial_ids(manifest["test"], cfg.get("test_trials", 3))
        )
        only = [i for i in ids if i not in done]
    summary = executor.evaluate(
        cfg,
        cand,
        "test",
        manifest["test"],
        cfg.get("test_trials", 3),
        a.out.resolve(),
        healthy=set(manifest["healthy"]),
        allow_test=True,
        resume=a.resume,
        only=only,
    )
    print(json.dumps({k: summary[k] for k in ("exit_code", "wall_sec", "missing")}))


if __name__ == "__main__":
    main()
