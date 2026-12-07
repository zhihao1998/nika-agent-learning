"""Rerun the infrastructure failures of one finished evaluation, once.

    uv run python scripts/rerun_unscored.py --config configs/skillevo/example.json \
        --manifest configs/skillevo/subsets-0.2.0.json --candidate empty \
        --eval-dir runs/test-vanilla-20261123 --split test

Rows are recollected from the NIKA records with the current collector, so output
loops score zero and only infrastructure failures (lab start, sandbox, endpoint)
stay unscored. Those trial ids rerun into <eval-dir>/rerun-1/ and replace the
unscored rows. The previous summary is kept as summary.pre-rerun.json.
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
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    healthy = set(json.loads(a.manifest.read_text())["healthy"])
    root = a.eval_dir.resolve()
    summary = json.loads((root / "summary.json").read_text())
    expected = {executor.trial_key(r) for r in summary["trials"]}
    rows = executor.collect(root / "nika", healthy)
    for key in sorted(expected - {executor.trial_key(r) for r in rows}):
        task_id, _, idx = key.rpartition("__t")
        rows.append(
            {
                "task_id": task_id,
                "trial": int(idx),
                "healthy": task_id in healthy,
                "outcome": "missing",
                "score_status": None,
                "rca_f1": None,
            }
        )
    todo = sorted(executor.trial_key(r) for r in rows if r["rca_f1"] is None)
    print(json.dumps({"unscored": todo}))
    if a.dry_run:
        return
    if todo:
        if a.candidate == "empty":
            cand = bundle.create_empty(Path(tempfile.mkdtemp()) / "baseline")
        else:
            cand = Path(a.candidate).resolve()
        rerun = executor.evaluate(
            cfg,
            cand,
            a.split,
            [],
            0,
            root / "rerun-1",
            healthy=healthy,
            allow_test=a.split == "test",
            resume=True,
            only=todo,
        )
        rows = executor.merge_rows(rows, rerun["trials"])
    pre = root / "summary.pre-rerun.json"
    if not pre.exists():
        pre.write_text(json.dumps(summary, indent=2) + "\n")
    summary["trials"] = sorted(rows, key=lambda r: (r["task_id"], r["trial"]))
    summary["missing"] = sorted(
        executor.trial_key(r) for r in rows if r["rca_f1"] is None
    )
    summary["reran"] = todo
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"still_unscored": summary["missing"]}))


if __name__ == "__main__":
    main()
