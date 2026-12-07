"""Run one lane of a Dev evaluation on this host (started by executor.run_remote).

    uv run python scripts/eval_shard.py --config configs/skillevo/example.json \
        --candidate runs/<study>/candidates/<name> --split dev \
        --request <out>.request.json --out <out> [--resume]

The request file holds the trial ids (``<task>__tNN``) and the healthy task ids.
"""

import argparse
import json
from pathlib import Path

from nika_learning.skillevo import executor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--split", choices=["dev"], required=True)
    ap.add_argument("--request", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    req = json.loads(a.request.read_text())
    summary = executor.evaluate(
        cfg,
        a.candidate.resolve(),
        a.split,
        [],
        1,
        a.out.resolve(),
        healthy=set(req["healthy"]),
        resume=a.resume,
        only=req["selectors"],
    )
    print(json.dumps({k: summary[k] for k in ("exit_code", "wall_sec", "missing")}))


if __name__ == "__main__":
    main()
