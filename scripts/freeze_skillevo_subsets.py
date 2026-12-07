"""Freeze the Dev search / Dev selection / Test subsets for skill evolution.

Run with a NIKA checkout of the release on PYTHONPATH (its interpreter):

    PYTHONPATH=$NIKA/src $NIKA/.venv/bin/python scripts/freeze_skillevo_subsets.py \
        --nika $NIKA --exclude-backend containerlab --out configs/skillevo/subsets-0.2.0.json

Selection reads only the release task files, the problem registry (for fault
families) and explicit backend/scenario exclusions. It never
reads agent scores or trajectories. Each subset is stratified by fault family
(largest-remainder allocation over the eligible faulty rows, then uniform
draws within family) with a fixed seed; healthy rows are drawn separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

SEED = 20261123
PLAN = {  # name: (split, total, healthy)
    "dev_search": ("dev", 12, 2),
    "dev_selection": ("dev", 8, 2),
    "test": ("test", 24, 3),
}


def family(problem: str) -> str:
    """Fault family = the problem's package under ``nika.problems``."""
    from nika.problems.registry import get_problem_class

    module = get_problem_class(problem).__module__.split(".")
    return module[2] if len(module) > 3 else module[-1]


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    total = sum(sizes.values())
    quotas = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: min(sizes[k], int(q)) for k, q in quotas.items()}
    order = sorted(sizes, key=lambda k: (-(quotas[k] - int(quotas[k])), k))
    while sum(alloc.values()) < n:
        for k in order:
            if sum(alloc.values()) < n and alloc[k] < sizes[k]:
                alloc[k] += 1
    return alloc


def draw(
    rng: random.Random, rows: list[dict], n_total: int, n_healthy: int
) -> list[dict]:
    healthy = sorted((r for r in rows if r["healthy"]), key=lambda r: r["task_id"])
    if len(healthy) < n_healthy:
        raise SystemExit(
            f"Only {len(healthy)} eligible healthy tasks, {n_healthy} required: "
            + "the scenario filter leaves too few healthy rows"
        )
    faulty = sorted((r for r in rows if not r["healthy"]), key=lambda r: r["task_id"])
    picked = rng.sample(healthy, n_healthy)
    by_family = defaultdict(list)
    for r in faulty:
        by_family[r["family"]].append(r)
    alloc = allocate({k: len(v) for k, v in by_family.items()}, n_total - n_healthy)
    for fam in sorted(by_family):
        picked += rng.sample(by_family[fam], alloc[fam])
    return sorted(picked, key=lambda r: r["task_id"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--nika", type=Path, required=True)
    ap.add_argument("--release", default="0.2.0")
    ap.add_argument(
        "--scenarios",
        type=Path,
        help="Optional JSON {host: [scenario, ...]}: keep only these scenarios",
    )
    ap.add_argument(
        "--exclude-backend",
        action="append",
        default=[],
        help="Drop rows with this backend (e.g. containerlab). Repeatable.",
    )
    ap.add_argument(
        "--exclude-scenario",
        action="append",
        default=[],
        help="Drop rows of this scenario. Repeatable.",
    )
    ap.add_argument(
        "--plan",
        default=None,
        help="Override sizes as name=total:healthy,... (e.g. dev_search=36:4)",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--denylist-out", type=Path)
    a = ap.parse_args(argv)
    from nika.workflows.benchmark.trials import task_id_for_row

    accepted = (
        set.intersection(
            *(set(v) for v in json.loads(a.scenarios.read_text()).values())
        )
        if a.scenarios
        else None
    )
    rel = a.nika / "benchmark" / "releases" / a.release
    rows, release_files = {}, {}
    for split in ("dev", "test"):
        path = rel / f"{split}.yaml"
        release_files[str(path.relative_to(a.nika))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        out = []
        for row in yaml.safe_load(path.read_text())["cases"]:
            problems = row.get("problems") or [row["problem"]]
            healthy = problems == ["healthy"]
            out.append(
                {
                    "task_id": task_id_for_row(row),
                    "scenario": row["scenario"],
                    "backend": row.get("backend") or "default",
                    "problems": problems,
                    "healthy": healthy,
                    "family": "healthy"
                    if healthy
                    else "+".join(sorted({family(p) for p in problems})),
                    "row": row,
                }
            )
        rows[split] = out
    plan = dict(PLAN)
    for item in (a.plan or "").split(","):
        if item:
            name, sizes = item.split("=")
            total, n_healthy = (int(x) for x in sizes.split(":"))
            plan[name] = (plan[name][0], total, n_healthy)
    rng = random.Random(a.seed)
    subsets, used = {}, set()
    for name, (split, total, n_healthy) in plan.items():
        eligible = [
            r
            for r in rows[split]
            if (accepted is None or r["scenario"] in accepted)
            and r["backend"] not in a.exclude_backend
            and r["scenario"] not in a.exclude_scenario
            and r["task_id"] not in used
        ]
        picked = draw(rng, eligible, total, n_healthy)
        used |= {r["task_id"] for r in picked}
        subsets[name] = picked
    manifest = {
        "release": a.release,
        "seed": a.seed,
        "plan": {
            k: {"split": v[0], "tasks": v[1], "healthy": v[2]} for k, v in plan.items()
        },
        "release_files_sha256": release_files,
        "eligible_scenarios": sorted(accepted) if accepted else "all",
        "excluded_backends": sorted(a.exclude_backend),
        "excluded_scenarios": sorted(a.exclude_scenario),
        **{k: [r["task_id"] for r in v] for k, v in subsets.items()},
        "healthy": sorted(
            r["task_id"] for v in subsets.values() for r in v if r["healthy"]
        ),
        "families": {r["task_id"]: r["family"] for v in subsets.values() for r in v},
        "problems": {r["task_id"]: r["problems"] for v in subsets.values() for r in v},
        "scenarios": {r["task_id"]: r["scenario"] for v in subsets.values() for r in v},
    }
    body = json.dumps(manifest, indent=2, sort_keys=True)
    manifest["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if a.denylist_out:
        deny_rows = [
            {**r["row"], "task_id": r["task_id"]} for s in rows.values() for r in s
        ]
        a.denylist_out.write_text(
            json.dumps({"rows": deny_rows, "devices": []}, indent=1) + "\n"
        )
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in ("sha256", "dev_search", "dev_selection", "test", "healthy")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
