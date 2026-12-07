"""Skill-bundle search on the upstream Meta-Harness outer loop.

The vendored upstream ``run_evolve`` keeps its iteration, frontier and
evolution-summary logic. This module replaces its Harbor execution, candidate
validation and Claude proposer with: NIKA trials of Claude Code plus a mounted
bundle (executor), the bundle lint (validation), and the Codex proposer.

    python -m nika_learning.skillevo.loop init   ROOT --config cfg.json --manifest subsets.json --denylist deny.json
    python -m nika_learning.skillevo.loop smoke  ROOT                  (2 Dev tasks + 1 proposal)
    python -m nika_learning.skillevo.loop search ROOT [--rounds N]
    python -m nika_learning.skillevo.loop select ROOT
    python -m nika_learning.skillevo.loop final  ROOT --confirm-test     (once, two arms)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

from ..meta_adapter import upstream_module
from . import bundle, executor, gate, lint, proposer


def _read(path: Path):
    return json.loads(path.read_text())


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


class Study:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.cfg = _read(root / "config.json")
        self.manifest = _read(root / "manifest.json")
        self.cands = root / "candidates"
        self.healthy = set(self.manifest["healthy"])
        deny = _read(
            self.root / "denylist.json"
        )  # release rows + device names (all splits)
        rows = {r["task_id"]: r for r in deny["rows"]}
        # Labels for the proposer: release root causes of Dev search tasks only.
        self.search_labels = {
            t: {
                "task_id": t,
                "problem": rows[t].get("problem"),
                "root_causes": rows[t].get("root_causes", []),
            }
            for t in self.manifest["dev_search"]
            if t in rows
        }
        self.deny = lint.Denylist.from_release(deny["rows"], deny.get("devices", []))

    # -- upstream hooks ---------------------------------------------------
    def _name(self, import_path: str) -> str:
        return import_path.split(":")[0].split(".")[-1]

    def harbor_run(self, import_path, job_name, n_trials=1, n_concurrent=1):
        job_dir = self.m.JOBS_DIR / job_name
        if not (job_dir / "summary.json").is_file():
            # Re-read per job so concurrency edits apply without a restart.
            self.cfg = _read(self.root / "config.json")
            executor.evaluate_lanes(
                self.cfg,
                self.cands / self._name(import_path),
                "dev",
                self.manifest["dev_search"],
                n_trials,
                job_dir,
                healthy=self.healthy,
                resume=True,  # an interrupted attempt continues in place
            )
        summary = _read(job_dir / "summary.json")
        return job_dir, any(r["rca_f1"] is not None for r in summary["trials"])

    def parse_job_results(self, job_dir, expected_trials=None):
        path = Path(job_dir) / "summary.json"
        if not path.is_file():
            return {}
        out: dict[str, list[float]] = {}
        for r in _read(path)["trials"]:
            if r["rca_f1"] is not None:
                out.setdefault(r["task_id"], []).append(r["rca_f1"])
        return out

    def parse_trial_metrics(self, job_dir):
        out = {}
        for r in _read(Path(job_dir) / "summary.json")["trials"]:
            out.setdefault(r["task_id"], []).append(
                {
                    "n_input_tokens": r.get("in_tokens"),
                    "n_output_tokens": r.get("out_tokens"),
                    "n_cache_tokens": None,
                    "n_api_calls": r.get("steps"),
                    "n_turns": r.get("steps"),
                    "cost_usd": None,
                    "reward": r["rca_f1"],
                }
            )
        return out

    def validate_candidate(self, name, import_path):
        errors = lint.lint(
            self.cands / name,
            self.deny,
            self.cfg.get("max_bundle_tokens", lint.MAX_TOKENS),
        )
        _write(self.root / "lint" / f"{name}.json", {"errors": errors})
        return not errors

    def _oracle(self, task_id: str) -> str:
        path = self.root / "oracle" / f"{task_id}.yaml"
        if not path.is_file():
            nika = self.cfg.get(
                "nika", str(Path(self.cfg["checkout"]) / ".venv/bin/nika")
            )
            text = subprocess.check_output(
                [
                    nika,
                    "benchmark",
                    "describe",
                    task_id,
                    "--release",
                    self.cfg.get("release", "0.2.0"),
                    "--split",
                    "dev",
                    "--oracle",
                ],
                cwd=self.cfg["checkout"],
                text=True,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return path.read_text()

    def propose_claude(self, task_prompt, iteration, timeout=2400):
        search = set(self.manifest["dev_search"])
        history = {p.name: p for p in sorted(self.cands.iterdir()) if p.is_dir()}
        scores, trials, labels = {}, {}, {}
        for job in sorted(self.m.JOBS_DIR.glob("*/summary.json")):
            s = _read(job)
            if s["split"] != "dev":
                continue
            cand = s["candidate"]["candidate"]
            for r in s["trials"]:
                if r["task_id"] not in search:  # never expose selection or test
                    continue
                scores.setdefault(cand, {})[f"{r['task_id']}__t{r['trial']:02d}"] = r[
                    "rca_f1"
                ]
                if r.get("trajectory"):
                    t = Path(r["trajectory"])
                    trials.setdefault(r["task_id"], []).append(
                        (f"{cand}__t{r['trial']:02d}", t)
                    )
                    if (t / "ground_truth.json").is_file():
                        labels.setdefault(r["task_id"], t / "ground_truth.json")
        oracle = {t: self._oracle(t) for t in self.manifest["dev_search"]}
        labels = {**self.search_labels, **labels}
        ws = self.root / "proposer" / f"iter{iteration:03d}"
        proposer.build_workspace(ws, history, scores, trials, labels, oracle)
        result = proposer.propose(
            ws, proposer.isolated_codex_home(self.root), timeout=timeout
        )
        _write(self.root / "proposer" / f"iter{iteration:03d}.json", result)
        if not result.get("path"):
            return False
        p = result["proposal"]
        name = f"iter{iteration:03d}_{''.join(c for c in p['name'] if c.isalnum() or c in '_-')[:40]}"
        shutil.copytree(result["path"], self.cands / name)
        _write(
            self.cands / name / "meta.json",
            {
                "name": name,
                "parent": p.get("parent"),
                "hypothesis": p.get("hypothesis", ""),
                "changes": p.get("changes", ""),
            },
        )
        _write(
            self.m.PENDING_EVAL,
            {
                "candidates": [
                    {
                        "name": name,
                        "import_path": f"agents.{name}:AgentHarness",
                        "hypothesis": p.get("hypothesis", ""),
                        "changes": p.get("changes", ""),
                    }
                ]
            },
        )
        return True

    def wire(self):
        m = upstream_module()
        self.m = m
        m.EVOLVE_DIR = self.root / "evolve"
        m.AGENTS_DIR = self.cands
        m.BASELINES = [("baseline", "agents.baseline:AgentHarness")]
        m.BASELINE_AGENT_NAME = "baseline"
        m.N_EVAL_TASKS = len(self.manifest["dev_search"])
        m.MODEL = self.cfg["model"]
        m.harbor_run = self.harbor_run
        m.parse_job_results = self.parse_job_results
        m.parse_trial_metrics = self.parse_trial_metrics
        m.compute_pass_rates = lambda rewards: (
            {k: sum(v) / len(v) for k, v in rewards.items()},
            sum(sum(v) for v in rewards.values())
            / sum(len(v) for v in rewards.values())
            if rewards
            else 0.0,
        )
        m.validate_candidate = self.validate_candidate
        m.smoke_test = (
            lambda name, import_path, timeout=1800: True
        )  # lint is the static smoke
        m.render_task_prompt = lambda iteration, n_trials: ""
        m.propose_claude = self.propose_claude
        return m

    # -- stages -----------------------------------------------------------
    def search(self, rounds: int):
        m = self.wire()
        m.run_evolve(
            SimpleNamespace(
                run_name="search",
                fresh=False,
                skip_baseline=False,
                iterations=rounds,
                trials=1,
                concurrent=1,
                propose_timeout=self.cfg.get("propose_timeout", 2400),
                skip_smoke=True,
                full_eval=False,
            )
        )

    def select(self):
        if (self.root / "frozen.json").exists():
            raise RuntimeError("Selection already frozen")
        summary = self.root / "evolve" / "logs" / "search" / "evolution_summary.jsonl"
        ranked = (
            sorted(
                (
                    json.loads(line)
                    for line in summary.read_text().splitlines()
                    if line.strip()
                ),
                key=lambda r: -r["avg_pass_rate"],
            )
            if summary.is_file()
            else []
        )
        top = [
            r["agent"]
            for r in ranked
            if (self.root / "lint" / f"{r['agent']}.json").is_file()
            and not _read(self.root / "lint" / f"{r['agent']}.json")["errors"]
        ][: self.cfg.get("selection_top_k", 2)]
        trials = self.cfg.get("selection_trials", 2)
        ids = self.manifest["dev_selection"]

        def run(name):
            out = self.root / "selection" / name
            if not (out / "summary.json").is_file():
                executor.evaluate_lanes(
                    self.cfg,
                    self.cands / name,
                    "dev",
                    ids,
                    trials,
                    out,
                    healthy=self.healthy,
                    resume=True,
                )
            return _read(out / "summary.json")["trials"]

        base = run("baseline")
        decisions = {name: gate.decide(base, run(name)) for name in top}
        passed = [n for n in top if decisions[n]["accept"]]
        winner = (
            max(passed, key=lambda n: decisions[n]["candidate"])
            if passed
            else "baseline"
        )
        frozen = {
            "winner": winner,
            "digest": bundle.digest(self.cands / winner),
            "decisions": decisions,
            "selection_tasks": ids,
            "trials": trials,
        }
        _write(self.root / "frozen.json", frozen)
        return frozen

    def smoke(self, n_tasks: int = 2):
        """Design smoke gate: baseline on the first Dev search tasks, then one proposal.

        Writes ``smoke/`` beside the study; search state is untouched.
        """
        ids = self.manifest["dev_search"][:n_tasks]
        out = self.root / "smoke" / "baseline"
        if not (out / "summary.json").is_file():
            executor.evaluate(
                self.cfg,
                self.cands / "baseline",
                "dev",
                ids,
                1,
                out,
                healthy=self.healthy,
            )
        summary = _read(out / "summary.json")
        trials = {
            r["task_id"]: [(f"baseline__t{r['trial']:02d}", Path(r["trajectory"]))]
            for r in summary["trials"]
            if r.get("trajectory")
        }
        labels = {t: self.search_labels[t] for t in ids if t in self.search_labels}
        scores = {
            "baseline": {
                f"{r['task_id']}__t{r['trial']:02d}": r["rca_f1"]
                for r in summary["trials"]
            }
        }
        ws = self.root / "smoke" / "proposer"
        proposer.build_workspace(
            ws,
            {"baseline": self.cands / "baseline"},
            scores,
            trials,
            labels,
            {t: self._oracle(t) for t in ids},
        )
        result = proposer.propose(
            ws,
            proposer.isolated_codex_home(self.root),
            timeout=self.cfg.get("propose_timeout", 2400),
        )
        if result.get("path"):
            result["lint"] = lint.lint(
                Path(result["path"]),
                self.deny,
                self.cfg.get("max_bundle_tokens", lint.MAX_TOKENS),
            )
        report = {
            "tasks": ids,
            "trials": summary["trials"],
            "wall_sec": summary["wall_sec"],
            "exit_code": summary["exit_code"],
            "proposer": result,
        }
        _write(self.root / "smoke" / "report.json", report)
        return report

    def final(self):
        frozen = _read(self.root / "frozen.json")
        if bundle.digest(self.cands / frozen["winner"]) != frozen["digest"]:
            raise RuntimeError("Frozen candidate changed")
        results = {}
        for arm in dict.fromkeys(["baseline", frozen["winner"]]):
            out = self.root / "final" / arm
            if out.exists():
                raise RuntimeError(f"Test already ran for {arm}; Test runs once")
            results[arm] = executor.evaluate(
                self.cfg,
                self.cands / arm,
                "test",
                self.manifest["test"],
                self.cfg.get("test_trials", 3),
                out,
                healthy=self.healthy,
                allow_test=True,
            )
        return results


def init(root: Path, config: Path, manifest: Path, denylist: Path):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config, root / "config.json")
    shutil.copy2(manifest, root / "manifest.json")
    shutil.copy2(denylist, root / "denylist.json")
    bundle.create_empty(root / "candidates" / "baseline")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skillevo")
    ap.add_argument("stage", choices=["init", "smoke", "search", "select", "final"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--denylist", type=Path)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--confirm-test", action="store_true")
    a = ap.parse_args(argv)
    if a.stage == "init":
        init(a.root, a.config, a.manifest, a.denylist)
        return
    study = Study(a.root)
    if a.stage == "smoke":
        print(json.dumps(study.smoke(), indent=2, default=str))
    elif a.stage == "search":
        study.search(a.rounds or study.cfg.get("rounds", 8))
    elif a.stage == "select":
        print(json.dumps(study.select(), indent=2))
    elif a.stage == "final":
        if not a.confirm_test:
            raise SystemExit("final runs the Test split once; pass --confirm-test")
        study.final()


if __name__ == "__main__":
    main()
