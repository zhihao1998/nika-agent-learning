"""Run NIKA release tasks with Claude Code and a mounted skill bundle.

One call stages a candidate into a dedicated NIKA checkout and runs
``nika benchmark run --release <r> --split <s> --task-id <id>__tNN ...`` once,
so all trials of a batch share that candidate. Concurrency comes from NIKA's
``benchmark.batch_size``; lab starts come from ``nika.execution`` (Firecracker
snapshot restores when ``execution.mode`` is ``firecracker``).
"""

from __future__ import annotations

import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import yaml

from . import bundle

# Repository root; remote lanes must hold this repository at the same path so
# trajectory paths in their summaries stay valid after the copy back.
REPO = Path(__file__).resolve().parents[3]

# Archived 0.2.0 Test run "Claude Code + Qwen3.6-35B-A3B-FP8" (leaderboard
# 20261007_qwen3_6_35b_a3b_claudecode): cli.claude, provider custom, 100 steps,
# 8192 output tokens, 7200 s agent timeout, 7800 s case timeout.
ARCHIVED_AGENT = {
    "type": "cli.claude",
    "provider": "custom",
    "max_steps": 100,
    "max_tokens": 8192,
    "timeout_sec": 7200,
    "enable_skills": True,
}
ARCHIVED_CASE_TIMEOUT = 7800
# NIKA outcomes that --resume reruns (nika.workflows.benchmark.outcomes).
RETRYABLE = {"endpoint_failed", "infra_failed", "infra_error"}
# Claude Code exits with this error both after the model hits the output limit
# on consecutive turns (an output loop) and after its retries on HTTP 5xx run
# out. NIKA labels both endpoint_failed; only the first is the agent's failure.
CLAUDE_EXIT = "claude-code:unrecognized_model"


def ended_in_output_loop(trial_dir: Path | None) -> bool:
    """True when the last recorded model call succeeded at the output limit."""
    calls = trial_dir / "model_calls.jsonl" if trial_dir else None
    if not calls or not calls.is_file():
        return False
    lines = [line for line in calls.read_text().splitlines() if line.strip()]
    if not lines:
        return False
    last = json.loads(lines[-1])
    usage = last.get("usage") or {}
    return (
        last.get("status") == 200
        and usage.get("output_tokens") == ARCHIVED_AGENT["max_tokens"]
    )


def failure_class(run: dict, trial_dir: Path | None = None) -> str | None:
    """'agent' (scores zero), 'infra' (unscored, rerun) or None when scored."""
    if run.get("score_status") == "scored":
        return None
    if CLAUDE_EXIT in str(run.get("agent_error") or "") and ended_in_output_loop(
        trial_dir
    ):
        return "agent"
    if run.get("outcome") in RETRYABLE:
        return "infra"
    if run.get("outcome") is None and run.get("status") == "error":
        return "infra"  # the lab never started; the agent did not run
    return "agent"


def run_config(cfg: dict) -> dict:
    """NIKA run config for one batch from the experiment config *cfg*."""
    if cfg.get("base_run_config"):
        base_path = Path(cfg["base_run_config"])
    else:
        base_path = Path(cfg["checkout"]) / "config" / "nika.yaml"
        if not base_path.is_file():
            base_path = Path(cfg["checkout"]) / "config" / "nika.example.yaml"
    run = yaml.safe_load(base_path.read_text())
    run["agent"].update(ARCHIVED_AGENT)
    run["agent"].update(model=cfg["model"], base_url=cfg["base_url"])
    if cfg.get("reasoning_effort") is not None:
        run["agent"]["reasoning_effort"] = cfg["reasoning_effort"]
    run["nika"]["execution"] = cfg["execution"]
    run["benchmark"].update(
        case_timeout_sec=ARCHIVED_CASE_TIMEOUT,
        batch_size=cfg["concurrency"],
        heavy_batch_size=cfg.get("heavy_concurrency", 1),
        # No in-run retries: NIKA would also retry output loops (see OUTPUT_LOOP).
        # scripts/rerun_unscored.py reruns infrastructure failures instead.
        retry_passes=0,
        continue_on_error=True,
        resume=False,
    )
    return run


@contextmanager
def checkout_lock(checkout: Path):
    with open(checkout / ".skillevo.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def trial_ids(task_ids: list[str], trials: int) -> list[str]:
    return [f"{t}__t{i:02d}" for t in task_ids for i in range(1, trials + 1)]


def collect(result_dir: Path, healthy: set[str]) -> list[dict]:
    """Per-trial score rows from a ``nika benchmark run`` result directory."""
    rows = []
    for run_json in sorted((result_dir / "trials").glob("*/run.json")):
        trial_dir = run_json.parent
        run = json.loads(run_json.read_text())
        task_id, _, idx = trial_dir.name.rpartition("__t")
        metrics_path = trial_dir / "eval_metrics.json"
        metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
        rows.append(
            {
                "task_id": task_id,
                "trial": int(idx),
                "healthy": task_id in healthy,
                "outcome": run.get("outcome"),
                "score_status": run.get("score_status"),
                "failure": failure_class(run, trial_dir),
                # Agent failures score zero; infrastructure failures stay None
                # until rerun.
                "rca_f1": metrics.get("rca_f1", 0.0)
                if failure_class(run, trial_dir) != "infra"
                else None,
                "detection_score": metrics.get("detection_score"),
                "localization_f1": metrics.get("localization_f1"),
                "steps": metrics.get("steps"),
                "in_tokens": metrics.get("in_tokens"),
                "out_tokens": metrics.get("out_tokens"),
                "trajectory": str(trial_dir),
            }
        )
    return rows


def evaluate(
    cfg: dict,
    candidate: Path,
    split: str,
    task_ids: list[str],
    trials: int,
    out: Path,
    *,
    healthy: set[str],
    allow_test: bool = False,
    resume: bool = False,
    only: list[str] | None = None,
) -> dict:
    """Run *candidate* on ``trials`` trials of each task; return the summary.

    ``split == "test"`` requires ``allow_test``: Test runs once per arm, outside
    the search loop. ``only`` restricts the run to these ``<task>__tNN``
    trial ids (a Test shard or a rerun of infrastructure failures).
    """
    if split == "test" and not allow_test:
        raise PermissionError("Test tasks run only in the final evaluation")
    if split not in ("dev", "test"):
        raise ValueError(split)
    if cfg["concurrency"] < 1:
        raise ValueError(
            "This host has no trial capacity (concurrency < 1); see its config comment"
        )
    checkout = Path(cfg["checkout"])
    # NIKA runs with cwd = checkout, so every path it receives must be absolute.
    out = Path(out).resolve()
    # resume=True continues an interrupted job in place: NIKA keeps finished
    # trials and reruns only incomplete ones. Its resume check compares agent,
    # model and timeouts, so concurrency caps may change between attempts.
    resuming = resume and (out / "nika" / "benchmark_job.json").is_file()
    # resume=True also accepts a directory left by an attempt that died
    # before NIKA wrote its job file.
    out.mkdir(parents=True, exist_ok=resume)
    run_path = out / "run-config.yaml"
    run = run_config(cfg)
    run["benchmark"]["resume"] = resuming
    run_path.write_text(yaml.safe_dump(run, sort_keys=False))
    selectors = list(only) if only is not None else trial_ids(task_ids, trials)
    cmd = [
        cfg.get("nika", str(checkout / ".venv/bin/nika")),
        "benchmark",
        "run",
        "--release",
        cfg.get("release", "0.2.0"),
        "--split",
        split,
        *[x for s in selectors for x in ("--task-id", s)],
        "--run-config",
        str(run_path),
        "--result_dir",
        str(out / "nika"),
        "--yes",
    ]
    env = dict(os.environ)
    env["NIKA_CUSTOM_API_KEY"] = (
        Path(os.path.expanduser(cfg["api_key_file"])).read_text().strip()
    )
    if cfg.get("state_dir"):
        env["NIKA_STATE_DIR"] = cfg["state_dir"]
    with checkout_lock(checkout):
        staged = bundle.stage(candidate, checkout)
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        started = time.time()
        with open(out / "nika.log", "a" if resuming else "w") as log:
            code = subprocess.run(
                cmd, cwd=checkout, env=env, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        wall = time.time() - started
        bundle.reset_stock(checkout)
    rows = collect(out / "nika", healthy)
    missing = sorted(
        set(selectors) - {f"{r['task_id']}__t{r['trial']:02d}" for r in rows}
    )
    for sel in missing:
        task_id, _, idx = sel.rpartition("__t")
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
    summary = {
        "candidate": staged,
        "split": split,
        "nika_commit": commit,
        "exit_code": code,
        "wall_sec": round(wall, 1),
        "trials": rows,
        "missing": missing,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def trial_key(row: dict) -> str:
    return f"{row['task_id']}__t{row['trial']:02d}"


def merge_rows(base: list[dict], reruns: list[dict]) -> list[dict]:
    """Replace unscored rows in *base* by scored rows of the same trial id."""
    fixed = {trial_key(r): r for r in reruns if r.get("rca_f1") is not None}
    return [fixed.get(trial_key(r), r) if r.get("rca_f1") is None else r for r in base]


def endpoint_ok(cfg: dict) -> bool:
    """One 1-token request; an idle-cancelled deployment answers 503."""
    key = Path(os.path.expanduser(cfg["api_key_file"])).read_text().strip()
    req = urllib.request.Request(
        cfg["base_url"].rstrip("/") + "/messages",
        data=json.dumps(
            {
                "model": cfg["model"],
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "OK"}],
            }
        ).encode(),
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "authorization": "Bearer " + key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_for_endpoint(cfg: dict, interval: int = 120) -> None:
    """Block until the model endpoint serves, so a dead deployment pauses the
    study instead of turning every trial into an infrastructure failure."""
    while not endpoint_ok(cfg):
        print(
            f"[{time.strftime('%H:%M:%S')}] WAITING FOR ENDPOINT {cfg['base_url']}",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(interval)


def _ssh(remote: dict) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        *remote.get("ssh_opts", []),
        remote["host"],
    ]


def _remote_call(remote: dict, command: str, stdin: str | None = None) -> str | None:
    """Run *command* on the remote lane; None when the host is unreachable."""
    try:
        res = subprocess.run(
            [*_ssh(remote), command],
            input=stdin,
            text=True,
            capture_output=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        return None
    return res.stdout if res.returncode == 0 else None


def run_remote(
    remote: dict,
    candidate: Path,
    split: str,
    selectors: list[str],
    out: Path,
    *,
    healthy: set[str],
    resume: bool,
    poll: int = 60,
    max_unreachable: int = 30,
) -> None:
    """Evaluate *selectors* on a remote lane and copy its result dir back to *out*.

    The remote job runs detached (setsid), so a dropped SSH session does not
    stop it; this side polls until the remote summary exists. A remote job that
    dies without a summary is resumed once in place.
    """
    rel_cand = Path(candidate).resolve().relative_to(REPO)
    rel_out = Path(out).resolve().relative_to(REPO)
    repo = shlex.quote(str(REPO))
    rsh = " ".join(shlex.quote(x) for x in _ssh(remote)[:-1])
    host = remote["host"]
    subprocess.run(
        [
            "rsync",
            "-a",
            "--mkpath",
            "--delete",
            "-e",
            rsh,
            f"{candidate}/",
            f"{host}:{REPO}/{rel_cand}/",
        ],
        check=True,
    )
    request = json.dumps({"selectors": selectors, "healthy": sorted(healthy)})
    q_out = shlex.quote(str(rel_out))
    # evaluate() creates the lane directory itself (it refuses an existing one).
    q_parent = shlex.quote(str(rel_out.parent))
    if (
        _remote_call(
            remote,
            f"cd {repo} && mkdir -p {q_parent} && cat > {q_out}.request.json",
            stdin=request,
        )
        is None
    ):
        raise RuntimeError(f"{host}: cannot write the shard request")

    def launch(resume_flag: bool) -> None:
        cmd = (
            f"cd {repo} && rm -f {q_out}/summary.json && {{ setsid nohup uv run python "
            f"scripts/eval_shard.py --config {shlex.quote(remote['config'])} "
            f"--candidate {shlex.quote(str(rel_cand))} --split {split} "
            f"--request {q_out}.request.json --out {q_out}"
            + (" --resume" if resume_flag else "")
            + f" > {q_out}.log 2>&1 < /dev/null & echo $! > {q_out}.pid; }}"
        )
        if _remote_call(remote, cmd) is None:
            raise RuntimeError(f"{host}: launch failed")

    status = (
        f"cd {repo} && if [ -f {q_out}/summary.json ]; then echo done; "
        f"elif kill -0 $(cat {q_out}.pid) 2>/dev/null; then echo running; "
        "else echo dead; fi"
    )
    # A remote job left running by an earlier driver (e.g. after the driver
    # restarted) is adopted instead of being launched a second time.
    current = (_remote_call(remote, status) or "").strip().splitlines()
    if not current or current[-1] != "running":
        launch(resume)
    relaunched, unreachable = False, 0
    while True:
        time.sleep(poll)
        state = (_remote_call(remote, status) or "").strip().splitlines()
        state = state[-1] if state else ""
        if state not in ("done", "running", "dead"):
            unreachable += 1
            if unreachable >= max_unreachable:
                raise RuntimeError(f"{host}: unreachable for {unreachable} polls")
            continue
        unreachable = 0
        if state == "done":
            break
        if state == "dead":
            if relaunched:
                raise RuntimeError(
                    f"{host}: shard {rel_out} died twice; see {rel_out}.log"
                )
            relaunched = True
            launch(True)
    subprocess.run(
        [
            "rsync",
            "-a",
            "--mkpath",
            "-e",
            rsh,
            f"{host}:{REPO}/{rel_out}/",
            f"{Path(out).resolve()}/",
        ],
        check=True,
    )


def evaluate_lanes(
    cfg: dict,
    candidate: Path,
    split: str,
    task_ids: list[str],
    trials: int,
    out: Path,
    *,
    healthy: set[str],
    resume: bool = False,
) -> dict:
    """``evaluate`` split over this host and ``cfg["remotes"]`` (Dev only).

    Trial ids go round-robin to the lanes; each lane writes ``out/<lane>/``.
    Unscored trials (infrastructure failures) rerun once on their lane into
    ``out/<lane>/rerun-1``. Writes the merged ``out/summary.json``.
    """
    remotes = cfg.get("remotes") or []
    if split != "dev":
        raise PermissionError("Lanes run Dev only; Test arms use run_test_arm.py")
    out = Path(out).resolve()
    if not remotes:
        wait_for_endpoint(cfg)
        return evaluate(
            cfg, candidate, split, task_ids, trials, out, healthy=healthy, resume=resume
        )
    out.mkdir(parents=True, exist_ok=True)
    selectors = trial_ids(task_ids, trials)
    lanes = [{"name": "local"}, *remotes]
    parts = {lane["name"]: selectors[i :: len(lanes)] for i, lane in enumerate(lanes)}

    def run_lane(lane: dict, ids: list[str], lane_out: Path, again: bool) -> list[dict]:
        if not ids:
            return []
        if (lane_out / "summary.json").is_file() and lane["name"] != "local":
            pass  # copied back by an earlier attempt
        elif lane["name"] == "local":
            evaluate(
                cfg,
                candidate,
                split,
                [],
                1,
                lane_out,
                healthy=healthy,
                resume=again,
                only=ids,
            )
        else:
            run_remote(
                lane, candidate, split, ids, lane_out, healthy=healthy, resume=again
            )
        return json.loads((lane_out / "summary.json").read_text())

    from concurrent.futures import ThreadPoolExecutor

    started = time.time()
    wait_for_endpoint(cfg)
    with ThreadPoolExecutor(len(lanes)) as pool:
        first = dict(
            zip(
                parts,
                pool.map(
                    lambda lane: run_lane(
                        lane, parts[lane["name"]], out / lane["name"], resume
                    ),
                    lanes,
                ),
            )
        )
    todo = {
        name: [trial_key(r) for r in s["trials"] if r.get("rca_f1") is None]
        for name, s in first.items()
        if s
    }
    reruns: dict[str, dict] = {}
    if any(todo.values()):
        wait_for_endpoint(cfg)
        with ThreadPoolExecutor(len(lanes)) as pool:
            reruns = dict(
                zip(
                    parts,
                    pool.map(
                        lambda lane: run_lane(
                            lane,
                            todo.get(lane["name"], []),
                            out / lane["name"] / "rerun-1",
                            True,
                        ),
                        lanes,
                    ),
                )
            )
    rows = []
    for name, s in first.items():
        if s:
            rows += merge_rows(s["trials"], (reruns.get(name) or {}).get("trials", []))
    local = first["local"] or next(s for s in first.values() if s)
    summary = {
        "candidate": local["candidate"],
        "split": split,
        "nika_commit": local["nika_commit"],
        "exit_code": max(s["exit_code"] for s in first.values() if s),
        "wall_sec": round(time.time() - started, 1),
        "trials": sorted(rows, key=trial_key),
        "missing": sorted(
            set(selectors) - {trial_key(r) for r in rows if r.get("rca_f1") is not None}
        ),
        "lanes": {
            name: {
                "trials": len(parts[name]),
                "nika_commit": s.get("nika_commit") if s else None,
                "reran": todo.get(name, []),
            }
            for name, s in first.items()
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
