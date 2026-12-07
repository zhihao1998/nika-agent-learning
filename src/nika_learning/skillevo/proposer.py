"""Codex CLI proposer (GPT-6.1-Sol through the Codex subscription).

The proposer is a Codex agent over a search-only workspace:

    README.md                 task, bundle format, constraints
    history/<cand>/           every earlier candidate bundle + meta.json
    scores.json               per-candidate, per-task search RCA F1
    tasks/<task_id>/          Dev search trajectories: <cand>__tNN/{messages.jsonl,
                              submission.json, eval_metrics.json}, ground_truth.json
                              (labels) and oracle.yaml (reference diagnosis)
    out/<name>/               the new candidate (written by the proposer)
    out/proposal.json         {"name", "parent", "hypothesis", "changes"}

Selection and Test data never enter the workspace. Codex runs with an
isolated CODEX_HOME (subscription auth only, no user config, MCP servers or
global AGENTS.md), so it cannot read NIKA memory or notes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

MODEL = "gpt-6.1-sol"
TRAJECTORY_FILES = ("messages.jsonl", "submission.json", "eval_metrics.json")

README = """# Improve a skill bundle for a network-diagnosis agent

An agent (Claude Code driving a small open-weight model) diagnoses faults in
emulated networks through MCP tools and submits root causes. Each trial is one
task: detect whether there is a fault, localize the faulty devices or links,
and name the fault type. Score: RCA F1 (healthy tasks score 1 only if the agent
reports no fault).

Your job: write ONE new skill bundle in `out/<name>/` that should raise RCA F1
on unseen tasks with the same fault types but different networks, plus
`out/proposal.json` with keys name, parent, hypothesis, changes.

Bundle format (all optional):
- `CLAUDE.md`: general method and pitfalls (appended to the system prompt).
- `skills/<symptom-slug>/SKILL.md`: one skill per observable SYMPTOM (for example
  `intermittent-packet-loss`, `name-resolution-fails`), never per fault type.
  Frontmatter: `name`, `description`, `symptoms` (one line). Body: which
  observations separate the candidate causes, and which tool calls give them.
- `reminders/diagnosis.md`, `reminders/submission.md`: short phase reminders.

Hard constraints (a static lint rejects violations, wasting the round):
- No device names, IP addresses, task IDs or other identifiers copied from
  tasks; write general procedures. No skill named after a fault type.
- Whole bundle at most ~6000 tokens (~24k characters).
- Only the files above.

Evidence to read first: `scores.json`, the best candidate in `history/`, and
several trajectories in `tasks/` where the agent failed, compared with that
task's `oracle.yaml` (the reference diagnosis) and `ground_truth.json`.
Explain in `hypothesis` which failure pattern you target and why the change
generalizes. Do not run network tools; you only have this directory.
"""


def isolated_codex_home(root: Path) -> Path:
    """CODEX_HOME with only a config; the login is bind-mounted at run time."""
    home = root / "codex-home"
    home.mkdir(parents=True, exist_ok=True)
    link = home / "auth.json"
    if link.is_symlink():  # older layout; the container mounts the real file here
        link.unlink()
    (home / "config.toml").write_text(
        f'model = "{MODEL}"\nmodel_reasoning_effort = "high"\n'
    )
    return home


def container_command(
    ws: Path, codex_home: Path, prompt: str, *, image: str
) -> list[str]:
    """Run Codex in a container that sees only the workspace and its CODEX_HOME.

    The hosts forbid unprivileged user namespaces, so Codex's own Linux sandbox
    cannot start. The container is the isolation boundary instead: Codex runs
    without its sandbox, as the calling user, with the workspace at /ws, the
    subscription login bind-mounted read-write (token refresh) and the Node
    runtime read-only. Host paths, NIKA notes and other trajectories are not
    mounted.
    """
    codex = Path(shutil.which("codex") or "codex").resolve()
    node_root = next(p for p in codex.parents if (p / "bin" / "node").is_file())
    rel = codex.relative_to(node_root)
    auth = Path(os.path.expanduser("~/.codex/auth.json")).resolve()
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "CODEX_HOME=/codexhome",
        "-v",
        f"{ws.resolve()}:/ws",
        "-v",
        f"{codex_home.resolve()}:/codexhome",
        "-v",
        f"{auth}:/codexhome/auth.json",
        "-v",
        f"{node_root}:/node:ro",
        "-w",
        "/ws",
        "--entrypoint",
        "/node/bin/node",
        image,
        f"/node/{rel}",
        "exec",
        "--skip-git-repo-check",
        "-m",
        MODEL,
        "--dangerously-bypass-approvals-and-sandbox",
        "-C",
        "/ws",
        "--json",
        prompt,
    ]


def audit(transcript: Path) -> dict:
    """Commands Codex ran and whether it read earlier candidates, scores and trajectories."""
    commands, last = [], None
    for line in transcript.read_text().splitlines():
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        item = event.get("item") or {}
        if event.get("type") != "item.completed":
            continue
        if item.get("type") == "command_execution":
            commands.append(item.get("command", ""))
        elif item.get("type") == "agent_message":
            last = item.get("text")
    joined = "\n".join(commands)
    return {
        "commands": commands,
        "last_message": last,
        "read_history": "history" in joined,
        "read_scores": "scores.json" in joined,
        "read_trajectories": "tasks/" in joined or "tasks " in joined,
    }


def build_workspace(
    ws: Path,
    history: dict[str, Path],
    scores: dict,
    search_trials: dict[str, list[tuple[str, Path]]],
    labels: dict[str, Path],
    oracle: dict[str, str],
) -> None:
    """Assemble the search-only proposer workspace.

    *search_trials* maps task id -> (label, trial directory) pairs of earlier
    candidates, with label ``<candidate>__tNN``; *labels* maps task id -> ground_truth.json;
    *oracle* maps task id -> reference-diagnosis YAML text.
    """
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "out").mkdir(parents=True)
    (ws / "README.md").write_text(README)
    for name, path in history.items():
        shutil.copytree(path, ws / "history" / name)
    (ws / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    # Every search task gets a directory with its reference diagnosis and labels,
    # even before any candidate has a trajectory for it.
    for task_id in sorted(set(search_trials) | set(oracle) | set(labels)):
        (ws / "tasks" / task_id).mkdir(parents=True, exist_ok=True)
    for task_id, trials in search_trials.items():
        tdir = ws / "tasks" / task_id
        for label, trial in trials:
            dest = tdir / label
            dest.mkdir(exist_ok=True)
            for f in TRAJECTORY_FILES:
                if (trial / f).is_file():
                    shutil.copy2(trial / f, dest / f)
    for task_id, label in labels.items():
        dest = ws / "tasks" / task_id / "ground_truth.json"
        if isinstance(label, Path):
            shutil.copy2(label, dest)
        else:
            dest.write_text(json.dumps(label, indent=2) + "\n")
    for task_id, text in oracle.items():
        (ws / "tasks" / task_id / "oracle.yaml").write_text(text)


def propose(
    ws: Path,
    codex_home: Path,
    *,
    timeout: int = 2400,
    codex: str | None = None,
    image: str = "nika/base:0.2.0",
) -> dict:
    """Run the Codex proposer once; return its proposal and run record.

    *codex* runs that executable directly in *ws* (tests); otherwise Codex runs
    in a container (:func:`container_command`).
    """
    prompt = (
        "Read README.md and follow it. You must finish by writing out/proposal.json and "
        "exactly one new bundle directory out/<name>/, where <name> is not in history/. "
        "Use shell commands (cat, ls, sed, head, python3) to read files and to write the bundle."
    )
    if codex is None:
        cmd = container_command(ws, codex_home, prompt, image=image)
    else:
        cmd = [
            codex,
            "exec",
            "--skip-git-repo-check",
            "-m",
            MODEL,
            "-C",
            str(ws),
            "--json",
            prompt,
        ]
    env = {**os.environ, "CODEX_HOME": str(codex_home)}
    transcript = ws.parent / f"{ws.name}-codex.jsonl"
    started = time.time()
    with open(transcript, "w") as log:
        try:
            code = subprocess.run(
                cmd,
                env=env,
                cwd=ws,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    record = {
        "exit_code": code,
        "wall_sec": round(time.time() - started, 1),
        "model": MODEL,
        "transcript": str(transcript),
        **audit(transcript),
    }
    proposal_path = ws / "out" / "proposal.json"
    if not proposal_path.is_file():
        return {**record, "proposal": None, "error": "no out/proposal.json"}
    try:
        proposal = json.loads(proposal_path.read_text())
    except json.JSONDecodeError as exc:
        return {**record, "proposal": None, "error": f"bad proposal.json: {exc}"}
    name = str(proposal.get("name", ""))
    if not name or not (ws / "out" / name).is_dir() or (ws / "history" / name).exists():
        return {
            **record,
            "proposal": proposal,
            "error": "missing or reused candidate directory",
        }
    return {**record, "proposal": proposal, "path": str(ws / "out" / name)}
