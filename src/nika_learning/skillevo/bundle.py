"""Skill-bundle candidates for Claude Code.

A candidate is a directory:

    meta.json                 name, parent, hypothesis (written by the controller)
    CLAUDE.md                 optional workspace instructions
    skills/<slug>/SKILL.md    one skill per observed symptom (frontmatter: name,
                              description, symptoms)
    reminders/<phase>.md      optional phase reminders (diagnosis, submission)

The empty candidate (no CLAUDE.md, skills or reminders) is vanilla Claude Code:
staging it leaves NIKA's stock skill package unchanged.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

PHASES = ("diagnosis", "submission")
CONTENT = ("CLAUDE.md", "skills", "reminders")
# Path of NIKA's shared skill package inside a NIKA checkout. The sandbox
# workspace receives a copy of it when ``agent.enable_skills`` is true.
NIKA_SKILLS = "src/agent/skills"
# HARNESS_PATCH makes NIKA's Claude Code worker pass .claude/append/<phase>.md
# to claude -p with --append-system-prompt-file (--bare skips CLAUDE.md
# discovery). The stock package has no append/ directory, so the empty bundle
# leaves runs unchanged.
APPEND_DIR = "append"
HARNESS_PATCH = (
    Path(__file__).resolve().parents[3]
    / "patches"
    / "nika-0.2.0-claude-append-system-prompt.patch"
)
# The NIKA file that HARNESS_PATCH changes.
NIKA_CLAUDE_WORKER = "src/agent/cli/claude/claude_worker.py"
# Outside the skill package so the agent never sees which candidate it runs.
STAGED_MARKER = ".skillevo-staged.json"


def create_empty(path: Path, name: str = "baseline") -> Path:
    path.mkdir(parents=True, exist_ok=False)
    (path / "meta.json").write_text(
        json.dumps(
            {"name": name, "parent": None, "hypothesis": "vanilla Claude Code"},
            indent=2,
        )
        + "\n"
    )
    return path


def files(path: Path) -> list[Path]:
    """Content files of a bundle, sorted, excluding controller metadata."""
    out = []
    for top in CONTENT:
        p = path / top
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(q for q in p.rglob("*") if q.is_file()))
    return out


def is_empty(path: Path) -> bool:
    return not files(path)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in files(path):
        h.update(str(f.relative_to(path)).encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def skills(path: Path) -> list[Path]:
    root = path / "skills"
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def frontmatter(text: str) -> dict[str, str]:
    """Minimal YAML-frontmatter reader (key: value lines between --- fences)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    out = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return out
        if ":" in line and not line.startswith((" ", "\t", "-")):
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return {}


def render_claude_md(path: Path) -> str:
    """Workspace CLAUDE.md: candidate instructions plus a symptom-indexed skill list.

    Claude Code under ``--bare`` (NIKA's API-key mode) skips CLAUDE.md
    auto-discovery, so the harness patch passes this text with
    ``--append-system-prompt-file``. Skills are listed with their paths so the
    agent can read them with the Read tool.
    """
    parts = []
    if (path / "CLAUDE.md").is_file():
        parts.append((path / "CLAUDE.md").read_text().strip())
    rows = []
    for skill in skills(path):
        meta = frontmatter((skill / "SKILL.md").read_text())
        rows.append(
            f"| {meta.get('symptoms', '')} | `.claude/skills/{skill.name}/SKILL.md` | {meta.get('description', '')} |"
        )
    if rows:
        parts.append(
            "## Skills by symptom\n\nRead the matching SKILL.md (Read tool) when you observe its symptom.\n\n"
            "| Symptom | Skill file | Use |\n|---|---|---|\n" + "\n".join(rows)
        )
    return "\n\n".join(parts) + "\n" if parts else ""


def phase_text(path: Path, phase: str) -> str:
    """System-prompt addition for *phase*: instructions, skill index, phase reminder."""
    parts = [render_claude_md(path).strip()]
    reminder = path / "reminders" / f"{phase}.md"
    if reminder.is_file():
        parts.append("## Reminder\n\n" + reminder.read_text().strip())
    text = "\n\n".join(q for q in parts if q)
    return text + "\n" if text else ""


def _git_apply(checkout: Path, *args: str) -> bool:
    """Run ``git apply *args HARNESS_PATCH`` in *checkout*; True on success."""
    return (
        subprocess.run(
            ["git", "-C", str(checkout), "apply", *args, str(HARNESS_PATCH)],
            capture_output=True,
        ).returncode
        == 0
    )


def _worker_modified(checkout: Path) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"]
            + [NIKA_CLAUDE_WORKER]
        ).returncode
        != 0
    )


def patch_harness(checkout: Path) -> str:
    """Make *checkout*'s Claude Code worker pass the staged phase text.

    Returns ``"present"`` when the checkout already holds HARNESS_PATCH and
    ``"applied"`` after applying it to the working tree. Raises RuntimeError
    when the patch does not fit the checkout's worker.
    """
    if _git_apply(checkout, "--reverse", "--check"):
        return "present"
    if not _git_apply(checkout, "--check"):
        raise RuntimeError(
            f"{HARNESS_PATCH.name} does not apply to {NIKA_CLAUDE_WORKER} in "
            f"{checkout}; use a clean NIKA release/0.2.0 checkout"
        )
    if not _git_apply(checkout):
        raise RuntimeError(f"git apply {HARNESS_PATCH.name} failed in {checkout}")
    return "applied"


def reset_stock(checkout: Path) -> None:
    """Restore NIKA's tracked skill package, drop staged files and revert
    HARNESS_PATCH when this module applied it to the working tree."""
    subprocess.run(
        ["git", "-C", str(checkout), "checkout", "--", NIKA_SKILLS], check=True
    )
    subprocess.run(
        ["git", "-C", str(checkout), "clean", "-fdxq", "--", NIKA_SKILLS], check=True
    )
    # Revert only the patch: other local edits to the worker are left alone.
    if _worker_modified(checkout) and _git_apply(checkout, "--reverse", "--check"):
        if not _git_apply(checkout, "--reverse"):
            raise RuntimeError(f"cannot revert {HARNESS_PATCH.name} in {checkout}")


def stage(path: Path, checkout: Path) -> dict:
    """Mount candidate *path* into NIKA checkout *checkout*.

    Writes ``skills/<slug>/`` (visible as ``.claude/skills/<slug>/``) and
    ``.claude/append/<phase>.md``; the stock ``.claude/CLAUDE.md`` stays. ``src/agent/skills``
    and ``src/agent/cli/`` are host-only paths for Firecracker image keys, so
    staging does not invalidate lab images. HARNESS_PATCH is applied for every
    candidate, including the empty one, so all arms run the same worker code.
    Returns the staging record.
    """
    reset_stock(checkout)
    root = checkout / NIKA_SKILLS
    record = {
        "candidate": json.loads((path / "meta.json").read_text()).get("name"),
        "digest": digest(path),
        "empty": is_empty(path),
        "harness_patch": {
            "name": HARNESS_PATCH.name,
            "sha256": hashlib.sha256(HARNESS_PATCH.read_bytes()).hexdigest(),
            "state": patch_harness(checkout),
        },
    }
    if not record["empty"]:
        for skill in skills(path):
            shutil.copytree(skill, root / "skills" / skill.name)
        append = root / ".claude" / APPEND_DIR
        append.mkdir()
        for phase in PHASES:
            text = phase_text(path, phase)
            if text:
                (append / f"{phase}.md").write_text(text)
    (checkout / STAGED_MARKER).write_text(json.dumps(record, indent=2) + "\n")
    return record
