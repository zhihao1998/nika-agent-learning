import json
import subprocess
from pathlib import Path

import pytest

from nika_learning.skillevo import bundle, executor, gate, lint, proposer

ROWS = [
    {
        "task_id": "campus_lan__ospf_acl_block__h6251e03d65a2",
        "scenario": "campus_lan",
        "problem": "ospf_acl_block",
        "inject": {"host_name": "router_core_1"},
        "root_causes": [
            {
                "resource": {"kind": "node", "node": "router_core_1"},
                "fault_type": "ospf_acl_block",
            }
        ],
    },
    {
        "task_id": "isp_nobel-eu__bgp_acl_block__h0123456789ab",
        "scenario": "isp_nobel-eu",
        "problem": "bgp_acl_block",
        "inject": {"host_name": "amsterdam"},
        "root_causes": [
            {
                "resource": {"kind": "node", "node": "amsterdam"},
                "fault_type": "bgp_acl_block",
            }
        ],
    },
    {
        "task_id": "dc_clos__healthy__s",
        "scenario": "dc_clos",
        "problem": "healthy",
        "inject": {},
    },
]
DENY = lint.Denylist.from_release(ROWS, ["web_server_0", "client"])


def skill(
    root: Path,
    slug: str,
    body: str = "Compare counters.",
    symptoms: str = "packet loss",
):
    d = root / "skills" / slug
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {slug}\ndescription: what to check\nsymptoms: {symptoms}\n---\n{body}\n"
    )


def candidate(tmp_path, name="c1"):
    path = tmp_path / name
    bundle.create_empty(path, name)
    return path


def test_empty_bundle_is_vanilla_and_stable_digest(tmp_path):
    a, b = candidate(tmp_path, "a"), candidate(tmp_path, "b")
    assert bundle.is_empty(a) and bundle.digest(a) == bundle.digest(b)
    assert lint.lint(a, DENY) == []


def test_lint_accepts_symptom_skill(tmp_path):
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text("Check every device of a type before concluding.\n")
    skill(c, "intermittent-packet-loss")
    (c / "reminders").mkdir()
    (c / "reminders" / "diagnosis.md").write_text(
        "Confirm with a second observation.\n"
    )
    assert lint.lint(c, DENY) == []


@pytest.mark.parametrize(
    "text,needle",
    [
        ("Check router_core_1 first.", "device name router_core_1"),
        ("The link to AMSTERDAM flaps.", "device name amsterdam"),
        ("Ping 192.0.2.5 from hosts.", "IP address 192.0.2.5"),
        ("Look at 2001:db8::1 too.", "IP address 2001:db8::1"),
        ("Seen in campus_lan__ospf_acl_block__h6251e03d65a2.", "task"),
        ("Seen in foo__habcdef012345.", "task-id hash"),
    ],
)
def test_lint_rejects_release_identifiers(tmp_path, text, needle):
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text(text + "\n")
    errors = lint.lint(c, DENY)
    assert any(needle in e for e in errors), errors


def test_lint_allows_generic_roles_and_versions(tmp_path):
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text(
        "Ask the client and the web server; FRR 10.2.1; use /24 masks.\n"
    )
    assert lint.lint(c, DENY) == []


def test_lint_rejects_fault_type_skill_missing_frontmatter_and_length(tmp_path):
    c = candidate(tmp_path)
    skill(c, "ospf-acl-block")
    (c / "skills" / "no-meta").mkdir()
    (c / "skills" / "no-meta" / "SKILL.md").write_text("body only\n")
    (c / "CLAUDE.md").write_text("x" * (lint.MAX_TOKENS * lint.CHARS_PER_TOKEN + 1))
    (c / "extra.txt").write_text("no")
    errors = "\n".join(lint.lint(c, DENY))
    for needle in (
        "named after a fault type",
        "frontmatter needs symptoms",
        "cap 6000",
        "unexpected top-level entry",
    ):
        assert needle in errors


def worker_preimage() -> str:
    """The NIKA worker lines HARNESS_PATCH expects (its context and removals)."""
    hunks, lines = [], None
    for line in bundle.HARNESS_PATCH.read_text().splitlines():
        if line.startswith("@@"):
            lines = []
            hunks.append(lines)
        elif lines is not None and line[:1] in (" ", "-"):
            lines.append(line[1:])
        elif lines is not None and line and line[:1] != "+":
            lines = None
    return "\n\n# ...\n\n".join("\n".join(h) for h in hunks) + "\n"


def commit_all(co):
    subprocess.run(["git", "-C", str(co), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(co),
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            "commit",
        ],
        check=True,
    )


def fake_checkout(tmp_path):
    co = tmp_path / "nika"
    worker = co / bundle.NIKA_CLAUDE_WORKER
    worker.parent.mkdir(parents=True)
    worker.write_text(worker_preimage())
    skills = co / bundle.NIKA_SKILLS
    (skills / ".claude").mkdir(parents=True)
    (skills / "skills").mkdir()
    (skills / "skills" / ".gitkeep").write_text("")
    (skills / ".claude" / "CLAUDE.md").write_text("# Shared Skill Index\n")
    (skills / ".claude" / "skills").symlink_to("../skills")
    subprocess.run(["git", "init", "-q", str(co)], check=True)
    commit_all(co)
    return co


def test_stage_mounts_bundle_and_reset_restores_stock(tmp_path):
    co = fake_checkout(tmp_path)
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text("Method.\n")
    skill(c, "name-resolution-fails", symptoms="lookups time out")
    (c / "reminders").mkdir()
    (c / "reminders" / "diagnosis.md").write_text("Reminder.\n")
    rec = bundle.stage(c, co)
    root = co / bundle.NIKA_SKILLS
    worker = co / bundle.NIKA_CLAUDE_WORKER
    assert "--append-system-prompt-file" in worker.read_text()
    assert rec["harness_patch"]["state"] == "applied"
    diag = (root / ".claude" / "append" / "diagnosis.md").read_text()
    sub = (root / ".claude" / "append" / "submission.md").read_text()
    assert "Method." in diag and ".claude/skills/name-resolution-fails/SKILL.md" in diag
    assert "lookups time out" in diag and "Reminder." in diag
    assert "Method." in sub and "Reminder." not in sub
    assert (root / ".claude" / "CLAUDE.md").read_text() == "# Shared Skill Index\n"
    assert (
        root / ".claude" / "skills" / "name-resolution-fails" / "SKILL.md"
    ).is_file()
    # The agent cannot see the candidate name.
    assert not list(root.rglob(bundle.STAGED_MARKER))
    assert rec["digest"] == bundle.digest(c) and not rec["empty"]
    bundle.reset_stock(co)
    assert (root / ".claude" / "CLAUDE.md").read_text() == "# Shared Skill Index\n"
    assert not (root / "skills" / "name-resolution-fails").exists()
    assert not (root / ".claude" / "append").exists()
    assert worker.read_text() == worker_preimage()
    # The empty bundle runs the same patched worker without an append/ file.
    rec = bundle.stage(candidate(tmp_path, "vanilla"), co)
    assert (root / ".claude" / "CLAUDE.md").read_text() == "# Shared Skill Index\n"
    assert not (root / ".claude" / "append").exists()
    assert rec["harness_patch"]["state"] == "applied"
    assert "--append-system-prompt-file" in worker.read_text()


def test_reset_reverts_only_the_harness_patch(tmp_path):
    co = fake_checkout(tmp_path)
    worker = co / bundle.NIKA_CLAUDE_WORKER
    worker.write_text(worker.read_text() + "# local edit\n")
    bundle.stage(candidate(tmp_path), co)
    assert "--append-system-prompt-file" in worker.read_text()
    bundle.reset_stock(co)
    assert worker.read_text() == worker_preimage() + "# local edit\n"


def test_stage_accepts_checkout_that_already_holds_the_patch(tmp_path):
    co = fake_checkout(tmp_path)
    subprocess.run(
        ["git", "-C", str(co), "apply", str(bundle.HARNESS_PATCH)], check=True
    )
    commit_all(co)
    patched = (co / bundle.NIKA_CLAUDE_WORKER).read_text()
    rec = bundle.stage(candidate(tmp_path), co)
    assert rec["harness_patch"]["state"] == "present"
    bundle.reset_stock(co)
    assert (co / bundle.NIKA_CLAUDE_WORKER).read_text() == patched


def test_stage_refuses_a_worker_the_patch_does_not_fit(tmp_path):
    co = fake_checkout(tmp_path)
    (co / bundle.NIKA_CLAUDE_WORKER).write_text("# another NIKA version\n")
    commit_all(co)
    with pytest.raises(RuntimeError, match="does not apply"):
        bundle.stage(candidate(tmp_path), co)


def test_gate_requires_strict_improvement_on_same_trials():
    base = [
        {
            "task_id": "a",
            "trial": 1,
            "rca_f1": 0.5,
            "healthy": False,
            "detection_score": 1,
        },
        {
            "task_id": "h",
            "trial": 1,
            "rca_f1": 0.0,
            "healthy": True,
            "detection_score": 0,
        },
    ]
    better = [dict(base[0]), dict(base[1], rca_f1=1.0, detection_score=1)]
    assert gate.decide(base, better)["accept"]
    assert gate.decide(base, better)["candidate_healthy_fa"] == 0.0
    assert not gate.decide(base, [dict(r) for r in base])["accept"]
    assert not gate.decide(base, better[:1])["accept"]
    assert not gate.decide(base, [dict(base[0]), dict(base[1], rca_f1=None)])["accept"]


def test_executor_refuses_test_split_and_builds_archived_config(tmp_path):
    co = fake_checkout(tmp_path)
    (co / "config").mkdir()
    (co / "config" / "nika.example.yaml").write_text(
        "agent: {type: byo.langgraph, max_steps: 20}\nnika: {execution: {mode: native}}\nbenchmark: {batch_size: 1}\n"
    )
    cfg = {
        "checkout": str(co),
        "model": "m",
        "base_url": "http://x/v1",
        "execution": {"mode": "native"},
        "concurrency": 3,
    }
    run = executor.run_config(cfg)
    assert run["agent"]["type"] == "cli.claude" and run["agent"]["max_steps"] == 100
    assert run["agent"]["max_tokens"] == 8192 and run["agent"]["timeout_sec"] == 7200
    assert (
        run["benchmark"]["case_timeout_sec"] == 7800
        and run["nika"]["execution"]["mode"] == "native"
        and run["benchmark"]["batch_size"] == 3
        and run["benchmark"]["heavy_batch_size"] == 1
    )
    with pytest.raises(PermissionError):
        executor.evaluate(
            cfg, candidate(tmp_path), "test", ["t"], 1, tmp_path / "out", healthy=set()
        )


def test_executor_runs_fake_nika_and_collects_scores(tmp_path):
    co = fake_checkout(tmp_path)
    (co / "config").mkdir()
    (co / "config" / "nika.example.yaml").write_text(
        "agent: {}\nnika: {execution: {}}\nbenchmark: {}\n"
    )
    fake = tmp_path / "fake-nika"
    # Records the staged diagnosis text, then writes one scored and one infra-error trial.
    fake.write_text(f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv
out = Path(args[args.index('--result_dir') + 1])
md = Path({str(co / bundle.NIKA_SKILLS / ".claude" / "append" / "diagnosis.md")!r}).read_text()
worker = Path({str(co / bundle.NIKA_CLAUDE_WORKER)!r}).read_text()
md += '--append-system-prompt-file' in worker and 'PATCHED' or ''
for sel, run, met in [('a__t01', {{'score_status': 'scored', 'outcome': 'success'}}, {{'rca_f1': 0.5, 'detection_score': 1.0}}),
                      ('h__t01', {{'score_status': 'infra_error', 'outcome': 'infra_error'}}, None)]:
    d = out / 'trials' / sel
    d.mkdir(parents=True)
    (d / 'run.json').write_text(json.dumps(run))
    if met: (d / 'eval_metrics.json').write_text(json.dumps(met))
    (d / 'seen.md').write_text(md)
""")
    fake.chmod(0o755)
    key = tmp_path / "key"
    key.write_text("secret\n")
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text("Staged method.\n")
    cfg = {
        "checkout": str(co),
        "model": "m",
        "base_url": "u",
        "execution": {},
        "concurrency": 1,
        "nika": str(fake),
        "api_key_file": str(key),
    }
    s = executor.evaluate(
        cfg, c, "dev", ["a", "h", "z"], 1, tmp_path / "out", healthy={"h"}
    )
    rows = {r["task_id"]: r for r in s["trials"]}
    assert (
        rows["a"]["rca_f1"] == 0.5
        and rows["h"]["rca_f1"] is None
        and rows["h"]["healthy"]
    )
    assert s["missing"] == ["z__t01"] and rows["z"]["rca_f1"] is None
    assert (
        "Staged method."
        in (tmp_path / "out" / "nika" / "trials" / "a__t01" / "seen.md").read_text()
    )
    assert (
        "PATCHED"
        in (tmp_path / "out" / "nika" / "trials" / "a__t01" / "seen.md").read_text()
    )
    assert s["candidate"]["harness_patch"]["state"] == "applied"
    assert not (co / bundle.NIKA_SKILLS / ".claude" / "append").exists()
    assert (co / bundle.NIKA_CLAUDE_WORKER).read_text() == worker_preimage()
    assert "secret" not in (tmp_path / "out" / "run-config.yaml").read_text()


def test_proposer_workspace_holds_search_evidence_only(tmp_path):
    hist = {"baseline": candidate(tmp_path, "baseline")}
    trial = tmp_path / "trial"
    trial.mkdir()
    for f in (
        "messages.jsonl",
        "submission.json",
        "eval_metrics.json",
        "model_calls.jsonl",
    ):
        (trial / f).write_text("{}")
    gt = tmp_path / "gt.json"
    gt.write_text("{}")
    ws = tmp_path / "ws"
    proposer.build_workspace(
        ws,
        hist,
        {"baseline": {"a__t01": 0.0}},
        {"a": [("baseline__t01", trial)]},
        {"a": gt},
        {"a": "oracle: []\n"},
    )
    assert (ws / "tasks" / "a" / "baseline__t01" / "messages.jsonl").is_file()
    assert not (ws / "tasks" / "a" / "baseline__t01" / "model_calls.jsonl").exists()
    assert (ws / "tasks" / "a" / "oracle.yaml").read_text() == "oracle: []\n"
    assert (ws / "history" / "baseline" / "meta.json").is_file() and (
        ws / "out"
    ).is_dir()


def test_proposer_rejects_missing_or_reused_candidate(tmp_path):
    ws = tmp_path / "ws"
    proposer.build_workspace(
        ws, {"baseline": candidate(tmp_path, "baseline")}, {}, {}, {}, {}
    )
    fake = tmp_path / "codex"
    fake.write_text(
        '#!/bin/sh\nmkdir -p out/baseline && echo \'{"name": "baseline"}\' > out/proposal.json\n'
    )
    fake.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    # The fake codex runs in the caller's cwd; emulate -C by chdir.
    import os

    cwd = os.getcwd()
    os.chdir(ws)
    try:
        r = proposer.propose(ws, home, codex=str(fake))
    finally:
        os.chdir(cwd)
    assert r["error"] == "missing or reused candidate directory"


def test_outer_loop_continues_after_rejected_candidate_and_gates_selection(
    tmp_path, monkeypatch
):
    from nika_learning.skillevo import loop

    cfg, man, deny = (
        tmp_path / "cfg.json",
        tmp_path / "man.json",
        tmp_path / "deny.json",
    )
    cfg.write_text(
        json.dumps(
            {
                "checkout": str(tmp_path),
                "model": "Qwen",
                "rounds": 2,
                "selection_top_k": 1,
            }
        )
    )
    man.write_text(
        json.dumps(
            {
                "dev_search": ["a", "h"],
                "dev_selection": ["b", "h2"],
                "test": ["t"],
                "healthy": ["h", "h2"],
            }
        )
    )
    deny.write_text(json.dumps({"rows": ROWS, "devices": []}))
    root = tmp_path / "study"
    loop.init(root, cfg, man, deny)
    calls = []

    def fake_eval(
        cfg, cand, split, ids, trials, out, *, healthy, allow_test=False, resume=False
    ):
        calls.append((cand.name, split, tuple(ids), trials))
        good = (cand / "skills").is_dir()
        rows = [
            {
                "task_id": t,
                "trial": i,
                "healthy": t in healthy,
                "rca_f1": 1.0 if good else 0.5,
                "detection_score": 1.0,
                "trajectory": None,
            }
            for t in ids
            for i in range(1, trials + 1)
        ]
        out.mkdir(parents=True)
        s = {"candidate": {"candidate": cand.name}, "split": split, "trials": rows}
        (out / "summary.json").write_text(json.dumps(s))
        return s

    proposals = iter(["Ping 198.51.100.1 first.", None])

    def fake_propose(ws, home, timeout=2400, codex="codex"):
        assert (ws / "history" / "baseline").is_dir() and (ws / "scores.json").is_file()
        assert "b" not in json.loads((ws / "scores.json").read_text()).get(
            "baseline", {}
        )
        text = next(proposals)
        c = ws / "out" / "x"
        c.mkdir(parents=True)
        if text:
            (c / "CLAUDE.md").write_text(text)
        else:
            skill(c, "slow-web-responses")
        return {"proposal": {"name": "x", "hypothesis": "h"}, "path": str(c)}

    monkeypatch.setattr(loop.executor, "evaluate", fake_eval)
    monkeypatch.setattr(loop.executor, "wait_for_endpoint", lambda cfg: None)
    monkeypatch.setattr(loop.proposer, "propose", fake_propose)
    monkeypatch.setattr(loop.Study, "_oracle", lambda self, t: "oracle\n")
    study = loop.Study(root)
    study.search(2)
    assert json.loads((root / "lint" / "iter001_x.json").read_text())["errors"]
    assert (root / "lint" / "iter002_x.json").is_file()
    assert [c[0] for c in calls if c[1] == "dev"] == ["baseline", "iter002_x"]
    frozen = study.select()
    assert (
        frozen["winner"] == "iter002_x" and frozen["decisions"]["iter002_x"]["accept"]
    )
    assert {c[2] for c in calls if c[3] == 2} == {("b", "h2")}
    with pytest.raises(RuntimeError):
        study.select()


def test_executor_passes_absolute_paths_when_study_root_is_relative(
    tmp_path, monkeypatch
):
    """Regression: NIKA runs in the checkout, so a relative --run-config was not found."""
    co = fake_checkout(tmp_path)
    (co / "config").mkdir()
    (co / "config" / "nika.example.yaml").write_text(
        "agent: {}\nnika: {execution: {}}\nbenchmark: {}\n"
    )
    fake = tmp_path / "fake-nika"
    fake.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
a = sys.argv
cfg = Path(a[a.index('--run-config') + 1])
res = Path(a[a.index('--result_dir') + 1])
assert cfg.is_absolute() and cfg.is_file() and res.is_absolute(), (cfg, res)
""")
    fake.chmod(0o755)
    key = tmp_path / "key"
    key.write_text("k")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    cfg = {
        "checkout": str(co),
        "model": "m",
        "base_url": "u",
        "execution": {},
        "nika": str(fake),
        "api_key_file": str(key),
        "concurrency": 1,
    }
    s = executor.evaluate(
        cfg, candidate(tmp_path), "dev", ["a"], 1, Path("rel/out"), healthy=set()
    )
    assert s["exit_code"] == 0


def test_proposer_runs_without_stdin_and_records_evidence_reads(tmp_path):
    """Regression: the proposer must not block on stdin, and its reads are audited."""
    ws = tmp_path / "ws"
    proposer.build_workspace(
        ws, {"baseline": candidate(tmp_path, "baseline")}, {}, {}, {}, {}
    )
    fake = tmp_path / "codex"
    fake.write_text("""#!/bin/sh
read -t 1 line && echo STDIN-OPEN
mkdir -p out/new-one/skills/slow-web-responses
printf -- '---\\nname: slow-web-responses\\ndescription: d\\nsymptoms: s\\n---\\nbody\\n' > out/new-one/skills/slow-web-responses/SKILL.md
echo '{"name": "new-one", "hypothesis": "h"}' > out/proposal.json
echo '{"type":"item.completed","item":{"type":"command_execution","command":"cat scores.json history/baseline/meta.json"}}'
""")
    fake.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    r = proposer.propose(ws, home, codex=str(fake))
    assert r["path"].endswith("out/new-one") and r["read_history"] and r["read_scores"]
    assert "STDIN-OPEN" not in Path(r["transcript"]).read_text()


def test_container_command_mounts_only_workspace_home_login_and_runtime(
    tmp_path, monkeypatch
):
    node = tmp_path / "node"
    (node / "bin").mkdir(parents=True)
    (node / "bin" / "node").write_text("")
    codex = node / "lib" / "codex.js"
    codex.parent.mkdir()
    codex.write_text("")
    monkeypatch.setattr(proposer.shutil, "which", lambda name: str(codex))
    cmd = proposer.container_command(
        tmp_path / "ws", tmp_path / "home", "p", image="img"
    )
    mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-v"]
    assert [m.split(":")[1] for m in mounts] == [
        "/ws",
        "/codexhome",
        "/codexhome/auth.json",
        "/node",
    ]
    assert (
        "--dangerously-bypass-approvals-and-sandbox" in cmd
        and cmd[cmd.index("-m") + 1] == "gpt-6.1-sol"
    )


def test_lint_ignores_common_words_used_as_node_names(tmp_path):
    """Regression: the node name "local" flagged the English word."""
    deny = lint.Denylist.from_release(
        ROWS, ["local", "amsterdam", "r1", "edge_router_2"]
    )
    c = candidate(tmp_path)
    (c / "CLAUDE.md").write_text("Check local interfaces first.\n")
    assert lint.lint(c, deny) == []
    (c / "CLAUDE.md").write_text("Check edge_router_2 first.\n")
    assert lint.lint(c, deny)


def test_proposer_workspace_has_oracle_and_labels_without_trajectories(tmp_path):
    """Regression: with no trajectories yet the proposer saw no tasks/ directory."""
    ws = tmp_path / "ws"
    proposer.build_workspace(
        ws,
        {"baseline": candidate(tmp_path, "baseline")},
        {},
        {},
        {"a": {"root_causes": [{"fault_type": "x"}]}},
        {"a": "oracle\n"},
    )
    assert (ws / "tasks" / "a" / "oracle.yaml").read_text() == "oracle\n"
    assert "root_causes" in (ws / "tasks" / "a" / "ground_truth.json").read_text()


def test_identifier_ignores_bare_numbers():
    from nika_learning.skillevo.lint import identifier

    assert not identifier("1") and not identifier("10") and not identifier("r1"[:1])
    assert identifier("router_core_1")


def test_failure_class_separates_output_loops_from_infra():
    from nika_learning.skillevo.executor import failure_class

    import json as _json
    import tempfile as _tempfile
    from pathlib import Path as _Path

    loop = {
        "outcome": "endpoint_failed",
        "status": "error",
        "agent_error": "stderr: [claude-code:unrecognized_model] {}",
    }
    d = _Path(_tempfile.mkdtemp())
    calls = d / "model_calls.jsonl"
    calls.write_text(
        _json.dumps({"status": 200, "usage": {"output_tokens": 8192}}) + "\n"
    )
    assert failure_class(loop, d) == "agent"
    calls.write_text(_json.dumps({"status": 503, "usage": {"output_tokens": 0}}) + "\n")
    assert failure_class(loop, d) == "infra"  # endpoint down, retries exhausted
    assert failure_class(loop) == "infra"  # no trajectory evidence
    assert (
        failure_class(
            {"outcome": "endpoint_failed", "agent_error": "connection refused"}
        )
        == "infra"
    )
    assert failure_class({"outcome": "infra_failed"}) == "infra"
    assert failure_class({"outcome": None, "status": "error"}) == "infra"
    assert failure_class({"outcome": "agent_failed", "status": "finished"}) == "agent"
    assert failure_class({"outcome": "success", "score_status": "scored"}) is None


def test_merge_rows_replaces_only_unscored_trials():
    from nika_learning.skillevo.executor import merge_rows

    base = [
        {"task_id": "a", "trial": 1, "rca_f1": 0.5},
        {"task_id": "a", "trial": 2, "rca_f1": None},
        {"task_id": "b", "trial": 3, "rca_f1": None},
    ]
    reruns = [
        {"task_id": "a", "trial": 1, "rca_f1": 1.0},
        {"task_id": "a", "trial": 2, "rca_f1": 0.0},
        {"task_id": "b", "trial": 3, "rca_f1": None},
    ]
    assert [r["rca_f1"] for r in merge_rows(base, reruns)] == [0.5, 0.0, None]


def test_evaluate_lanes_splits_reruns_unscored_and_merges(tmp_path, monkeypatch):
    calls = []

    def fake_summary(out, ids, lane, attempt):
        rows = []
        for sel in ids:
            task_id, _, idx = sel.rpartition("__t")
            # The first attempt of t2__t01 is an infrastructure failure.
            unscored = sel == "t2__t01" and attempt == 0
            rows.append(
                {
                    "task_id": task_id,
                    "trial": int(idx),
                    "rca_f1": None if unscored else 1.0,
                    "lane": lane,
                }
            )
        out.mkdir(parents=True, exist_ok=True)
        s = {
            "candidate": {"candidate": "c"},
            "split": "dev",
            "nika_commit": "x",
            "exit_code": 0,
            "trials": rows,
        }
        (out / "summary.json").write_text(json.dumps(s))
        return s

    def fake_evaluate(
        cfg, cand, split, task_ids, trials, out, *, healthy, resume=False, only=None
    ):
        calls.append(("local", list(only), out.name))
        return fake_summary(out, only, "local", int(out.name == "rerun-1"))

    def fake_remote(lane, cand, split, ids, out, *, healthy, resume):
        calls.append((lane["name"], list(ids), out.name))
        fake_summary(out, ids, lane["name"], int(out.name == "rerun-1"))

    monkeypatch.setattr(executor, "evaluate", fake_evaluate)
    monkeypatch.setattr(executor, "run_remote", fake_remote)
    monkeypatch.setattr(executor, "wait_for_endpoint", lambda cfg: None)
    cfg = {"remotes": [{"name": "m", "host": "h", "config": "c.json"}]}
    s = executor.evaluate_lanes(
        cfg,
        tmp_path / "cand",
        "dev",
        ["t1", "t2", "t3"],
        1,
        tmp_path / "job",
        healthy=set(),
    )
    assert ("local", ["t1__t01", "t3__t01"], "local") in calls
    assert ("m", ["t2__t01"], "m") in calls
    assert ("m", ["t2__t01"], "rerun-1") in calls
    assert not any(c[2] == "rerun-1" and c[0] == "local" for c in calls)
    assert [r["rca_f1"] for r in s["trials"]] == [1.0, 1.0, 1.0]
    assert s["missing"] == [] and s["lanes"]["m"]["reran"] == ["t2__t01"]
    assert (
        json.loads((tmp_path / "job" / "summary.json").read_text())["trials"]
        == s["trials"]
    )
    with pytest.raises(PermissionError):
        executor.evaluate_lanes(
            cfg, tmp_path / "c", "test", ["t1"], 1, tmp_path / "x", healthy=set()
        )
