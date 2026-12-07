"""Selection gate: accept a candidate only if Dev-selection overall RCA F1 improves."""

from __future__ import annotations


def overall_rca_f1(rows: list[dict]) -> float | None:
    """Mean RCA F1 over all selection trials, healthy tasks included.

    Returns None when any trial lacks a score (infrastructure error), so an
    incomplete evaluation can never pass the gate.
    """
    if not rows or any(r.get("rca_f1") is None for r in rows):
        return None
    return sum(r["rca_f1"] for r in rows) / len(rows)


def healthy_false_alarm_rate(rows: list[dict]) -> float | None:
    healthy = [r for r in rows if r.get("healthy")]
    if not healthy or any(r.get("detection_score") is None for r in healthy):
        return None
    return sum(1 for r in healthy if r["detection_score"] < 1.0) / len(healthy)


def decide(baseline: list[dict], candidate: list[dict], *, margin: float = 0.0) -> dict:
    """Accept iff the candidate's overall RCA F1 exceeds baseline's by more than *margin*.

    Both arms must cover the same (task, trial) pairs.
    """
    pairs = lambda rows: sorted((r["task_id"], r["trial"]) for r in rows)  # noqa: E731
    if pairs(baseline) != pairs(candidate):
        return {"accept": False, "reason": "task/trial sets differ"}
    b, c = overall_rca_f1(baseline), overall_rca_f1(candidate)
    if b is None or c is None:
        return {
            "accept": False,
            "reason": "unscored trial",
            "baseline": b,
            "candidate": c,
        }
    return {
        "accept": c > b + margin,
        "reason": "improves" if c > b + margin else "no improvement",
        "baseline": b,
        "candidate": c,
        "margin": margin,
        "baseline_healthy_fa": healthy_false_alarm_rate(baseline),
        "candidate_healthy_fa": healthy_false_alarm_rate(candidate),
        "n": len(candidate),
    }
