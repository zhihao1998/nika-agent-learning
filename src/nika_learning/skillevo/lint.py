"""Static lint for skill bundles.

Rejects bundles that could memorize the release instead of teaching a method:
device names, IP addresses and task IDs from release 0.2.0, skills named after
fault types instead of symptoms, and bundles over the length cap.
"""

from __future__ import annotations

import ipaddress
import re
from pathlib import Path

from .bundle import CONTENT, files, frontmatter, skills

# About 6k tokens at ~4 characters per token for the whole bundle. Qwen3.6
# with a 262K window and 100 steps spends most context on tool output, and
# the bundle is sent on every request.
MAX_TOKENS = 6000
CHARS_PER_TOKEN = 4
# Generic role words that appear as device names in some scenarios but are
# needed to describe methods (e.g. "check the DNS server").
GENERIC = {
    "client",
    "server",
    "router",
    "switch",
    "host",
    "controller",
    "leaf",
    "spine",
    "gateway",
    "firewall",
    "attacker",
    "victim",
    "core",
    "edge",
    "web",
    "dns",
    "dhcp",
    "nat",
    "lb",
    "load_balancer",
    "pc",
    "node",
    "master",
    "worker",
}
IPV4 = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){3})(?:/\d{1,2})?(?![\w.])")
IPV6 = re.compile(
    r"(?<![\w:])([0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7})(?:/\d{1,3})?(?![\w:])"
)
TASK_HASH = re.compile(r"__h[0-9a-f]{12}")
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{2,60}$")


# Common words that also occur as node names in some scenarios.
COMMON_WORDS = {
    "local",
    "remote",
    "internet",
    "external",
    "internal",
    "public",
    "private",
    "backbone",
    "transit",
    "customer",
    "provider",
    "upstream",
    "downstream",
}


def identifier(name: str) -> bool:
    """Whether *name* is a device identifier worth banning (not an English word).

    Names with digits, underscores or hyphens (``router_core_1``) always count;
    plain words count only when long and not generic (``amsterdam``).
    """
    if not name or name.lower() in GENERIC or name.lower() in COMMON_WORDS:
        return False
    if not re.search(r"[A-Za-z]", name) or len(name) < 3:
        return False  # bare numbers ("1", "10") and tiny tokens are not identifiers
    if re.search(r"[0-9_-]", name):
        return True
    return len(name) >= 6


class Denylist:
    def __init__(self, devices=(), task_ids=(), fault_types=()):
        self.devices = {d for d in devices if identifier(d)}
        self.task_ids = set(task_ids)
        self.fault_types = set(fault_types)

    @classmethod
    def from_release(cls, rows, extra_devices=()):
        """Build from release task rows (dicts as in dev.yaml/test.yaml)."""
        devices, faults, ids = set(extra_devices), set(), set()
        for row in rows:
            ids.add(row["task_id"])
            for p in row.get("problems") or [row.get("problem")]:
                if p and p != "healthy":
                    faults.add(p)
            for value in (row.get("inject") or {}).values():
                if isinstance(value, str):
                    devices.add(value)
            for rc in row.get("root_causes") or []:
                res = rc.get("resource") or {}
                for key in ("node", "a", "b", "host"):
                    if isinstance(res.get(key), str):
                        devices.add(res[key])
                faults.add(rc.get("fault_type"))
        return cls(devices, ids, faults - {None})


def _ip_hits(text: str) -> list[str]:
    hits = []
    for m in IPV4.finditer(text):
        try:
            ipaddress.IPv4Address(m.group(1))
            hits.append(m.group(0))
        except ValueError:
            pass
    for m in IPV6.finditer(text):
        token = m.group(1)
        if token.count(":") >= 2 and any(
            c.isdigit() or c in "abcdefABCDEF" for c in token.replace(":", "")
        ):
            try:
                ipaddress.IPv6Address(token)
                hits.append(m.group(0))
            except ValueError:
                pass
    return hits


def lint(path: Path, deny: Denylist, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Return a list of violations; an empty list accepts the bundle."""
    errors = []
    for extra in sorted(
        p.name for p in path.iterdir() if p.name not in CONTENT + ("meta.json",)
    ):
        errors.append(f"unexpected top-level entry: {extra}")
    total = 0
    for f in files(path):
        rel = f.relative_to(path)
        try:
            text = f.read_text()
        except UnicodeDecodeError:
            errors.append(f"{rel}: not UTF-8 text")
            continue
        total += len(text)
        low = text.lower()
        for ip in _ip_hits(text):
            errors.append(f"{rel}: IP address {ip}")
        if TASK_HASH.search(text):
            errors.append(f"{rel}: task-id hash")
        for tid in deny.task_ids:
            if tid in text:
                errors.append(f"{rel}: task id {tid}")
        for dev in deny.devices:
            if re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(dev.lower())}(?![A-Za-z0-9_])", low
            ):
                errors.append(f"{rel}: device name {dev}")
    if total > max_tokens * CHARS_PER_TOKEN:
        errors.append(
            f"bundle has ~{total // CHARS_PER_TOKEN} tokens, cap {max_tokens}"
        )
    rem = path / "reminders"
    if rem.is_dir():
        for f in rem.iterdir():
            if f.name not in ("diagnosis.md", "submission.md"):
                errors.append(
                    f"reminders/{f.name}: only diagnosis.md and submission.md"
                )
    if (path / "skills").is_dir():
        for p in (path / "skills").iterdir():
            if not p.is_dir():
                errors.append(f"skills/{p.name}: skills are directories")
    for skill in skills(path):
        name = skill.name
        if not SLUG.match(name):
            errors.append(f"skills/{name}: name must be a lowercase-hyphen slug")
        if name.replace("-", "_") in deny.fault_types or any(
            f.replace("_", "-") in name for f in deny.fault_types
        ):
            errors.append(
                f"skills/{name}: named after a fault type; organize by symptom"
            )
        md = skill / "SKILL.md"
        if not md.is_file():
            errors.append(f"skills/{name}: missing SKILL.md")
            continue
        meta = frontmatter(md.read_text())
        for key in ("name", "description", "symptoms"):
            if not meta.get(key):
                errors.append(f"skills/{name}/SKILL.md: frontmatter needs {key}")
    return errors
