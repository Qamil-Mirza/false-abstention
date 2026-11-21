#!/usr/bin/env python
"""Freeze re-pins for the anonymized release tree.

On the `release` branch a few freeze-pinned files carry small anonymization edits (a home path, a name or an email
replaced by a placeholder). Each edit is a row of REPIN.md: `| path | old_sha | new_sha |`, with the diff below the
table. A check_freeze on the release tree accepts the new sha wherever the freeze pins the old one. On `main` there is
no REPIN.md, so nothing changes there.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPIN = ROOT / "REPIN.md"
ROW = re.compile(r"^\|\s*(?P<path>[^|]+?)\s*\|\s*(?P<old>[0-9a-f]{64})\s*\|\s*(?P<new>[0-9a-f]{64})\s*\|\s*$")


def rows(repin_md: Path = REPIN) -> list[tuple[str, str, str]]:
    p = Path(repin_md)
    if not p.exists():
        return []
    return [(m["path"], m["old"], m["new"]) for m in (ROW.match(l) for l in p.read_text().splitlines()) if m]


def allowed_shas(pinned_sha: str, repin_md: Path = REPIN) -> set[str]:
    """{pinned_sha} plus the new sha of any REPIN.md row whose old sha is pinned_sha."""
    return {pinned_sha} | {new for _, old, new in rows(repin_md) if old == pinned_sha}


def shas_match(actual: dict, pinned: dict, repin_md: Path = REPIN) -> bool:
    """A {path: sha} dict equals the frozen one, up to REPIN.md re-pins."""
    return set(actual) == set(pinned) and all(actual[k] in allowed_shas(v, repin_md) for k, v in pinned.items())
