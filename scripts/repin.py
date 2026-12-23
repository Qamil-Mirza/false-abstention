#!/usr/bin/env python
"""Look up the fingerprint a file had when its experiment ran, using the renames and edits listed in REPIN.md."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA = r"([0-9a-f]{64})"
AMENDED = re.compile(rf"^\|\s*([^|]+?)\s*\|\s*{SHA}\s*\|\s*{SHA}\s*\|\s*$")
MOVED = re.compile(rf"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*{SHA}\s*\|\s*{SHA}\s*\|\s*$")


def _table(row: re.Pattern, repin_md: Path) -> list[tuple]:
    p = Path(repin_md)
    return [m.groups() for m in map(row.match, p.read_text().splitlines()) if m] if p.exists() else []


def allowed_shas(pinned_sha: str, repin_md: Path = ROOT / "REPIN.md") -> set[str]:
    """The pinned sha plus the sha of any later amendment of the same file."""
    return {pinned_sha} | {new for _, old, new in _table(AMENDED, repin_md) if old == pinned_sha}


def shas(paths, root: Path = ROOT) -> dict[str, str | None]:
    """{path at run time: sha at run time} for each file; a file whose content is not the listed one keeps its own sha."""
    out = {}
    moved = {}
    for old, new, old_sha, new_sha in _table(MOVED, Path(root) / "REPIN.md"):
        moved[old] = moved[new] = (old, new, old_sha, new_sha)
    for path in paths:
        old, new, old_sha, new_sha = moved.get(path, (path, path, None, None))
        p = Path(root) / new
        now = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        out[old] = old_sha if now and now == new_sha else now
    return out


def sha(path: str | Path, root: Path = ROOT) -> str | None:
    """shas() for one file, given by its path in the repo or its absolute path."""
    path = str(path).removeprefix(f"{root}/")
    return next(iter(shas([path], root).values()))
