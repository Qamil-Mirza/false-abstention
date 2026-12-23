"""§49: AUROC and the committed-design check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


DESIGN_MARKER = "design_committed.json"


def auroc(scores, labels) -> float | None:
    s, y = np.asarray(scores, float), np.asarray(labels)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def design_sha(design: dict) -> str:
    return hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()


def _git(repo: Path, *args: str, binary: bool = False):
    import subprocess
    out = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if out.returncode != 0:
        return None
    return out.stdout if binary else out.stdout.decode().strip()


def repo_relpath(path: Path) -> tuple[Path, str]:
    """(repo top level, path relative to it) of a file, via git."""
    top = _git(Path(path).resolve().parent, "rev-parse", "--show-toplevel")
    if top is None:
        raise PermissionError(f"{path} is not inside a git repository")
    return Path(top), str(Path(path).resolve().relative_to(Path(top).resolve()))


def require_design(root: Path) -> dict:
    """Refuse held stages unless design.json equals the committed version named in design_committed.json."""
    d, m = Path(root) / "design.json", Path(root) / DESIGN_MARKER
    if not d.exists() or not m.exists():
        raise PermissionError(f"{m} is missing: commit the dev design before any held stage")
    marker = json.loads(m.read_text())
    commit = marker.get("commit")
    if not commit:
        raise PermissionError(f"{m} names no commit")
    top, rel = repo_relpath(d)
    if _git(top, "cat-file", "-e", f"{commit}^{{commit}}") is None:
        raise PermissionError(f"{m}: commit {commit} does not exist")
    blob = _git(top, "show", f"{commit}:{rel}", binary=True)
    if blob is None:
        raise PermissionError(f"{m}: {rel} is not in commit {commit}")
    committed = json.loads(blob.decode())
    if design_sha(committed) != marker.get("design_sha256"):
        raise PermissionError(f"{m}: the committed design.json does not hash to the marker's design_sha256")
    if d.read_bytes() != blob:
        raise PermissionError(f"{d} differs from its blob in commit {commit}")
    return committed
