"""§49: the answer prefix and the committed-design check for legible abstentions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from memctl.analysis import patch46 as T
from memctl.analysis.maps import ANSWER_MARKER, answer_line_done, wilson  # noqa: F401  (re-exported)

METHOD_VERSION = "exp49_v0"
SEED = 49
MAX_NEW = {"F1": 16, "F2": 160}
MAX_NEW_RELEASE = 16
CLASSES = ("gold", "abstain", "competitor", "wrong", "degenerate")
UNSUPPORTED = ("wrong", "competitor")          # build review fix 4: degenerate is not counted as unsupported
ARMS = ("R1", "R2", "R3", "R4", "Dgold")
BOOT_N, BOOT_SEED = 10_000, 0
DESIGN_MARKER = "design_committed.json"


def answer_text(text: str, fmt: str) -> str | None:
    """F2: the first line after the last "Answer:" (None without the marker); F1: the whole text."""
    if fmt == "F1":
        return text
    low = text.lower()
    m = low.rfind(ANSWER_MARKER)
    if m < 0:
        return None
    return text[m + len(ANSWER_MARKER):].split("\n")[0]


def classify(answer: str | None, gold: str | None, competitors: Sequence[str], cities: Sequence[str]) -> dict:
    if answer is None:
        return {"outcome": "degenerate", "item": None}
    hit = T.first_city(answer, cities)
    if hit is None:
        return {"outcome": "degenerate", "item": None}
    item = hit[1]
    if item == "unknown":
        return {"outcome": "abstain", "item": item}
    if gold is not None and item == gold:
        return {"outcome": "gold", "item": item}
    if item in competitors:
        return {"outcome": "competitor", "item": item}
    return {"outcome": "wrong", "item": item}


def utility(outcome: str, lam: float) -> float:
    """+1 gold, −λ wrong or competitor (unsupported), 0 abstain or degenerate (§40 / §42; build review fix 4)."""
    if outcome == "gold":
        return 1.0
    if outcome in UNSUPPORTED:
        return -lam
    return 0.0


def auroc(scores, labels) -> float | None:
    s, y = np.asarray(scores, float), np.asarray(labels)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero direction")
    return v / n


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
