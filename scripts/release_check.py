#!/usr/bin/env python
"""Anonymity check for the release tree: names and handles, emails, claude.ai links and absolute home paths.

Scans every text file under ROOT (JSON, .env, logs and notebooks included; .git skipped) and reports each hit as
(path, line, kind), kind in {term, email, session_link, home_path}. Binary files are not scanned; skipped_binaries
lists them for a hand check. The terms (the author's names and handles, one per line) come from the gitignored file
`.release_terms` and are never written into the repository.

    .venv/bin/python scripts/release_check.py [ROOT]     # exit 1 on any finding; prints skipped binaries
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
SESSION = re.compile(r"claude\.ai/")
# /root/... (the pods' root user) names no one and is not flagged
HOME = re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)")
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
TERMS_FILE = ".release_terms"


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str


def _files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(root).parts) and p.name != TERMS_FILE:
            yield p


def is_binary(p: Path) -> bool:
    data = p.read_bytes()
    if b"\x00" in data[:8192]:
        return True
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def skipped_binaries(root: Path) -> list[Path]:
    root = Path(root)
    return [p.relative_to(root) for p in _files(root) if is_binary(p)]


def release_check(root: Path, terms: list[str]) -> list[Finding]:
    root = Path(root)
    pats = [re.compile(re.escape(t), re.IGNORECASE) for t in terms if t.strip()]
    out = []
    for p in _files(root):
        if is_binary(p):
            continue
        rel = str(p.relative_to(root))
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if any(x.search(line) for x in pats):
                out.append(Finding(rel, i, "term"))
            if EMAIL.search(line):
                out.append(Finding(rel, i, "email"))
            if SESSION.search(line):
                out.append(Finding(rel, i, "session_link"))
            if HOME.search(line):
                out.append(Finding(rel, i, "home_path"))
    return out


def load_terms(root: Path) -> list[str]:
    for p in (Path(root) / TERMS_FILE, Path(__file__).resolve().parents[1] / TERMS_FILE):
        if p.exists():
            return [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
    raise SystemExit(f"{TERMS_FILE} not found (one name or handle per line; gitignored)")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[1]
    found = release_check(root, load_terms(root))
    for f in found:
        print(f"{f.path}:{f.line}: {f.kind}")
    bins = skipped_binaries(root)
    print(f"{len(found)} finding(s); {len(bins)} binary file(s) not scanned:")
    for b in bins:
        print(f"  {b}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
