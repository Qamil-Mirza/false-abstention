#!/usr/bin/env python
"""Check that every file pinned by path in a runs/*/freeze.json still has its pinned sha256.

A pin is a JSON key that names a file (it contains "/" or ends in .py / .sh / .json / .jsonl) with a 64-hex value.
Pins that name no path (prompt concatenations, tokenizer ids, judge prompt text) are not files and are not checked.
A pinned code file (.py / .sh) that is missing is an error; a missing data file is skipped (run data is gitignored
and ships in tarballs). Pins under a "spec_files" key record which plan / contract text an experiment ran under; no
check_freeze reads them, and a later approved edit of that document is allowed. They are reported apart
(provenance_changes), not as failures.

    .venv/bin/python scripts/verify_freezes.py [ROOT]     # exit 1 on any mismatch
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repin  # noqa: E402  (REPIN.md re-pins on the release tree; none on main)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
CODE = (".py", ".sh")


def is_path(key: str) -> bool:
    return "/" in key or key.endswith(CODE + (".json", ".jsonl"))


def pins(fz: dict, spec: bool = False) -> list[tuple[str, str]]:
    """(path, sha) for every path-keyed sha in one freeze: enforced pins, or (spec=True) the spec_files records."""
    out = []

    def walk(x, in_spec=False):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(v, str) and HEX64.match(v) and is_path(k) and in_spec == spec:
                    out.append((k, v))
                walk(v, in_spec or k == "spec_files")
        elif isinstance(x, list):
            for v in x:
                walk(v, in_spec)
    walk(fz)
    return out


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_freezes(root: Path) -> list[str]:
    """One message per pinned file whose sha256 differs (or a missing pinned code file); [] when all match."""
    root = Path(root)
    msgs = []
    for fz_p in sorted(root.glob("runs/*/freeze.json")):
        fz = json.loads(fz_p.read_text())
        for rel, sha in pins(fz):
            p = root / rel
            if not p.exists():
                if rel.endswith(CODE):
                    msgs.append(f"{fz_p.relative_to(root)}: {rel} is missing")
                continue
            got = sha_file(p)
            if got not in repin.allowed_shas(sha, root / "REPIN.md"):
                msgs.append(f"{fz_p.relative_to(root)}: {rel} sha256 {got[:12]} != pinned {sha[:12]}")
    return msgs


def provenance_changes(root: Path) -> list[str]:
    """spec_files documents edited since their freeze (informational)."""
    root = Path(root)
    out = []
    for fz_p in sorted(root.glob("runs/*/freeze.json")):
        for rel, sha in pins(json.loads(fz_p.read_text()), spec=True):
            p = root / rel
            if p.exists() and sha_file(p) != sha:
                out.append(f"{fz_p.relative_to(root)}: spec {rel} edited since the freeze (pinned {sha[:12]})")
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[1]
    msgs = verify_freezes(root)
    for m in msgs:
        print(m)
    for m in provenance_changes(root):
        print("info:", m)
    n = sum(len(pins(json.loads(p.read_text()))) for p in sorted(root.glob("runs/*/freeze.json")))
    print(f"{n} path pins checked; {len(msgs)} problem(s)")
    return 1 if msgs else 0


if __name__ == "__main__":
    sys.exit(main())
