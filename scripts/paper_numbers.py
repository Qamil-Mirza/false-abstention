#!/usr/bin/env python
"""The false-abstention paper's numbers, one per line, from the source tags in research/STATE.md (F26 onward).

Each number in STATE.md carries `<!-- src: <summary>#<JSON pointer> -->`. This script lists them with an ID, and
prints any one number read from its summary (no model call, no per-row outputs needed):

    .venv/bin/python scripts/paper_numbers.py            # the table: id, finding, number, summary#pointer
    .venv/bin/python scripts/paper_numbers.py F33.2      # prints that number, recomputed from its summary
    .venv/bin/python scripts/paper_numbers.py --markdown # the README reproduce table
    .venv/bin/python scripts/paper_numbers.py --write    # refresh results/paper_numbers.json from STATE.md

`python -m selfdoubt.check_numbers research/STATE.md` checks every tag at once. The summaries themselves are rebuilt
from per-row outputs by each experiment's report script (REPRODUCE.md); those outputs ship as checksummed tarballs.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfdoubt.check_numbers import TAG_RE, resolve_pointer  # noqa: E402

STATE = ROOT / "research/STATE.md"
MANIFEST = ROOT / "results/paper_numbers.json"     # the same list, committed, for trees without research/ (release)
FIRST_FA = 26


def numbers(state: Path = STATE) -> list[dict]:
    """From research/STATE.md when present, else from results/paper_numbers.json."""
    if not Path(state).exists():
        return json.loads(MANIFEST.read_text())
    out = []
    for line in state.read_text().splitlines():
        m = re.match(r"^\| F(\d+) \|", line)
        if not m or int(m.group(1)) < FIRST_FA:
            continue
        f = int(m.group(1))
        for i, t in enumerate(TAG_RE.finditer(line), 1):
            out.append({"id": f"F{f}.{i}", "finding": f"F{f}", "text": t.group("num") + t.group("pct"),
                        "file": t.group("file"), "pointer": t.group("ptr")})
    return out


def value(n: dict, root: Path = ROOT):
    p = root / n["file"]
    if not p.exists():
        raise SystemExit(f"{n['file']} is missing: restore it from the release tarballs (README, 'Data')")
    return resolve_pointer(json.loads(p.read_text()), n["pointer"])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ns = numbers()
    if argv and argv[0] == "--write":
        MANIFEST.write_text(json.dumps(ns, indent=1) + "\n")
        print(f"{len(ns)} numbers -> {MANIFEST.relative_to(ROOT)}")
        return 0
    if argv and argv[0] == "--markdown":
        print("| ID | Finding | Number | Command | Reads |")
        print("|---|---|---|---|---|")
        for n in ns:
            print(f"| {n['id']} | {n['finding']} | {n['text']} | `python scripts/paper_numbers.py {n['id']}` | "
                  f"`{n['file']}#{n['pointer']}` |")
        return 0
    if argv:
        hit = [n for n in ns if n["id"] == argv[0]]
        if not hit:
            raise SystemExit(f"no number {argv[0]}; run without arguments for the list")
        print(value(hit[0]))
        return 0
    for n in ns:
        print(f"{n['id']}\t{n['text']}\t{n['file']}#{n['pointer']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
