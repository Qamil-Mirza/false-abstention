"""scripts/paper_numbers.py: every README / STATE number resolves from its summary and matches its text."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import paper_numbers as P  # noqa: E402
from selfdoubt.check_numbers import matches  # noqa: E402


def test_every_number_resolves_and_matches():
    ns = P.numbers()
    assert len(ns) >= 50 and len({n["id"] for n in ns}) == len(ns)
    for n in ns:
        v = P.value(n)
        assert matches(n["text"].rstrip("%"), float(v), n["text"].endswith("%")), n


def test_headline_ids():
    by = {n["id"]: n for n in P.numbers()}
    assert by["F27.1"]["text"] == "0.967" and by["F33.1"]["text"] == "0.223" and by["F33.4"]["text"] == "0.441"


def test_manifest_matches_state():
    import json
    if not P.STATE.exists():
        return
    assert json.loads(P.MANIFEST.read_text()) == P.numbers(), "run scripts/paper_numbers.py --write"
