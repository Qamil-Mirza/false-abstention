"""A1: note features and positions on hand-built rows (scripts/fa_a1.py)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_a1 as A  # noqa: E402


def test_note_features():
    f = A.note_features("Paul lived in York on 2023/03/02 (Thu), later moved to Leeds. Answer: unknown", "Leeds")
    assert f["note_cities_2plus"] and f["note_date"] and f["note_moved_later"] and f["note_holds_gold"]
    g = A.note_features("Kate lives in Leeds. Answer: Leeds", "Leeds")
    assert not g["note_cities_2plus"] and not g["note_date"] and not g["note_moved_later"]
    assert A.note_features("unknown", "Leeds")["note_empty"]


def test_position_thirds():
    assert A.position({"facts": list("abcdef"), "core_fact_indices": [0, 2]}) == "early"
    assert A.position({"facts": list("abcdef"), "core_fact_indices": [3, 5]}) == "middle"
    assert A.position({"facts": list("abcdef"), "core_fact_indices": [5]}) == "late"


def test_cities_and_wilson():
    assert A.cities("Leeds or York") == {"Leeds", "York"} and A.cities("Caerdydd") == {"Cardiff"}
    lo, hi = A.wilson(5, 10)
    assert lo < 0.5 < hi and A.wilson(0, 0) == [None, None]
