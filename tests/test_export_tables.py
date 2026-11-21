"""scripts/export_tables.py (plan research/plans/2026-11-20-repo-split-and-fa-release.md, Task 4)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import export_tables as X  # noqa: E402


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables")
    files = X.export_tables(ROOT, out)
    return {f.stem: list(csv.DictReader(f.open())) for f in files}


def test_export_roundtrip(tables):
    cache = {}
    n = 0
    for rows in tables.values():
        for r in rows:
            path, ptr = r["source"].split("#", 1)
            doc = cache.setdefault(path, json.loads((ROOT / path).read_text()))
            assert float(r["value"]) == float(X.pointer_get(doc, ptr)), r
            n += 1
    assert n > 100


def test_export_headline(tables):
    e2 = [r for r in tables["e2"] if r["arm"] == "arms/k2_found_zero" and r["metric"] == "release_primary"]
    assert len(e2) == 1 and round(float(e2[0]["value"]), 3) == 0.967
    e7 = {(r["model"], r["prompt"]): float(r["value"]) for r in tables["e7"]
          if r["metric"] == "FA" and r["arm"] == "models"}
    assert round(e7[("qwen3b_base", "P1")], 3) == 0.223 and round(e7[("qwen3b", "P1")], 3) == 0.441
    fa = [r for r in tables["e7"] if r["model"] == "qwen3b_base" and r["prompt"] == "P1" and r["metric"] == "FA"]
    assert fa[0]["ci_lo"] and fa[0]["ci_hi"]


def test_tables_present(tables):
    assert {"e1", "e2", "e3", "e5", "e7", "a1", "a2", "a3", "a4", "edit51", "edit53"} <= set(tables)


def test_pointer_escape():
    doc = {"a/b": {"c~d": [1, 2.5]}}
    rows = X.rows_of(doc, "x.json")
    assert {r["source"] for r in rows} == {"x.json#/a~1b/c~0d/0", "x.json#/a~1b/c~0d/1"}
    assert X.pointer_get(doc, "/a~1b/c~0d/1") == 2.5
