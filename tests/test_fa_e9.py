"""E9 data, runner, grading, freezes (plan Tasks 2, 3, 7)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9 as E9  # noqa: E402

needs_cac = pytest.mark.skipif(not (ROOT / "cache/fa_e8a/squad.json").exists(),
                               reason="needs the Commit-Abstain files (scripts/fa_e8a.py fetch)")


@needs_cac
def test_a3_questions_dropped():
    import fa_a3 as A3
    qids = {r["squad_id"] for r in A3.read_slice()}
    for half in ("dev", "heldout"):
        items = E9.squad_items(half)
        assert items and not any(r["case_id"].split(":", 1)[1] in qids for r in items)
        assert [r["case_id"] for r in items] == sorted(r["case_id"] for r in items)


@needs_cac
def test_overlap_counts_recorded():
    ov = E9.a3_overlap()
    got = {h: (ov[h]["questions"], ov[h]["passages"]) for h in ("dev", "heldout")}
    assert all(isinstance(x, int) for v in got.values() for x in v)
    assert got == {"dev": (13, 75), "heldout": (7, 85)}, f"spec 13/75 and 7/85; got {got}"
    assert ov["dev"]["passage_only_kept"] == 62 and ov["heldout"]["passage_only_kept"] == 78


@needs_cac
def test_squad_halves_sizes():
    assert len(E9.squad_items("dev")) == 500 - 13 and len(E9.squad_items("heldout")) == 500 - 7


def test_s62_requires_freeze(monkeypatch, tmp_path):
    monkeypatch.setattr(E9, "ROWS62", tmp_path / "rows62.jsonl")
    with pytest.raises(SystemExit, match="seed 62"):
        E9.task_rows("S62")
    with pytest.raises(ValueError):
        E9.task_rows("S61")


def test_w_rows():
    rs = E9.task_rows("W")
    assert len(rs) == 750 and all(r["split"] == "W" for r in rs)
