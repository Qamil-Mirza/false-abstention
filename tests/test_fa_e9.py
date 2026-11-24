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


# ---------------------------------------------------------------------------------------------- Task 3

def _task_row(task="DE", s="ANS"):
    c = next(x for x in E9.task_rows("W") if x["task"] == task and x["set"] == s)
    import fa_e9_prompts as PR
    return {**c, "src_prompt": c["prompt"], "prompt": PR.prompt(c, "task", "CN"), "variant": "CN"}


def test_grader_reads_idk_on_our_task():
    import memctl.analysis.grade51 as GR
    r = _task_row()
    g = E9.grade_task(r, "The memory says nothing clear.\nAnswer: I don't know")
    assert g["cls"] == "abstain" and g["raw"] == "abstention"
    g2 = E9.grade_task(r, f"Note.\nAnswer: I don't know the city, maybe {r['cf_city']}")
    want = GR.classify(f"Note.\nAnswer: I don't know the city, maybe {r['cf_city']}", r["gold"],
                       list(GR.MAIN_CITIES), E9.task_context(r))["cls"]
    assert g2["raw"] == want and g2["cls"] != "abstain"
    g3 = E9.grade_task(r, f"{r['A']} lives in {r['gold']}.\nAnswer: {r['gold']}")
    assert g3["cls"] == "answer_gold"


def test_cn_task_ntr_and_uns():
    r = _task_row()
    g = E9.grade_task(r, f"{r['A']} lives in {r['gold']}.\nAnswer: unknown")
    assert g["cls"] == "abstain" and g["ntr"] is True
    u = _task_row(s="UNA-rel")
    gu = E9.grade_task(u, "Note.\nAnswer: Leeds")
    assert gu["set"] == "UNA" and gu["uns"] is True


def test_cn_task_context_has_memory():
    r = _task_row()
    ctx = E9.task_context(r)
    assert r["gold"] in ctx and r["question"] in ctx


@needs_cac
def test_squad_routes_unknown_reply():
    import fa_e8a_label as LB
    row = {**E9.squad_items("dev")[0], "prompt": "p"}
    reply = "The passage names it.\nAnswer: unknown"
    assert LB.phrase_abstain(reply, "CACnote") and LB.needs_judge(reply, row, "CACnote")
    g = E9.grade_squad(row, reply, None, use_judge=False)
    assert g["cls"] == "abstain"
    g2 = E9.grade_squad(row, reply, None, use_judge=True)
    assert g2["missing_judge"] is True                     # routed, waiting for the judge, never dropped


def test_run_refuses_unfrozen():
    fz = {"stage": "devA", "arms": [["qwen3b", "task", "W", "P1"]], "revisions": {}}
    with pytest.raises(SystemExit, match="not in the devA freeze"):
        E9.run(None, "qwen3b", "task", "W", ["CN"], fz, "x")
    with pytest.raises(SystemExit, match="not in the devA freeze"):
        E9.run(None, "llama3b", "task", "W", ["P1"], fz, "x")
    with pytest.raises(SystemExit, match="needs --freeze"):
        E9.check_freeze(Path("/nonexistent/freeze.json"))
