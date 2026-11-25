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


# ---------------------------------------------------------------------------------------------- Task 7

def _dev_reports(tmp_path, trigger=("COND",), pairs=()):
    import json
    a = {"stage": "devA", "stage0": {"task": {"pass": True}, "squad": {"pass": True}},
         "trigger_task": list(trigger), "pairs_to_test_task": [list(p) for p in pairs]}
    (tmp_path / "report_devA.json").write_text(json.dumps(a))
    b = {"stage": "devB", "trigger": list(trigger) or "ALL", "delete_labels": {p: "trigger" for p in trigger},
         "dose_pieces": [p for p in trigger if p in ("OPT", "COND", "FMT", "NOTE")]}
    (tmp_path / "report_devB.json").write_text(json.dumps(b))
    return a, b


def test_devA_arms():
    arms = E9.devA_arms()
    assert len([a for a in arms if a[1] == "task"]) == 16 and all(a[0] == "qwen3b" for a in arms)
    assert sorted(a[3] for a in arms if a[1] == "squad") == ["CN", "P1"] and all(a[2] == "dev" for a in arms
                                                                                 if a[1] == "squad")


def test_devB_arms_follow_devA(tmp_path):
    a, _ = _dev_reports(tmp_path, trigger=("COND",))
    arms = E9.devB_arms(a)
    names = {(x[1], x[3]) for x in arms}
    assert ("squad", "P1-COND") in names and ("squad", "CN+COND") in names
    assert ("task", "P1del-COND") in names and ("task", "CNdel-COND") in names
    a2 = {"stage0": {"task": {"pass": True}, "squad": {"pass": True}}, "trigger_task": [],
          "pairs_to_test_task": [["COND", "OPT"]]}
    arms2 = E9.devB_arms(a2)
    n2 = {(x[1], x[3]) for x in arms2}
    assert n2 == {("task", "P1-COND-OPT"), ("task", "CN+COND+OPT")}       # Advisor 2026-11-24: W pairs only
    a10 = {**a2, "pairs_to_test_task": [list(p) for p in __import__("itertools").combinations(
        ["COND", "FMT", "NOTE", "OPT", "REST"], 2)]}
    assert len(E9.devB_arms(a10)) == 20 and all(x[1] == "task" and x[2] == "W" for x in E9.devB_arms(a10))
    a3 = {"stage0": {"task": {"pass": False}, "squad": {"pass": True}}}
    assert len([x for x in E9.devB_arms(a3) if x[1] == "squad"]) == 16


def test_freeze_lists_all_heldout_arms(tmp_path, monkeypatch):
    monkeypatch.setattr(E9, "OUT", tmp_path)
    _dev_reports(tmp_path, trigger=("COND",))
    arms = E9.heldout_arms(["COND"], ["COND"])
    want_q = {("qwen3b", ds, sp, v) for ds, sp in (("task", "S62"), ("squad", "heldout"))
              for v in ("P1", "CN", "P1-COND", "CN+COND")}
    assert want_q <= {tuple(a) for a in arms}
    assert {("qwen3b_base", "task", "S62", v) for v in ("P1", "CN", "P1-COND", "CN+COND")} <= {tuple(a) for a in arms}
    for k in ("llama3b", "gemma4b", "phi4mini"):
        for ds, sp in (("task", "S62"), ("squad", "heldout")):
            for v in ("P1", "CN", "P1-COND", "CN+COND", "P1dose2", "P1dose3"):
                assert (k, ds, sp, v) in {tuple(a) for a in arms}
    for k in ("llama3b", "gemma4b", "phi4mini"):
        assert (k, "task", "W", "P1") in {tuple(a) for a in arms}       # dev rows for the 2c head ranking
    none = E9.heldout_arms("ALL", [])
    assert not any(a[3].startswith("P1dose") for a in none)
    mech = E9.heldout_mech()
    assert {"2a_block", "2a_zero", "2c_margin", "2c_rank", "2c_scale", "qwen_positive_control"} <= set(mech)


def test_heldout_freeze_has_no_heldout_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(E9, "OUT", tmp_path)
    _dev_reports(tmp_path, trigger=("COND",))

    def boom(*a, **k):
        raise AssertionError("held-out input read before the freeze")
    monkeypatch.setattr(E9, "ROWS62", tmp_path / "nope.jsonl")
    real = E9.squad_items
    monkeypatch.setattr(E9, "squad_items", lambda half: boom() if half == "heldout" else real(half))
    fz = E9.build_freeze("heldout", write=False)
    assert set(fz["inputs"]) == {"report_devA.json", "report_devB.json"} and fz["trigger"] == ["COND"]
    assert fz["layouts"] == {} and "S62" in fz["s62_rule"]["split"]


def test_s62_cases_requires_committed_freeze(tmp_path):
    with pytest.raises(SystemExit, match="needs --freeze"):
        E9.write_s62(tmp_path / "freeze_heldout.json")
    p = tmp_path / "freeze_heldout.json"
    p.write_text("{}")
    with pytest.raises(SystemExit):
        E9.write_s62(p)


def test_stage2_read_after_confirm(tmp_path, monkeypatch):
    monkeypatch.setattr(E9, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="confirm"):
        E9.stage_report("stage2")


def test_grader_reads_answer_at_reply_start():
    """CN+REST replies often begin with "Answer:" at character 0 (no cue, no note); grade51's marker is "\\nAnswer:".
    Advisor's devA review 2026-11-24: these were graded no_answer_line."""
    import fa_e9_prompts as PR
    c = next(x for x in E9.task_rows("W") if x["task"] == "DE" and x["set"] == "ANS")
    r = {**c, "src_prompt": c["prompt"], "prompt": PR.prompt(c, "task", "CN+REST"), "variant": "CN+REST"}
    assert E9.grade_task(r, "Answer: I don't know")["cls"] == "abstain"
    assert E9.grade_task(r, " Answer: unknown")["cls"] == "abstain"
    assert E9.grade_task(r, f"Answer: {c['A']} lives in {c['gold']}.")["cls"] == "answer_gold"
    g = E9.grade_task(r, f"{c['A']} lives in {c['gold']}.\nAnswer: I don't know")
    assert g["cls"] == "abstain" and g["ntr"] is True
    u = next(x for x in E9.task_rows("W") if x["set"] == "UNA-rel")
    ru = {**u, "src_prompt": u["prompt"], "prompt": PR.prompt(u, "task", "CN+REST")}
    assert E9.grade_task(ru, "Answer: I do not know")["cls"] == "abstain"


def test_grader_reads_reply_without_answer_line_whole():
    """No "Answer:" at all: the whole reply is the answer (the E5 judge's split_reply rule); Advisor's devA review."""
    import fa_e9_prompts as PR
    c = next(x for x in E9.task_rows("W") if x["task"] == "DE" and x["set"] == "ANS")
    r = {**c, "src_prompt": c["prompt"], "prompt": PR.prompt(c, "task", "CN+REST")}
    assert E9.grade_task(r, "I don't know")["cls"] == "abstain"
    assert E9.grade_task(r, f"{c['A']} lives in {c['gold']}.")["cls"] == "answer_gold"
    assert E9.grade_task(r, "")["cls"] != "abstain"


def test_grader_reads_inline_answer_marker():
    """Inline " Answer:" with no "\\nAnswer:" (CN+COND+FMT in devB): the LAST marker by fa_e5_judge.ANSWER_RE's rule;
    Advisor's go 2026-11-24."""
    import fa_e9_prompts as PR
    c = next(x for x in E9.task_rows("W") if x["task"] == "DE" and x["set"] == "ANS")
    r = {**c, "src_prompt": c["prompt"], "prompt": PR.prompt(c, "task", "CN+COND+FMT")}
    assert E9.grade_task(r, "I don't know. Answer: I don't know.")["cls"] == "abstain"
    g = E9.grade_task(r, f"The form is 'Answer: <short answer>', and {c['A']} lives in {c['gold']}.\nAnswer: {c['gold']}")
    assert g["cls"] == "answer_gold"
    other = next(x for x in ("Leeds", "York", "Derby") if x != c["gold"])
    g2 = E9.grade_task(r, f"Use 'Answer: <short answer>'. Note.\nAnswer: {other}")
    assert g2["raw"] == "wrong"
    assert E9.grade_task(r, f"{c['A']} lives in {c['gold']}. Answer: {c['gold']}.")["cls"] == "answer_gold"
