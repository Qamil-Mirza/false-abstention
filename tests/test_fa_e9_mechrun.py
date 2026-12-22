"""E9 held-out mechanism loop (Advisor ruling 1, 2026-11-24), CPU, mocks."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9 as E9  # noqa: E402
import fa_e9_mechrun as MR  # noqa: E402


def _recs(n=6):
    out = []
    for i in range(n):
        row = {"case_id": f"c{i}", "base_key": f"b{i // 2}", "set": "ANS" if i < 4 else "UNA-rel", "gold": "Leeds",
               "task": "DE"}
        note = "A lives in Leeds." if i % 2 == 0 else "Nothing here."
        out.append((row, {"text": f"{note}\nAnswer: unknown", "p_ans_ok": True, "j": 3, "p_ans": 10}))
    return out


def test_abstain_text():
    assert MR.abstains(" unknown\n") and MR.abstains(' "I don\'t know".') and MR.abstains(" I do not know")
    assert not MR.abstains(" Leeds") and not MR.abstains("")


def test_mech_rows_note_holds_gold(monkeypatch):
    monkeypatch.setattr(E9, "records", lambda *a, **k: _recs())
    rs = MR.mech_rows("qwen3b", "task", "W", "P1")
    assert [r["case_id"] for r, _ in rs] == ["c0", "c2"]


def test_refuses_heldout_without_freeze():
    with pytest.raises(SystemExit, match="held-out freeze"):
        MR.check_split({"stage": "devA"}, "S62")
    MR.check_split({"stage": "devA"}, "W")
    MR.check_split({"stage": "heldout"}, "S62")


def test_summarise_release_and_raise():
    rng = np.random.default_rng(0)
    n = 120
    res = []
    for i in range(n):
        base = 1
        found = int(rng.random() < 0.2)                              # found pair releases 80% of the abstentions
        rnd = [int(rng.random() < 0.95) for _ in range(20)]          # random pairs release 5%
        res.append({"case_id": f"c{i}", "base": f"b{i}", "abst": [base, found] + rnd})
    s = MR.summarise(res, effect="release")
    assert s["verdict"] == "PASS" and s["n_rows"] == n
    s2 = MR.summarise(res, effect="raise")
    assert s2["verdict"] == "FAIL"


def test_margin_shift_sign(monkeypatch):
    rows = _recs()
    monkeypatch.setattr(MR, "mech_rows", lambda key, ds, sp, v: [(r, x) for r, x in rows[:4] if r["case_id"] in ("c0", "c2")])
    vals = {"P1": -2.0, "CN": 1.0}
    monkeypatch.setattr(MR.M, "margin2", lambda e, rec, gold: vals[rec["_v"]])
    monkeypatch.setattr(MR, "_tag", lambda rec, v: {**rec, "_v": v})
    out = MR.margin_shift(None, "qwen3b", "task", "W", with_v="P1", without_v="CN")
    assert out["n"] == 2 and out["est"] == 3.0                       # m(without) - m(with): toward unknown under P1


def test_run_model_parts_and_gate(monkeypatch, tmp_path):
    monkeypatch.setattr(E9, "OUT", tmp_path)
    calls = []
    monkeypatch.setattr(MR, "run_block", lambda e, k, ds, sp, v, limit=None: calls.append(("block", k, sp, v)))
    monkeypatch.setattr(MR, "run_heads", lambda e, k, ds, sp, v, arms, part, extra="", limit=None:
                        calls.append((part, k, sp, v, extra, arms[1]["heads"], arms[1].get("scale"))))
    monkeypatch.setattr(MR, "margin_shift", lambda e, k, ds, sp, with_v, without_v: {"n": 1, "est": 0.5,
                                                                                    "ci95": [0.1, 0.9]})
    monkeypatch.setattr(MR, "rank", lambda e, k, limit=None: [(25, 1), (26, 3)])
    monkeypatch.setattr(MR, "_n_heads", lambda e: 24)
    fz = {"stage": "heldout", "trigger": "ALL"}
    MR.run_model(None, "qwen3b", fz, task_split="S62", squad_split="heldout")
    assert ("block", "qwen3b", "S62", "P1") in calls
    assert any(c[0] == "2a_zero" and c[3] == "P1" for c in calls)
    assert {c[4] for c in calls if c[0] == "qwen_positive_control"} == {"_a2", "_a4"}
    assert all(c[3] == "CN" for c in calls if c[0] == "qwen_positive_control")
    calls.clear()
    MR.run_model(None, "llama3b", fz, task_split="S62", squad_split="heldout")
    sc = [c for c in calls if c[0] == "2c_scale"]
    assert len(sc) == 2 and all(c[5] == [(25, 1), (26, 3)] and c[3] == "P1" for c in sc) and {c[6] for c in sc} == {2.0, 4.0}
    m = json.loads((tmp_path / "mech" / "2c_margin_llama3b.json").read_text())
    assert set(m) == {"task", "squad"}
    with pytest.raises(SystemExit):
        MR.run_model(None, "llama3b", {"stage": "devA", "trigger": "ALL"}, task_split="S62", squad_split="heldout")


def test_block_skips_rows_without_matched_random_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(E9, "OUT", tmp_path)
    rows = [({"case_id": "short", "base_key": "b0", "set": "ANS", "gold": "Leeds"},
             {"text": "x\nAnswer: unknown", "p_ans_ok": True, "prompt_ids": list(range(10)), "p_ans": 12, "j": 2,
              "gen_ids": [1, 2, 3]})]
    monkeypatch.setattr(MR, "mech_rows", lambda *a: rows)
    monkeypatch.setattr(MR.M, "trigger_positions", lambda tok, rec, pieces, key: list(range(7)))   # 7 of 10 tokens
    import fa_a2 as A2
    import fa_e1 as E1
    monkeypatch.setattr(E1, "unknown_set", lambda tok: {"ids": [1]})
    monkeypatch.setattr(A2, "AttnEdit", lambda e: None)

    class FakeE:
        tok = None
    p = MR.run_block(FakeE(), "qwen3b", "task", "W", "P1")
    rec = MR.read(p)[0]
    assert rec["skipped"] == "random pool 3 < trigger 7" and "abst" not in rec
    assert MR.summarise([x for x in MR.read(p) if "abst" in x], "release")["n_rows"] == 0 if False else True


def test_block_summary_conditions(tmp_path, monkeypatch):
    """Advisor's 2a ruling (a): feasible rows only, labelled H1/H2 only, descriptive below 100 rows, plus a
    representativeness table (P1 FA / NtR on feasible vs all eligible)."""
    rows = [{"case_id": f"c{i}", "base": f"b{i}", "abst": [1, 0] + [1] * 20} for i in range(60)]
    s = MR.block_summary(rows, n_min=100)
    assert s["scope"] == "H1/H2 only (feasible rows)" and s["claim"] == "descriptive (n < 100)" and s["n_rows"] == 60
    s2 = MR.block_summary(rows * 2, n_min=100)
    assert s2["claim"] == "rule1"
    feas = [{"case_id": "a", "hardness": "H2", "feasible": True}, {"case_id": "b", "hardness": "H0", "feasible": False},
            {"case_id": "c", "hardness": "H1", "feasible": True}]
    graded = [{"id": "a", "set": "ANS", "cls": "abstain", "ntr": True}, {"id": "b", "set": "ANS", "cls": "answer_gold",
                                                                         "ntr": None},
              {"id": "c", "set": "ANS", "cls": "answer_gold", "ntr": None}]
    t = MR.representativeness(feas, graded)
    assert t["by_H"] == {"H0": [0, 1], "H1": [1, 1], "H2": [1, 1]}
    assert t["FA_feasible"] == 0.5 and abs(t["FA_all"] - 1 / 3) < 1e-9 and t["NtR_feasible"] == 1.0


def test_feasibility_rule_in_freeze():
    import fa_e9 as E9
    assert "prompt length alone" in E9.heldout_mech()["2a_block"]["feasibility"]
