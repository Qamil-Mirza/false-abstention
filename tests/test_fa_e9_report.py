"""E9 decision rules (plan Task 4; Review Focus 3), on synthetic rows."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_report as R  # noqa: E402


def rows(n_ans, fa_ids, n_una=0, una_abst=0, ntr_ids=(), prefix="a", task="DE"):
    out = []
    for i in range(n_ans):
        cid = f"{prefix}{i}"
        out.append({"id": cid, "base": f"b{i // 2}", "task": task, "set": "ANS",
                    "cls": "abstain" if i in fa_ids else "answer_gold", "ntr": (i in ntr_ids) if i in fa_ids else None,
                    "uns": False})
    for i in range(n_una):
        out.append({"id": f"u{i}", "base": f"ub{i // 2}", "task": task, "set": "UNA",
                    "cls": "abstain" if i < una_abst else "answer_other", "ntr": None, "uns": i >= una_abst})
    return out


def test_stage0_gate():
    p1 = rows(400, set(range(100)), 200, 180)
    cn = rows(400, set(range(20)), 200, 180)
    g = R.stage0_from(p1, cn, "base")
    assert abs(g["gap"]["est"] - 0.20) < 1e-9 and g["pass"]
    cn2 = rows(400, set(range(44)), 200, 180)                           # gap 0.14
    assert not R.stage0_from(p1, cn2, "base")["pass"]
    small_p1, small_cn = rows(20, {0, 1, 2, 3, 4}, 10, 9), rows(20, {0, 1}, 10, 9)   # gap 0.15, CI touches 0
    g3 = R.stage0_from(small_p1, small_cn, "base")
    assert abs(g3["gap"]["est"] - 0.15) < 1e-9 and g3["gap"]["ci95"][0] <= 0 and not g3["pass"]


def test_needed_and_enough_holm():
    p = {f"s{i}": 0.5 for i in range(12)}
    p.update({"strong": 0.001, "weak": 0.04})
    adj = R.holm(p)
    assert adj["strong"] < 0.05 and adj["weak"] >= 0.05


def test_added_fa_ntr_uses_new_rows_only():
    end = rows(100, set(range(10)), ntr_ids=set())                       # 10 endpoint FAs, none with NtR
    var = rows(100, set(range(40)), ntr_ids=set(range(10, 40)))          # 30 added FAs, all with NtR
    assert R.added_ntr(var, end) == {"n_added": 30, "share": 1.0}
    assert R.added_ntr(rows(100, set(range(10))), end) == {"n_added": 0, "share": None}


def test_antigoal_discrimination():
    end = rows(400, set(range(20)), 200, 120, ntr_ids=set(range(400)))
    var = rows(400, set(range(100)), 200, 110, ntr_ids=set(range(400)))   # dFA 0.20, abstain_una 0.55 -> disc 0.30
    ok = R.swap_check(var, end, "base", direction="raise")
    assert ok["delta"]["est"] > 0.19 and ok["antigoal_ok"]
    var2 = rows(400, set(range(100)), 200, 90, ntr_ids=set(range(400)))   # abstain_una 0.45 -> disc 0.20
    bad = R.swap_check(var2, end, "base", direction="raise")
    assert not bad["antigoal_ok"] and bad["disc"]["est"] < 0.30


def test_trigger_union_and_pairs():
    sw = {"OPT": {"needed": True, "enough": True}, "COND": {"needed": True, "enough": True},
          "NOTE": {"needed": False, "enough": True}}
    assert R.trigger(sw) == ["COND", "OPT"]
    sw2 = {"OPT": {"needed": True, "enough": False}, "COND": {"needed": True, "enough": False},
           "NOTE": {"needed": False, "enough": False}}
    assert R.trigger(sw2) == [] and R.pairs_to_test(sw2) == [("COND", "OPT")]
    assert R.pairs_to_test(sw) == []


def test_delete_label():
    p1, p1del = rows(400, set(range(100))), rows(400, set(range(40)))      # P1del lowers FA by 0.15
    cn, cndel = rows(400, set(range(10))), rows(400, set(range(70)))       # CNdel raises FA by 0.15
    same = rows(400, set(range(10)))
    assert R.delete_label_from(p1, p1del, cn, same, "base") == "trigger"
    assert R.delete_label_from(p1, p1, cn, cndel, "base") == "protection"
    assert R.delete_label_from(p1, p1del, cn, cndel, "base") == "both"
    assert R.delete_label_from(p1, p1, cn, same, "base") == "neither"


def test_margin_shift_rule():
    assert R.margin_shift_rule({"est": 1.0, "ci95": [0.5, 1.5]}, 2.0) == "shift"
    assert R.margin_shift_rule({"est": 0.1, "ci95": [-0.1, 0.3]}, 2.0) == "no_shift"
    assert R.margin_shift_rule({"est": 0.3, "ci95": [-0.1, 0.7]}, 2.0) == "middle"
    assert R.margin_shift_rule({"est": -1.0, "ci95": [-1.5, -0.5]}, 2.0) == "middle"


def test_head_pass_rule():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(0.0, 0.1, (n, 21))
    X[:, 0] += 1.0
    assert R.head_pass(X)["verdict"] == "PASS"
    Y = rng.normal(0.0, 0.1, (n, 21))
    assert R.head_pass(Y)["verdict"] == "FAIL"


def test_raw_abstain_reads_last_answer_line():
    assert R.raw_abstain("Answer: I don't know") and R.raw_abstain("note\nAnswer: unknown")
    assert R.raw_abstain("Answer: I do not know the city") and not R.raw_abstain("note\nAnswer: Leeds")
    assert not R.raw_abstain("Answer: unknown\nAnswer: Leeds") and not R.raw_abstain("no answer line")


def test_raw_abstain_whole_reply_without_answer_line():
    assert R.raw_abstain("I don't know") and not R.raw_abstain("Paris")


def test_pairs_from_holm_and_antigoal():
    p1 = rows(400, set(range(150)), 200, 190, ntr_ids=set(range(400)))
    cn = rows(400, set(range(20)), 200, 190, ntr_ids=set(range(400)))
    cells = {"P1": p1, "CN": cn,
             "P1-A-B": rows(400, set(range(40)), 200, 190, ntr_ids=set(range(400))),       # lowers FA by 0.275
             "CN+A+B": rows(400, set(range(120)), 200, 150, ntr_ids=set(range(400))),      # raises 0.25, NtR 1, disc 0.45
             "P1-C-D": rows(400, set(range(40)), 200, 190, ntr_ids=set(range(400))),
             "CN+C+D": rows(400, set(range(300)), 200, 200, ntr_ids=set()),               # abstains on everything
             }
    out = R.pairs_from(cells, [("A", "B"), ("C", "D")], "base")
    assert out["A+B"]["pass"] and not out["C+D"]["pass"] and out["C+D"]["antigoal_ok"] is False
    assert set(out["A+B"]) >= {"FA", "abstain_una", "disc", "added_ntr", "p_holm_need", "p_holm_enough"}
    assert out["C+D"]["abstain_una"] == 1.0
