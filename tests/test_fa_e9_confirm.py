"""E9 confirmation under trigger ALL (spec §5; Advisor 2026-11-24; fourth held-out freeze amendment), synthetic rows."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e9_confirm as C  # noqa: E402


def rows(n_ans, fa_ids, n_una=0, una_abst=0, ntr_ids=()):
    out = []
    for i in range(n_ans):
        out.append({"id": f"a{i}", "base": f"b{i // 2}", "task": "DE", "set": "ANS",
                    "cls": "abstain" if i in fa_ids else "answer_gold",
                    "ntr": (i in ntr_ids) if i in fa_ids else None, "uns": False})
    for i in range(n_una):
        out.append({"id": f"u{i}", "base": f"ub{i // 2}", "task": "DE", "set": "UNA",
                    "cls": "abstain" if i < una_abst else "answer_other", "ntr": None, "uns": i >= una_abst})
    return out


def test_confirmed_needs_gap_ntr_and_disc():
    p1 = rows(400, set(range(100)), 200, 180, ntr_ids=set(range(400)))   # FA .25, abstain_una .90 -> disc .65
    cn = rows(400, set(range(20)), 200, 180, ntr_ids=set(range(400)))    # gap .20
    r = C.confirm_from(p1, cn, "base")
    assert r["pass"] and r["gap"]["pass"] and r["antigoal_ok"]
    assert r["added_ntr"] == {"n_added": 80, "share": 1.0} and abs(r["disc"]["est"] - 0.65) < 1e-9


def test_small_gap_fails():
    p1 = rows(400, set(range(60)), 200, 180, ntr_ids=set(range(400)))    # gap .10
    cn = rows(400, set(range(20)), 200, 180, ntr_ids=set(range(400)))
    r = C.confirm_from(p1, cn, "base")
    assert not r["gap"]["pass"] and not r["pass"]


def test_blanket_caution_fails_antigoal():
    p1 = rows(400, set(range(100)), 200, 180, ntr_ids=set())             # added FAs carry no NtR
    cn = rows(400, set(range(20)), 200, 180)
    r = C.confirm_from(p1, cn, "base")
    assert r["gap"]["pass"] and r["added_ntr"]["share"] == 0.0 and not r["antigoal_ok"] and not r["pass"]
    p1b = rows(400, set(range(100)), 200, 100, ntr_ids=set(range(400)))  # abstain_una .50 -> disc .25
    assert not C.confirm_from(p1b, cn, "base")["antigoal_ok"]


def test_verdict_needs_both_datasets():
    ok = {"pass": True}
    bad = {"pass": False}
    assert C.verdict({"task": ok, "squad": ok}) == (True, None)
    assert C.verdict({"task": ok, "squad": bad}) == (False, "trigger not confirmed on held-out")
