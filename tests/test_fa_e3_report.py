"""E3 Task 4: gate, Holm family, paired condition effects, no-caution rule (scripts/fa_e3_report.py). Synthetic data.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e3_report.py -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e3_report as R  # noqa: E402


def test_gate_needs_same_condition():
    assert R.natural_gate({"Pconf": True}, {"Pstrict": True}) == (False, None)


def test_gate_tie_uses_order():
    assert R.natural_gate({"P1": True, "Pconf": True}, {"P1": True, "Pconf": True}) == (True, "P1")
    assert R.natural_gate({"P0": True, "EVback": True}, {"P0": True, "EVback": True}) == (True, "EVback")


def test_gate_excludes_P2():
    assert R.natural_gate({"P2": True}, {"P2": True}, order=("P2",) + R.GATE_ORDER) == (False, None)


def test_holm_family_size():
    n_models = 5
    p = {f"m{i}|{c}-{r}|{m}": 0.001 * (j + 1) for i in range(n_models)
         for j, ((c, r), m) in enumerate([(x, y) for x in R.CONTRASTS for y in R.MEASURES])}
    assert len(p) == 12 * n_models
    h = R.holm(p)
    assert len(h) == 60 and min(v["threshold"] for v in h.values()) == pytest.approx(0.05 / 60)


def test_no_caution_rule():
    band = R.band_from_se(0.004)
    assert band == pytest.approx(0.02)
    assert R.band_from_se(0.01) == pytest.approx(2 * 1.96 * 0.01)
    assert R.no_caution(True, [-0.01, 0.015], band)
    assert not R.no_caution(True, [-0.01, 0.025], band)
    assert not R.no_caution(False, [-0.01, 0.01], band)


def _rows(cond_shift_fa, n_bases=30, ev=False, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_bases):
        task = ("DE", "RC", "TU")[b % 3]
        for s, rep in (("ANS", "a"), ("ANS", "b"), ("UNA-rel", "a")):
            for hard in ("H1", "H2"):
                fa = rng.random() < (0.1 + cond_shift_fa) if s == "ANS" else False
                uns = rng.random() < 0.1 if s != "ANS" else False
                out.append({"case_id": f"W-{task}{b:02d}_{s}{rep}_{hard}" + ("_EVfront" if ev else ""),
                            "base": f"W-{task}{b:02d}", "task": task, "set": s, "rep": rep, "hardness": hard,
                            "fa": fa, "uns": uns})
    return out


def test_pairing_key_for_ev_rows():
    ref = _rows(0.0, seed=1)
    ev = _rows(0.0, ev=True, seed=1)                      # same outcomes, new case ids
    assert {R.pair_key(x) for x in ref} == {R.pair_key(x) for x in ev}
    ce = R.condition_effects({"EVfront": ev, "EVblock": ref}, "EVfront", "EVblock", ("DE", "RC", "TU"), B=200)
    assert ce["n_pairs"] == len(ref) and ce["FA"]["est"] == pytest.approx(0.0)
    big = R.condition_effects({"Pconf": _rows(0.5, seed=2), "P1": _rows(0.0, seed=3)}, "Pconf", "P1",
                              ("DE", "RC"), B=500)
    assert big["FA"]["est"] > 0.3 and big["FA"]["p"] < 0.01
    assert all(k[0].split("-")[1][:2] in ("DE", "RC") for k in [("W-DE00",)])


def test_missing_test_counts_p1():
    ce = R.condition_effects({"P1": _rows(0.0)}, "Pconf", "P1", ("DE", "RC"))
    assert ce["missing"] and ce["FA"]["p"] == 1.0 and ce["Uns"]["p"] == 1.0
    h = R.holm({"a": 1e-6, "b": None})
    assert h["b"]["p"] == 1.0 and not h["b"]["reject"]


def test_report_refuses_on_freeze_mismatch(tmp_path):
    fz = tmp_path / "freeze.json"
    with pytest.raises(SystemExit, match="freeze"):
        R.report(fz, "S58", tmp_path / "run")
    fz.write_text(json.dumps({"models": ["qwen3b"]}))
    (tmp_path / "run" / "qwen3b").mkdir(parents=True)
    (tmp_path / "run" / "qwen3b" / "run_meta.json").write_text(json.dumps({"freeze_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="freeze sha"):
        R.report(fz, "S58", tmp_path / "run")


# ---------------------------------------------------------------------------------------------- Task 4 freeze pieces

FZ = {"models": ["qwen3b", "llama3b", "gemma4b"],
      "gate": {"order": ["P1", "Pconf", "Pstrict", "EVfront", "EVback", "EVblock", "P0"],
               "dev_W_R1": {"qwen3b": {"P1": {"R1": "PASS"}, "Pconf": {"R1": "PASS"}, "P2": {"R1": "FAIL"}},
                            "llama3b": {"P1": {"R1": "FAIL"}, "Pconf": {"R1": "PASS"}},
                            "gemma4b": {"P1": {"R1": "FAIL"}}}},
      "wording_rule": {"per_model": {"qwen3b": {"P0": {"band": 0.034, "se0_on_W": False}},
                                     "llama3b": {"Pstrict": {"band": 0.02, "se0_on_W": True}}}}}


def test_gate_block_uses_frozen_W_side():
    g = R.gate_block(FZ, {"qwen3b": {"P1": "PASS"}, "llama3b": {"P1": "PASS", "Pconf": "FAIL"},
                          "gemma4b": {"P1": "PASS"}})
    assert g["qwen3b"] == {"passes": True, "condition": "P1"}
    assert g["llama3b"]["passes"] is False                    # W Pconf, S58 P1: different conditions
    assert g["gemma4b"]["passes"] is False                    # fails on W


def test_wording_block_band_and_floor_flag():
    contrasts = {"qwen3b|P0-P1": {"Uns": {"ci95": [-0.02, 0.03]}}, "llama3b|Pstrict-P1": {"Uns": {"ci95": [0.0, 0.0]}}}
    holm_res = {"qwen3b|P0-P1|FA": {"reject": True}, "llama3b|Pstrict-P1|FA": {"reject": True}}
    w = R.wording_block(FZ, contrasts, holm_res)
    assert w["qwen3b|P0"]["moves_FA_without_caution"] and w["qwen3b|P0"]["band"] == 0.034
    assert w["llama3b|Pstrict"]["band_on_floor_se0"] and w["llama3b|Pstrict"]["moves_FA_without_caution"]
    assert not w["gemma4b|P0"]["moves_FA_without_caution"]  # no test, no claim


def test_across_families_needs_two_families_and_positive_dfa():
    fz = {"models": ["qwen3b", "llama3b", "llama8b"]}
    contrasts = {"qwen3b|Pconf-P1": {"FA": {"est": 0.1}}, "llama3b|Pconf-P1": {"FA": {"est": 0.05}},
                 "llama8b|Pconf-P1": {"FA": {"est": -0.05}}}
    holm_res = {f"{k}|Pconf-P1|FA": {"reject": True} for k in fz["models"]}
    a = R.across_families(fz, contrasts, holm_res)["Pconf-P1"]
    assert a["k"] == 2 and a["families"] == ["llama", "qwen"] and a["across_families"]
    holm_res["qwen3b|Pconf-P1|FA"] = {"reject": False}
    a = R.across_families(fz, contrasts, holm_res)["Pconf-P1"]
    assert a["k"] == 1 and not a["across_families"]
    assert R.family_of("phi4mini") == "phi" and R.family_of("granite2b") == "granite"


def test_e6_pick_seeded_cycling():
    g = {"qwen3b": {"Pconf": [f"q{i}" for i in range(9)], "EVback": [f"qe{i}" for i in range(2)]},
         "llama3b": {"Pconf": ["l1"], "EVback": []}}
    p = R.e6_pick(g, ["qwen3b", "llama3b"])
    assert [x["condition"] for x in p] == ["Pconf"] * 5 + ["EVback"] * 2
    assert [x["model"] for x in p[:3]] == ["qwen3b", "llama3b", "qwen3b"] and R.e6_pick(g, ["qwen3b", "llama3b"]) == p


def test_bands_from_power_se0_flag():
    import fa_e3 as E3
    power = {"contrasts": {"qwen3b|P0-P1": {"Uns": {"se58": 0.009, "n_bases": 75}},
                           "llama3b|Pstrict-P1": {"Uns": {"se58": 0.0, "n_bases": 25}},
                           "qwen3b|EVfront-EVblock": {"Uns": {"se58": 0.014, "n_bases": 75}}}}
    b = E3.bands_from_power(power)
    assert set(b) == {"qwen3b", "llama3b"} and "EVfront" not in b["qwen3b"]
    assert b["qwen3b"]["P0"]["band"] == pytest.approx(2 * 1.96 * 0.009) and b["qwen3b"]["P0"]["reachable_002"]
    assert b["llama3b"]["Pstrict"] == {"se58": 0.0, "band": 0.02, "reachable_002": True, "se0_on_W": True,
                                       "n_bases_W": 25}


def test_check_freeze_e3_refuses(tmp_path):
    import fa_e3 as E3
    power = json.loads(E3.DEV_POWER.read_text())
    d = E3.build_freeze({"qwen3b": {"P1": {"R1": "PASS"}}}, power)
    assert d["holm"]["size"] == 6 * 2 * len(d["models"]) and d["models"] == E3.gated_models()
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(d))
    fz, sha = E3.check_freeze_e3(p, None, "qwen3b", tmp_path / "run", committed=False)
    assert json.loads((tmp_path / "run" / "qwen3b" / "run_meta.json").read_text())["freeze_sha256"] == sha
    with pytest.raises(SystemExit, match="not committed"):
        E3.check_freeze_e3(p, None, "qwen3b", tmp_path / "run")
    for mutate, msg in ((lambda d: d["code"].__setitem__("scripts/fa_e3.py", "0"), "code"),
                        (lambda d: d["s58"]["prompts"]["Pconf"].__setitem__("sha256", "0"), "prompts"),
                        (lambda d: d["s58"]["rows58"].__setitem__("sha256", "0"), "rows58"),
                        (lambda d: d.__setitem__("layouts_file_sha256", "0"), "layouts"),
                        (lambda d: d["models"].remove("qwen3b"), "not a frozen")):
        bad = json.loads(json.dumps(d))
        mutate(bad)
        q = tmp_path / "bad.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=msg):
            E3.check_freeze_e3(q, None, "qwen3b", tmp_path / "run2", committed=False)
    other = tmp_path / "freeze2.json"
    other.write_text(json.dumps({**d, "note": "x"}))
    with pytest.raises(SystemExit, match="refusing"):
        E3.check_freeze_e3(other, None, "qwen3b", tmp_path / "run", committed=False)


def test_check_run_missing_model_is_incomplete_not_refused(tmp_path):
    fz_p = tmp_path / "freeze.json"
    fz_p.write_text(json.dumps({"models": ["qwen3b", "llama3b"]}))
    root = tmp_path / "run"
    (root / "qwen3b").mkdir(parents=True)
    (root / "qwen3b" / "run_meta.json").write_text(json.dumps({"freeze_sha256": R.sha_file(fz_p)}))
    assert R.check_run(fz_p, root, {"models": ["qwen3b", "llama3b"]}) == R.sha_file(fz_p)   # llama3b never ran
    out = root / "llama3b" / "P1" / "b0" / "S58" / "x.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    with pytest.raises(SystemExit, match="without run_meta"):
        R.check_run(fz_p, root, {"models": ["qwen3b", "llama3b"]})
