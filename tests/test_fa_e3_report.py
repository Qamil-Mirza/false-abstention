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
