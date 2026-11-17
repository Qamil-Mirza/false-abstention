"""E1 Task 4: the report and the H-placement verdict rules (scripts/fa_e1_report.py). Synthetic data only.
Plan research/plans/2026-11-16-fa-e1-curves.md rev 2, section "Verdict".

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e1_report.py -q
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

import fa_e1_report as RP  # noqa: E402


def C(fa, uns):
    return np.asarray(fa, float), np.asarray(uns, float)


# ---------------------------------------------------------------------------------------------- gap share

def test_gap_share_values():
    assert RP.gap_share(0.38, 0.03, 0.38, 0.31) == pytest.approx(0.8, abs=1e-9)
    assert RP.gap_share(0.38, 0.36, 0.38, 0.30) is None          # g0 = 0.02 < 0.05
    assert RP.gap_share(0.38, 0.03, 0.38, None) is None
    assert RP.gap_share(0.38, 0.03, None, 0.31) is None


def test_share_le_zero_when_x_below_on_both():
    """X below Qwen on FA and Uns at b = 0: matched at X's Uns, which moves Qwen up its b >= 0 curve (FA rises), so
    gm >= g0 and the share is <= 0."""
    q = C([0.38, 0.45, 0.60], [0.033, 0.025, 0.010])
    x = C([0.10, 0.20], [0.020, 0.010])
    u, fq, fx = RP.matched(q, x)
    assert u == pytest.approx(0.020) and fx == pytest.approx(0.10)
    assert fq >= 0.38
    s = RP.gap_share(0.38, 0.10, fq, fx)
    assert s is not None and s <= 0


# ---------------------------------------------------------------------------------------------- matched point

def test_matched_moves_qwen_when_x_lower():
    q = C([0.38, 0.40, 0.50], [0.033, 0.030, 0.010])
    x = C([0.03, 0.05], [0.020, 0.005])
    u, fq, fx = RP.matched(q, x)
    assert u == pytest.approx(0.02)
    assert fx == pytest.approx(0.03)                              # X stays at b = 0
    t = (0.030 - 0.02) / (0.030 - 0.010)                          # Qwen read on its own b >= 0 curve
    assert fq == pytest.approx(0.40 + t * (0.50 - 0.40))


def test_matched_moves_x_when_x_higher():
    q = C([0.38, 0.50], [0.033, 0.010])
    x = C([0.03, 0.10, 0.31], [0.20, 0.10, 0.02])
    u, fq, fx = RP.matched(q, x)
    assert u == pytest.approx(0.033) and fq == pytest.approx(0.38)
    t = (0.10 - 0.033) / (0.10 - 0.02)
    assert fx == pytest.approx(0.10 + t * (0.31 - 0.10))


def test_unmatched_status():
    """The moving curve's floor stays above u_m: 'unmatched', and the verdict is NOT SETTLED."""
    q = C([0.38, 0.50], [0.033, 0.010])
    x = C([0.03, 0.04], [0.20, 0.15])                              # floor 0.15 > 0.033 (rows without a marker)
    u, fq, fx = RP.matched(q, x)
    assert fx is None
    st = RP.pair_status(0.38, 0.03, q, x)
    assert st["status"] == "unmatched" and st["floor"] == pytest.approx(0.15)
    good = _auroc_inside()
    assert RP.placement_verdict(good, {"llama3b": 0.8, "gemma4b": 0.9, "phi4mini": "unmatched"}) == "NOT SETTLED"


# ---------------------------------------------------------------------------------------------- verdict

def _auroc_inside(n=2000, seed=0, models=("qwen3b", "llama3b", "gemma4b", "phi4mini")):
    rng = np.random.default_rng(seed)
    out = {}
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            out[f"{a}|{b}"] = rng.normal(0.0, 0.008, n)            # 90% CI well inside +-0.03
    return out


def test_placement_pass():
    assert RP.placement_verdict(_auroc_inside(), {"llama3b": 0.81, "gemma4b": 1.2, "phi4mini": 0.6}) == "PASS"


def test_placement_fail_on_auroc_holm():
    d = _auroc_inside()
    d["qwen3b|phi4mini"] = np.random.default_rng(1).normal(-0.08, 0.01, 2000)     # |d| > 0.05, p ~ 0
    assert RP.placement_verdict(d, {"llama3b": 0.81, "gemma4b": 1.2, "phi4mini": 0.6}) == "FAIL"
    # a large point estimate whose draws straddle 0 (Holm p not < 0.05) does not FAIL; it is NOT SETTLED
    d2 = _auroc_inside()
    d2["qwen3b|phi4mini"] = np.random.default_rng(2).normal(-0.06, 0.06, 2000)
    assert RP.placement_verdict(d2, {"llama3b": 0.81, "gemma4b": 1.2, "phi4mini": 0.6}) == "NOT SETTLED"


def test_placement_fail_on_share():
    assert RP.placement_verdict(_auroc_inside(), {"llama3b": 0.81, "gemma4b": 1.49, "phi4mini": 0.27}) == "FAIL"


def test_placement_not_settled_lt2_shares():
    assert RP.placement_verdict(_auroc_inside(), {"llama3b": 0.81, "gemma4b": None, "phi4mini": None}) == \
        "NOT SETTLED"
    assert RP.placement_verdict(_auroc_inside(), {"llama3b": 0.81, "gemma4b": 0.9}) == "PASS"


def test_holm_p_two_sided_from_draws():
    d = np.r_[np.full(30, -0.01), np.full(970, 0.07)]
    assert RP.boot_p(d) == pytest.approx(2 * 30 / 1000)


# ---------------------------------------------------------------------------------------------- probes

def test_probe_auroc_separable_and_null():
    rng = np.random.default_rng(0)
    n, d = 300, 16
    groups = np.repeat(np.arange(60), 5)
    y = np.tile([0, 1, 0, 1, 1], 60)
    X = rng.normal(size=(n, d))
    X[:, 0] += 3.0 * y
    assert RP.probe_auroc(X, y, groups, seed=0) > 0.95
    Xn = rng.normal(size=(n, d))
    assert abs(RP.probe_auroc(Xn, y, groups, seed=0) - 0.5) < 0.12


def test_probe_folds_grouped_by_base():
    groups = np.repeat(np.arange(20), 4)
    y = np.tile([0, 1], 40)
    for tr, te in RP.folds(y, groups, seed=3):
        assert not set(groups[tr]) & set(groups[te])


def test_fixed_set_auroc_rows():
    rows = {
        "a": [{"case_id": "c1", "set": "ANS", "note_has_gold": True, "m": -2.0, "base": "b1"},
              {"case_id": "c2", "set": "ANS", "note_has_gold": False, "m": -1.0, "base": "b1"},
              {"case_id": "u1", "set": "UNA-rel", "note_has_gold": False, "m": 1.0, "base": "b2"}],
        "b": [{"case_id": "c1", "set": "ANS", "note_has_gold": True, "m": -1.0, "base": "b1"},
              {"case_id": "c2", "set": "ANS", "note_has_gold": True, "m": 0.5, "base": "b1"},
              {"case_id": "u1", "set": "UNA-rel", "note_has_gold": False, "m": 2.0, "base": "b2"}]}
    pos, neg = RP.fixed_rows(rows)
    assert neg == {"c1"} and pos == {"u1"}


# ---------------------------------------------------------------------------------------------- refusal

def test_report_refuses_on_freeze_mismatch(tmp_path):
    root = tmp_path / "run"
    for k in ("qwen3b", "qwen3b_base"):
        for a in ("P1", "P1fs"):
            (root / k / a).mkdir(parents=True)
    fz = tmp_path / "freeze.json"
    with pytest.raises(SystemExit, match="freeze"):
        RP.report(fz, "S56", root)                                 # missing
    fz.write_text(json.dumps({"verdict_set": ["qwen3b"], "beside": ["qwen3b_base", "llama8b"],
                              "base_pairs": {"qwen3b_base": "qwen3b"},
                              "arms": {"qwen3b": ["P1", "P1fs", "P2"], "qwen3b_base": ["P1fs"], "llama8b": ["P1"]}}))
    for k in ("qwen3b", "qwen3b_base"):
        (root / k / "run_meta.json").write_text(json.dumps({"freeze_sha256": "0" * 64}))
    for k, a in (("qwen3b", "P1"), ("qwen3b", "P1fs"), ("qwen3b_base", "P1fs")):
        (root / k / a / "DONE").write_text("x")
    with pytest.raises(SystemExit, match="freeze sha"):
        RP.report(fz, "S56", root)
    for k in ("qwen3b", "qwen3b_base"):
        (root / k / "run_meta.json").write_text(json.dumps({"freeze_sha256": RP.sha_file(fz)}))
    sha, st = RP.check_run(fz, root, json.loads(fz.read_text()))
    assert st["qwen3b:P2"] == "not run" and st["llama8b:P1"] == "not run" and st["qwen3b:P1"] == "done"
    (root / "qwen3b_base" / "P1fs" / "DONE").unlink()                # a missing P1fs side: "not run", no refusal
    sha, st = RP.check_run(fz, root, json.loads(fz.read_text()))
    assert st["qwen3b_base:P1fs"] == "not run"


def test_deadline_cut_verdict_set_p1_is_incomplete(tmp_path):
    """A pod deadline stops before gemma4b's P1 finished: no DONE -> status incomplete -> NOT SETTLED (no refusal)."""
    root = tmp_path / "run"
    fzd = {"verdict_set": ["qwen3b", "gemma4b"], "beside": [], "base_pairs": {},
           "arms": {"qwen3b": ["P1"], "gemma4b": ["P1"]}}
    fz = tmp_path / "freeze.json"
    fz.write_text(json.dumps(fzd))
    for k in ("qwen3b", "gemma4b"):
        (root / k / "P1").mkdir(parents=True)
        (root / k / "run_meta.json").write_text(json.dumps({"freeze_sha256": RP.sha_file(fz)}))
    (root / "qwen3b" / "P1" / "DONE").write_text("x")
    sha, st = RP.check_run(fz, root, fzd)
    assert st == {"qwen3b:P1": "done", "gemma4b:P1": "incomplete"}
    inc = RP.incomplete_verdict_set(fzd, st)
    assert inc == ["gemma4b"]
    assert RP.final_verdict(inc, {}, {})[0] == "NOT SETTLED"


def test_report_refuses_on_code_or_constant_mismatch():
    import fa_e1 as E1
    good = {"code": E1.code_shas(), "verdict": {"constants": dict(E1.VERDICT_CONSTANTS)}}
    RP.check_frozen_code(good)
    with pytest.raises(SystemExit, match="code"):
        RP.check_frozen_code({**good, "code": {**good["code"], "scripts/fa_e1.py": "0" * 64}})
    bad = {**good, "verdict": {"constants": {**good["verdict"]["constants"], "B": 2000}}}
    with pytest.raises(SystemExit, match="constants"):
        RP.check_frozen_code(bad)


def test_incomplete_verdict_set_is_not_settled():
    v, why = RP.final_verdict(["gemma4b"], _auroc_inside(), {"llama3b": 0.81, "gemma4b": 1.2, "phi4mini": 0.6})
    assert v == "NOT SETTLED" and "gemma4b" in why
    assert RP.final_verdict([], _auroc_inside(), {"llama3b": 0.81, "gemma4b": 1.2, "phi4mini": 0.6})[0] == "PASS"


def test_no_gap_checked_before_unmatched():
    q = C([0.38, 0.50], [0.033, 0.010])
    x = C([0.36, 0.37], [0.20, 0.15])                              # cannot reach u_m AND g0 = 0.02 < 0.05
    assert RP.pair_status(0.38, 0.36, q, x)["status"] == "no default gap"
    assert RP.pair_status(0.38, 0.03, q, C([0.03, 0.04], [0.20, 0.15]))["status"] == "unmatched"
