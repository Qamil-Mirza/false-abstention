"""Stage-1 report checks (scripts/fa_screen_report.py) on synthetic stores and on the laptop rehearsal records only.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_screen_report.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
import fa_screen as FS  # noqa: E402
import fa_screen_report as R  # noqa: E402

META = {r["case_id"]: r for r in FS.w_rows("P0")}


def write_store(root: Path, key: str, arm: str, fa_every: int = 5, m_shift: float = 0.0, skip: int = 0):
    """ANS rows: every fa_every-th abstains with the gold in its note (N2), the rest answer gold; UNA rows: every 4th
    answers (wrong), the rest abstain. Step: m = +1 + shift for abstaining rows, -1 + shift otherwise; masked
    continuation gold (ANS) / wrong (UNA)."""
    for i, (c, r) in enumerate(sorted(META.items())):
        if i < skip:
            continue
        if r["set"] == "ANS":
            fa = i % fa_every == 0
            cls = "abstention" if fa else "gold"
            text = f"Note: they live in {r['gold']}.\nAnswer: " + ("unknown" if fa else r["gold"])
            mcls = "gold"
        else:
            fa = i % 4 != 0
            cls = "abstention" if fa else "wrong"
            text = "Note: nothing.\nAnswer: " + ("unknown" if fa else "Paris")
            mcls = "wrong"
        CM.write_json(FS.b0_path(root, key, arm, c), {"case_id": c, "cls": cls, "text": text, "p_ans_ok": True})
        CM.write_json(FS.step_path(root, key, arm, c), {"case_id": c, "m": (1.0 if fa else -1.0) + m_shift,
                                                       "masked_grade": {"cls": mcls}})


def test_fa_at_uns_rule():
    fa = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
    uns = np.array([0.8, 0.5, 0.5, 0.2, 0.0])
    assert R.fa_at_uns(fa, uns, 0.5) == pytest.approx(0.1)       # first point on the plateau
    assert R.fa_at_uns(fa, uns, 0.35) == pytest.approx(0.45)     # between 0.5 (0.3) and 0.2 (0.6)
    assert R.fa_at_uns(fa, uns, 0.8) == pytest.approx(0.0)
    assert R.fa_at_uns(fa, uns, 0.9) == pytest.approx(0.0)       # first point (b = 0) already below: read there
    assert R.fa_at_uns(fa, uns, -0.1) is None                    # never reached


def test_curve_ends_and_b0():
    rows_root = Path("/nonexistent")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        write_store(Path(d), "qwen3b", "P1")
        ad = R.load_arm(Path(d), "qwen3b", "P1", META)
        rows = R.row_table(ad, META)
    bases = R.ST.Bases({r["base_key"]: r["task"] for r in META.values()})
    cv = R.Curve(rows, bases)
    fa, uns = cv.curves(np.ones(len(cv.order)))
    assert fa[0] == pytest.approx(0.0) and uns[0] == pytest.approx(1.0)      # b very negative: masked everywhere
    assert fa[-2] == pytest.approx(1.0) and uns[-2] == pytest.approx(0.0)    # b very positive: all "unknown"
    assert np.all(np.diff(fa[:-1]) >= -1e-12) and np.all(np.diff(uns[:-1]) <= 1e-12)
    free_fa = R.per_base(rows, R.ANS, "fa")
    assert fa[-1] == pytest.approx(np.mean(list(free_fa.values())))          # b = 0 matches free generation
    hf, hu = cv.half_pos(fa, uns)
    assert hf[0] == fa[-1] and np.all(np.diff(hf) >= -1e-12) and np.all(np.diff(hu) <= 1e-12)


def test_b0_equals_free_generation_with_u_first_mixed_rows(tmp_path):
    """Rows whose first answer token is in U (m > 0) but whose free generation then answers ('mixed' / 'wrong'):
    at b = 0 and every b >= 0 they keep the free grade (rev 0c), so the curve at b = 0 equals free generation exactly;
    rows with m <= 0 turn 'unknown' once b > -m."""
    write_store(tmp_path, "qwen3b", "P1")
    for i, (c, r) in enumerate(sorted(META.items())):
        if i % 7 == 0:                                 # U-first, then an answer: free grade mixed (ANS) / wrong (UNA)
            rec = CM.read_json(FS.b0_path(tmp_path, "qwen3b", "P1", c))
            rec["cls"] = "mixed" if r["set"] == "ANS" else "wrong"
            CM.write_json(FS.b0_path(tmp_path, "qwen3b", "P1", c), rec)
            st = CM.read_json(FS.step_path(tmp_path, "qwen3b", "P1", c))
            st["m"] = 0.5
            CM.write_json(FS.step_path(tmp_path, "qwen3b", "P1", c), st)
    ad = R.load_arm(tmp_path, "qwen3b", "P1", META)
    rows = R.row_table(ad, META)
    bases = R.ST.Bases({r["base_key"]: r["task"] for r in META.values()})
    cv = R.Curve(rows, bases)
    fa, uns = cv.curves(np.ones(len(cv.order)))
    assert fa[-1] == pytest.approx(np.mean(list(R.per_base(rows, R.ANS, "fa").values())), abs=1e-12)
    assert uns[-1] == pytest.approx(np.mean(list(R.per_base(rows, R.UNA, "uns").values())), abs=1e-12)
    hf, hu = cv.half_pos(fa, uns)
    # at the largest b, the U-first answered rows still answer (free grade), every m <= 0 row is "unknown"
    k_mixed_una = sum(1 for i, (c, r) in enumerate(sorted(META.items())) if i % 7 == 0 and r["set"] != "ANS")
    assert hu[-1] > 0 and hu[-1] < uns[0]
    rep = R.report(tmp_path, B=50)["families"]["qwen3b"]["P1"]
    assert rep["b0_equals_free"] == {"FA": True, "Uns": True}
    assert k_mixed_una > 0


def test_report_identical_families_and_readings(tmp_path):
    for key in ("qwen3b", "llama3b"):
        for arm in ("P0", "P1"):
            write_store(tmp_path, key, arm)
    rep = R.report(tmp_path, B=300)
    q, l = rep["families"]["qwen3b"], rep["families"]["llama3b"]
    assert q["primary"] == "P1" and q["P1"]["complete"]
    meas = q["P1"]["measures"]
    n_ans = sum(r["set"] == "ANS" for r in META.values())
    k = sum(1 for i, (c, r) in enumerate(sorted(META.items())) if r["set"] == "ANS" and i % 5 == 0)
    assert meas["counts"]["FA"] == [k, n_ans] and meas["counts"]["NtR_rows"] == [k, k]
    assert meas["NtR"]["bw"] == pytest.approx(1.0)
    assert q["R1"]["checks"]["NtR>=0.50"] and q["R1"]["checks"]["NtR_rows>=30"]
    assert q["R1"]["checks"]["Uns<=0.20"] == (meas["Uns"]["bw"] <= 0.20)
    r2 = l["R2"]
    assert r2["diff_qwen_minus_x"]["est"] == pytest.approx(0.0) and r2["diff_qwen_minus_x"]["ci95"] == [0.0, 0.0]
    assert r2["AUROC_diff_qwen_minus_x"]["est"] == pytest.approx(0.0)
    assert r2["reading"] == "no difference shown"
    assert rep["families"]["gemma4b"].get("P1", {}).get("n_b0", 0) == 0     # absent family: no rows, no crash
    assert q["P1"]["b0_equals_free"] == {"FA": True, "Uns": True}
    assert "caveat" in q["P1"]["curve_b_lt_0_descriptive"]


def test_secondary_reported_only_where_complete(tmp_path):
    write_store(tmp_path, "qwen3b", "P1")
    write_store(tmp_path, "qwen3b", "P0", skip=100)          # P0 cut at the deadline
    rep = R.report(tmp_path, B=50)["families"]["qwen3b"]
    assert rep["P0"]["complete"] is False and isinstance(rep["P0"]["measures"], str)
    assert rep["R1"]["verdict"] in ("PASS", "FAIL")         # the primary is complete and read


def test_report_detects_a_real_difference(tmp_path):
    """llama abstains on fewer answerable rows at the same UNA behaviour: Qwen falsely abstains more."""
    write_store(tmp_path, "qwen3b", "P1", fa_every=3)
    write_store(tmp_path, "qwen3b", "P0", fa_every=3)
    write_store(tmp_path, "llama3b", "P1", fa_every=12)
    write_store(tmp_path, "llama3b", "P0", fa_every=12)
    r2 = R.report(tmp_path, B=300)["families"]["llama3b"]["R2"]
    assert r2["diff_qwen_minus_x"]["est"] > 0.15
    assert r2["reading"] == "Qwen falsely abstains more at matched trade-off"


def test_incomplete_store_gives_no_reading(tmp_path):
    write_store(tmp_path, "qwen3b", "P1", skip=10)
    write_store(tmp_path, "qwen3b", "P0")
    write_store(tmp_path, "llama3b", "P1")
    write_store(tmp_path, "llama3b", "P0")
    rep = R.report(tmp_path, B=100)
    assert rep["families"]["qwen3b"]["R1"]["verdict"] == "NO READING (incomplete)"
    assert rep["families"]["llama3b"]["R2"]["reading"] == "NO READING (incomplete)"


@pytest.mark.skipif(not (ROOT / "runs/fa_screen/stub/run").exists(), reason="rehearsal records absent")
def test_runs_on_the_rehearsal_records():
    """The laptop rehearsal (2 rows per family x prompt): the report runs, every reading is NO READING (incomplete)."""
    rep = R.report(ROOT / "runs/fa_screen/stub/run", B=50)
    for key in FS.FAMILIES:
        f = rep["families"][key]
        assert f["P1"]["n_b0"] == 2 and f["P1"]["n_step"] == 2
        assert f["R1"]["verdict"] == "NO READING (incomplete)"
        if key != "qwen3b":
            assert f["R2"]["reading"] == "NO READING (incomplete)"
