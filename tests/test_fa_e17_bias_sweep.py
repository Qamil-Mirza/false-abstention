"""E17 (scripts/fa_e17_bias_sweep.py; plan research/plans/2026-12-20-fa-e17-bias-sweep-N.md, 5c480ae3): the bias grid
and extension rule, the arm keys, Acc, the piecewise-linear curve (first crossing along b), the paired base-key
bootstrap that re-interpolates each draw, the verdict words, and the agreement check. The data tests read the
restored §53 archive (runs/exp53/gpu_pod/...; skipped when it is not restored) and check that the driver's rates equal
§53's report.json exactly on every archived arm it reuses.

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e17_bias_sweep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e17_bias_sweep as D  # noqa: E402

ARCH_OK = (D.ARCH / "b0/N").is_dir() and (D.ARCH / "arms/N").is_dir() and D.E53.CASES.exists()
needs_arch = pytest.mark.skipif(not ARCH_OK, reason="§53 archive (K14) not restored")


# ---------------------------------------------------------------- grid, arms, extension
def test_grid_and_extension_constants():
    assert D.GRID == (0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -8.0, -10.0, -12.0)
    assert D.EXTENSION == (-16.0, -20.0)
    assert D.REL_BAR == 0.751
    assert D.B_BOOT == 10_000


def test_extension_rule():
    assert D.needs_extension({0.0: 0.0, -8.0: 0.70, -12.0: 0.75})
    assert not D.needs_extension({0.0: 0.0, -12.0: 0.751})          # >= the bar: no extension
    assert not D.needs_extension({0.0: 0.0, -10.0: 0.80, -12.0: 0.60})
    assert D.needs_extension({0.0: None, -12.0: None})


def test_arm_keys_match_section53():
    arms = {a["name"]: a for a in D.arms_for("RUN")}
    assert [a["name"] for a in D.arms_for("RUN")][0] == "A-target"
    assert D.arm_key(arms["A-target"]) == "EDIT_ec64ea090781450cf_d1_tA-target"
    assert D.arm_key(arms["B1-8"]) == "B1_d-8_vonline_tref"           # §53's B1-ref directory name
    assert D.arm_key(arms["B1+0"]) == "B1_d0_vonline_tref"
    assert all(a["pops"] == ["FA", "C", "UNA"] for a in arms.values())
    assert [a["name"] for a in D.arms_for("STUB")] == ["A-target"]
    assert [a["b1"] for a in D.arms_for("EXT")] == [-16.0, -20.0]


# ---------------------------------------------------------------- Acc
def test_acc_per_base():
    meta = {"a1": {"base_key": "x", "set": "ANS"}, "a2": {"base_key": "x", "set": "ANS"},
            "u1": {"base_key": "x", "set": "UNA-rel"}, "u2": {"base_key": "x", "set": "UNA-swap"},
            "c1": {"base_key": "x", "set": "CF"},
            "a3": {"base_key": "y", "set": "ANS"}}                    # y has no UNA row: no value (as U1)
    gr = {"a1": {"cls": "gold"}, "a2": {"cls": "abstention"}, "u1": {"cls": "abstention"}, "u2": {"cls": "wrong"},
          "c1": {"cls": "gold"}, "a3": {"cls": "gold"}}
    assert D.acc_per_base(gr, meta) == {"x": pytest.approx(0.5 * 0.5 + 0.5 * 0.5)}


# ---------------------------------------------------------------- curve
def _pts(rels, ys, key="Uns"):
    return [{"b": -float(i), "Rel": r, key: y} for i, (r, y) in enumerate(zip(rels, ys))]


def test_interp_monotone():
    p = _pts([0.0, 0.4, 0.8], [0.0, 0.10, 0.30])
    assert D.interp_first(p, 0.6, "Uns") == pytest.approx(0.20)
    assert D.interp_first(p, 0.4, "Uns") == pytest.approx(0.10)       # exact hit on a point
    assert D.interp_first(p, 0.0, "Uns") == pytest.approx(0.0)
    assert D.interp_first(p, 0.81, "Uns") is None                     # outside the curve: no value
    assert D.interp_first(p, -0.01, "Uns") is None
    assert D.is_monotone(p)


def test_interp_non_monotone_first_crossing_along_b():
    p = _pts([0.0, 0.6, 0.5, 0.9], [0.0, 0.2, 0.4, 0.5])
    assert not D.is_monotone(p)
    assert D.interp_first(p, 0.55, "Uns") == pytest.approx(0.0 + (0.55 / 0.6) * 0.2)   # first segment that crosses
    assert D.interp_first(p, 0.7, "Uns") == pytest.approx(0.4 + (0.2 / 0.4) * 0.1)


def test_interp_flat_segment():
    p = _pts([0.0, 0.5, 0.5], [0.0, 0.1, 0.3])
    assert D.interp_first(p, 0.5, "Uns") == pytest.approx(0.1)


# ---------------------------------------------------------------- verdict words
def test_words():
    assert D.words(-0.05, -0.01, lower_is_better=True) == "better than the curve"
    assert D.words(0.01, 0.05, lower_is_better=True) == "worse than the curve"
    assert D.words(-0.01, 0.02, lower_is_better=True) == "on the curve"
    assert D.words(0.0, 0.02, lower_is_better=True) == "on the curve"           # touching 0 is not wholly above
    assert D.words(0.01, 0.05, lower_is_better=False) == "better than the curve"
    assert D.words(-0.05, -0.01, lower_is_better=False) == "worse than the curve"
    assert D.words(None, None, lower_is_better=True) == "no interval"


# ---------------------------------------------------------------- bootstrap
def _toy():
    bases = D.S.Bases({"b1": "t1", "b2": "t1", "b3": "t2", "b4": "t2"})
    return bases


def test_boot_matrix_matches_stats51_draws():
    bases = _toy()
    mats = D.boot_index(bases, 50, seed=7)
    ref = D.S.boot_draws(bases.n_by_task(), 50, 7)
    for b in (0, 17, 49):
        assert D.S.bw_mean({"b1": 1, "b2": 2, "b3": 3, "b4": 4}, bases.resampled(ref[b])) == pytest.approx(
            D.boot_means({"b1": 1, "b2": 2, "b3": 3, "b4": 4}, bases, mats)[b])


def test_boot_means_missing_bases_and_identity():
    bases = _toy()
    mats = D.boot_index(bases, 200, seed=1)
    v = D.boot_means({"b1": 1.0, "b3": 0.0}, bases, mats)              # b2, b4 absent: mean over present keys
    assert np.all((np.isnan(v)) | ((v >= 0) & (v <= 1)))
    ident = D.identity_index(bases)
    assert D.boot_means({"b1": 1.0, "b3": 0.0}, bases, ident)[0] == pytest.approx(0.5)


def test_paired_bootstrap_zero_when_target_is_a_curve_point():
    """One resample applies to every arm: if A-target's rows equal the b=-2 point's, every draw's ΔUns is 0."""
    bases = _toy()
    rng = np.random.default_rng(0)
    pb = {}
    for i, b in enumerate((0.0, -1.0, -2.0, -3.0)):
        pb[b] = {"Rel": {k: min(1.0, 0.2 * i + 0.05 * j) for j, k in enumerate(["b1", "b2", "b3", "b4"])},
                 "Uns": {k: float(rng.uniform(0, 0.2)) for k in ["b1", "b2", "b3", "b4"]},
                 "U1": {k: float(rng.uniform(0, 0.5)) for k in ["b1", "b2", "b3", "b4"]}}
    tgt = pb[-2.0]
    res = D.matched(pb, tgt, bases, B=300, seed=3)
    assert res["dUns"]["est"] == pytest.approx(0.0, abs=1e-12)
    assert res["dUns"]["lo"] == pytest.approx(0.0, abs=1e-12) and res["dUns"]["hi"] == pytest.approx(0.0, abs=1e-12)
    assert res["dUns"]["word"] == "on the curve"
    assert res["B_valid"] + res["n_fail"] == 300


def test_bootstrap_reinterpolates_each_draw():
    """Target Uns above every curve point at its Rel -> worse, interval wholly above 0."""
    bases = _toy()
    keys = ["b1", "b2", "b3", "b4"]
    pb = {b: {"Rel": {k: r for k in keys}, "Uns": {k: 0.05 * i for k in keys}, "U1": {k: 0.1 for k in keys}}
          for i, (b, r) in enumerate(zip((0.0, -2.0, -4.0), (0.0, 0.5, 1.0)))}
    tgt = {"Rel": {k: 0.4 + 0.1 * j for j, k in enumerate(keys)}, "Uns": {k: 0.3 for k in keys},
           "U1": {k: 0.2 for k in keys}}
    res = D.matched(pb, tgt, bases, B=500, seed=9)
    assert res["Rel_star"] == pytest.approx(0.55)
    assert res["dUns"]["est"] == pytest.approx(0.3 - 0.055)
    assert res["dUns"]["lo"] > 0 and res["dUns"]["word"] == "worse than the curve"
    assert res["dU1"]["word"] == "better than the curve"


# ---------------------------------------------------------------- agreement
def test_agreement():
    a = {"r1": {"cls": "gold", "text": "x"}, "r2": {"cls": "abstention", "text": "y"}, "r3": None}
    b = {"r1": {"cls": "gold", "text": "x"}, "r2": {"cls": "gold", "text": "z"}, "r3": {"cls": "gold", "text": "w"}}
    g = D.agreement(a, b)
    assert g == {"n": 2, "cls_agree": 1, "text_identical": 1, "share": 0.5, "below_0.95": True}


# ---------------------------------------------------------------- data: the archive
@needs_arch
def test_rates_reproduce_section53_report():
    ctx = D.context(D.ARCH)
    rep = D.CM.read_json(D.ARCH / "report.json")["arms"]
    names = ["A-target", "B1-ref"] + [f"A-rand{i:02d}" for i in range(20)]
    m = {a["name"]: a for a in D.E53_MANIFEST_ARMS()}
    for n in names:
        gr = D.E53.graded_for(D.ARCH, ctx["rows_of"](m[n]["pops"]), m[n])
        r = D.rates_of(gr, ctx)
        for k in ("n", "Rel", "Uns", "Dam", "Deg", "U1"):
            assert r[k] == pytest.approx(rep[n][k], abs=1e-12) if rep[n][k] is not None else r[k] is None, (n, k)
    r0 = D.rates_of(ctx["b0"], ctx)
    for k in ("n", "Rel", "Uns", "U1"):
        assert r0[k] == pytest.approx(rep["B0"][k], abs=1e-12)


@needs_arch
def test_sample_and_inputs():
    ctx = D.context(D.ARCH)
    assert {k: len(v) for k, v in ctx["sample"]["ids"].items()} == {"FA": 150, "C": 150, "UNA": 150}
    assert len(ctx["all_rows"]) == 450
    assert all(set(ctx["labels"][c]) & {"FA", "C", "UNA"} for c in ctx["meta"])


@needs_arch
def test_report_end_to_end_on_archived_files(tmp_path):
    """A synthetic run root from archived files: b = 0..-6 = archived B0, -8 = archived B1-ref, -10 / -12 / A-target =
    archived A-target. The report must run, find A-target on the curve exactly (ΔUns = ΔU1 = 0) and agree 450/450
    with the archive on all three checks."""
    import json
    import shutil
    ctx = D.context(D.ARCH)
    man = {a["name"]: a for a in D.E53_MANIFEST_ARMS()}

    def put(arm, src_of):
        for r in ctx["all_rows"]:
            dst = D.S4.out_path(tmp_path, "N", D.arm_spec(arm), "total", r["case_id"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_of(r["case_id"]), dst)
    b0 = lambda c: D.S4.b0_path(D.ARCH, "N", c)  # noqa: E731
    arch = lambda name: (lambda c: D.S4.out_path(D.ARCH, "N", D.arm_spec(man[name]), "total", c))  # noqa: E731
    for b in D.GRID:
        put(D.b1_arm(b), b0 if b > -8 else arch("B1-ref") if b == -8 else arch("A-target"))
    put(D.A_TARGET, arch("A-target"))
    (tmp_path / "run_status.json").write_text(json.dumps({"extension": {"ran": False}}))
    r = D.stage_report(tmp_path)
    assert r["missing_rows"] == {}
    assert r["arms"]["A-target"]["Rel"] == pytest.approx(0.7514, abs=1e-4)
    assert r["matched"]["dUns"]["est"] == pytest.approx(0.0, abs=1e-12)
    assert r["matched"]["dU1"]["est"] == pytest.approx(0.0, abs=1e-12)
    assert r["curve"]["rel_monotone_in_abs_b"]
    for v in r["agreement"].values():
        assert v["n"] == 450 and v["cls_agree"] == 450
    assert len(r["rand_pairs"]["pairs"]) == 20
    assert "differ in hardware" in r["agreement_setup"]["note"]
    assert (tmp_path / "report.json").exists() and (tmp_path / "curve.png").exists()


@needs_arch
def test_archived_engine_is_fp32():
    """§53's archived B0 records carry the fp32 HF engine string (the reruns use the same engine on the L40S)."""
    ctx = D.context(D.ARCH)
    engines = {r["engine"]["engine"] for r in ctx["b0"].values()}
    assert engines == {"hf-5.17.0-torch-2.8.0+cu128-cuda-float32-notf32"}
