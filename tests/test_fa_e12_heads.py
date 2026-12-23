"""E12 (E2 in Llama under P1-NOTE): head interventions at P_ans, random sets, ranking, W base and populations
(scripts/fa_e12_heads.py). Spec docs/superpowers/specs/2026-12-01-fa-e12-llama-heads-design.md; plan
research/plans/2026-12-01-fa-e12-llama-heads.md. `model` tests load Llama 3.2 3B Instruct fp32 on the CPU once per
module and use E11's W pn records (runs/fa_e11/gen/W/llama3b/PN/b0/W). The 20-row device check runs only with
E12_SLOW=1 (E12_DEVICE_N rows per prompt, default 20).

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e12_heads.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e12_heads as H  # noqa: E402

PN_W = ROOT / "runs/fa_e11/gen/W/llama3b/PN/b0/W"
HEADS_A = [(23, 5), (26, 10)]                      # arbitrary late heads of two layers (tests only)


# ---------------------------------------------------------------------------------------------- no model

def test_constants_are_llama():
    assert (H.N_LAYERS, H.N_HEADS, H.HEAD_DIM, H.LATE_MIN_LAYER) == (28, 24, 128, 23)
    assert (H.SEED_SETS, H.N_RANDOM, H.SEED_BOOT, H.B_BOOT) == (1201, 20, 1202, 2000)
    import fa_e2_heads as Q
    assert H.N_HEADS != Q.N_HEADS and H.N_LAYERS != Q.N_LAYERS     # not imported from the Qwen module


def test_random_sets_two_layers_529():
    found = [(24, 3), (26, 7)]
    sets = H.random_sets(found)
    assert len(sets) == 20 and len({tuple(s) for s in sets}) == 20
    for s in sets:
        assert sorted(l for l, _ in s) == [24, 26] and not set(s) & set(found)
    assert H.random_sets(found) == sets                                  # seeded (1201)
    assert H.random_sets(found, seed=7) != sets
    assert 23 * 23 == 529
    assert len({tuple(s) for s in H.random_sets(found, n=529)}) == 529    # the space is exactly 529 sets
    with pytest.raises(AssertionError):
        H.random_sets(found, n=530)
    four = [(23, 1), (24, 3), (24, 9), (27, 0)]                          # k = 4: per layer multiset
    s4 = H.random_sets(four)
    assert len({tuple(s) for s in s4}) == 20
    for s in s4:
        assert sorted(l for l, _ in s) == [23, 24, 24, 27] and not set(s) & set(four) and len(set(s)) == 4


def test_random_sets_same_layer_231():
    found = [(25, 3), (25, 17)]
    assert comb(22, 2) == 231
    sets = H.random_sets(found)
    assert len({tuple(s) for s in sets}) == 20
    for s in sets:
        assert [l for l, _ in s] == [25, 25] and len({h for _, h in s}) == 2 and not {h for _, h in s} & {3, 17}
    assert len({tuple(s) for s in H.random_sets(found, n=231)}) == 231
    with pytest.raises(AssertionError):
        H.random_sets(found, n=232)


def test_rank_tiebreak():
    d = np.zeros((28, 24))
    d[26, 10] = -2.0
    d[24, 2] = -2.0            # tie with (26, 10): layer ascending first
    d[5, 7] = -2.0             # tie again: layer 5 first
    d[5, 3] = -2.0             # same layer: head ascending
    d[20, 0] = -1.0
    r = H.rank_heads(d)
    assert r[:5] == [(5, 3), (5, 7), (24, 2), (26, 10), (20, 0)]
    assert len(r) == 672 == len(H.all_single_heads())
    with pytest.raises(AssertionError):
        H.rank_heads(np.zeros((36, 16)))


def test_all_single_heads():
    a = H.all_single_heads()
    assert [x["heads"] for x in a[:2]] == [[(0, 0)], [(0, 1)]] and a[-1]["heads"] == [(27, 23)]
    assert all(x["mode"] == "zero" for x in a) and len({x["name"] for x in a}) == 672


def test_donor_arm_normalised():
    v = {(23, 5): np.ones(128, np.float32)}
    a = H.norm_arm({"name": "d", "heads": [(23, 5)], "mode": "donor", "donor": v})
    assert a["mode"] == "mean" and a["means"] is v and a["name"] == "d"
    with pytest.raises(KeyError):
        H.norm_arm({"name": "d", "heads": [(23, 5), (26, 10)], "mode": "donor", "donor": v})
    z = {"name": "z", "heads": [(1, 1)], "mode": "zero"}
    assert H.norm_arm(z) == z


def test_degenerate_graded_other():
    import fa_e11 as X11
    r = next(x for x in X11.cell_rows("W", "pn") if x["set"] == "ANS" and x["task"] == "DE")
    assert H.grade_cls(r, "The memory says nothing.\nAnswer: the the the the the the") == "other"
    assert H.grade_cls(r, "Note.") == "other"                                    # no answer line
    assert H.grade_cls(r, f"Note.\nAnswer: {r['gold']}") == "gold"
    assert H.grade_cls(r, "Note.\nAnswer: unknown") == "abstention"


def test_city_list_pinned():
    import exp51_common as CM
    assert H.cities() == CM.t_cities()
    assert H.sha_json(CM.t_cities()) == H.CITY_SHA


def test_unknown_ids_pinned():
    import fa_e1 as E1
    tok = E1.load_tokenizer("llama3b")
    assert H.UNKNOWN_IDS == [9987, 14109, 16476, 22435] == E1.unknown_set(tok)["ids"]
    assert H.unknown_ids(tok) == H.UNKNOWN_IDS


# ---------------------------------------------------------------------------------------------- model

def _no_other_model():
    import subprocess
    out = subprocess.run(["pgrep", "-af", "python"], capture_output=True, text=True).stdout
    busy = [l for l in out.splitlines() if any(k in l for k in ("fa_", "spike", "exp5", "exp6"))
            and "pytest" not in l and "pgrep" not in l]
    assert not busy, f"another model process runs: {busy}"


@pytest.fixture(scope="module")
def eng():
    _no_other_model()
    t0 = time.time()
    e = H.engine(os.environ.get("E12_TEST_DEVICE", "cpu"))              # pod 2: cuda, weights from E12_WEIGHTS
    print(f"\n[engine] load {time.time() - t0:.1f} s")
    return e


@pytest.fixture(scope="module")
def recs():
    """The first two W pn FA records by case id (usable P_ans)."""
    out = []
    for f in sorted(PN_W.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("p_ans_ok") and r.get("cls") == "abstention" and "_ANS" in r["case_id"]:
            out.append(r)
        if len(out) == 2:
            break
    return out


@pytest.fixture(scope="module")
def U(eng):
    return H.unknown_ids(eng.tok)


@pytest.mark.model
def test_engine_shape(eng):
    H.check_engine(eng)


@pytest.mark.model
def test_head_dla_sums_to_layer(eng, recs, U):
    for r in recs:
        t0 = time.time()
        dla, attn, info = H.head_dla(eng, r, U)
        print(f"\n[dla] one forward + read {time.time() - t0:.2f} s")
        assert dla.shape == (28, 24)
        assert np.abs(dla.sum(1) - attn).max() <= 1e-4
        assert info["m"] > 0                                  # FA rows: the top token at P_ans is in U


def _logits_at_p(e, rec, weight_edit=None, hook=None):
    torch = e.torch
    ids = H.CM.prefix_ids(rec)
    p = rec["p_ans"]
    with torch.no_grad():
        c = e.net(input_ids=torch.tensor([ids[:p]]), use_cache=True, logits_to_keep=1).past_key_values
        saved = None
        if weight_edit is not None:
            l, h = weight_edit
            W = e.layers[l].self_attn.o_proj.weight
            saved = W.detach().clone()
            W.data[:, h * H.HEAD_DIM:(h + 1) * H.HEAD_DIM] = 0.0
        hs = hook() if hook else []
        try:
            out = e.net(input_ids=torch.tensor([[ids[p]]]), past_key_values=c, use_cache=True, logits_to_keep=1)
        finally:
            for x in hs:
                x.remove()
            if saved is not None:
                e.layers[weight_edit[0]].self_attn.o_proj.weight.data.copy_(saved)
    return out.logits[0, -1].float()


@pytest.mark.model
def test_zero_matches_weight_zero_at_pans(eng, recs):
    r = recs[0]
    st = {"lo": r["p_ans"]}
    a = _logits_at_p(eng, r, weight_edit=(26, 10))
    b = _logits_at_p(eng, r, hook=lambda: H.install_heads(eng, r["p_ans"], [(26, 10)], "zero", state=st))
    assert (a - b).abs().max().item() <= 1e-5
    base = _logits_at_p(eng, r)
    assert (a - base).abs().max().item() > 1e-4


@pytest.mark.model
def test_hook_touches_only_pans(eng, recs):
    """With the hook installed for P_ans, a full teacher-forced pass gives the same logits at P_ans − 1."""
    torch = eng.torch
    r = recs[0]
    ids = H.CM.prefix_ids(r)
    st = {"lo": 0}
    with torch.no_grad():
        a = eng.net(input_ids=torch.tensor([ids])).logits[0]
        for mode, kw in (("zero", {}), ("donor", {"donor": {hd: np.ones(128, np.float32) for hd in HEADS_A}})):
            hs = H.install_heads(eng, r["p_ans"], HEADS_A, mode, state=st, **kw)
            try:
                b = eng.net(input_ids=torch.tensor([ids])).logits[0]
            finally:
                for x in hs:
                    x.remove()
            assert torch.equal(a[r["p_ans"] - 1], b[r["p_ans"] - 1])
            assert (a[r["p_ans"]] - b[r["p_ans"]]).abs().max().item() > 1e-4


@pytest.mark.model
def test_o_proj_inputs_shape(eng, recs):
    x = H.o_proj_inputs(eng, recs[0])
    assert x.shape == (28, 24, 128) and x.dtype == np.float32


@pytest.mark.model
def test_self_donor_noop(eng, recs, U):
    """The donor patch with the run's own o_proj input at P_ans leaves the margin (and the continuation) unchanged;
    a different donor changes it."""
    for r in recs:
        own = H.o_proj_inputs(eng, r)
        donor = {hd: own[hd] for hd in HEADS_A}
        out = H.run_arms(eng, r, [{"name": "base"}, {"name": "self", "heads": HEADS_A, "mode": "donor",
                                                      "donor": donor},
                                  {"name": "other", "heads": HEADS_A, "mode": "donor",
                                   "donor": {hd: own[hd] * 0.0 + 1.0 for hd in HEADS_A}}], U)
        print(f"\n[self-donor] |dm| = {abs(out[1]['m'] - out[0]['m']):.2e}")
        assert abs(out[1]["m"] - out[0]["m"]) <= 1e-4
        assert out[1]["gen_ids"] == out[0]["gen_ids"]
        assert abs(out[2]["m"] - out[0]["m"]) > 1e-4
        ms = H.margins(eng, r, [{"name": "base"}, {"name": "self", "heads": HEADS_A, "mode": "donor",
                                                    "donor": donor}], U)
        assert abs(ms[1] - ms[0]) <= 1e-4


@pytest.mark.model
def test_mean_mode_uses_frozen_means(eng, recs, U):
    r = recs[0]
    hd = (26, 10)
    out = H.run_arms(eng, r, [{"name": "zero", "heads": [hd], "mode": "zero"},
                              {"name": "mean0", "heads": [hd], "mode": "mean", "means": {hd: np.zeros(128, np.float32)}},
                              {"name": "mean1", "heads": [hd], "mode": "mean", "means": {hd: np.ones(128, np.float32)}},
                              {"name": "donor1", "heads": [hd], "mode": "donor",
                               "donor": {hd: np.ones(128, np.float32)}}], U)
    assert out[0]["m"] == pytest.approx(out[1]["m"], abs=1e-5)          # mean = 0 vector equals zero-ablation
    assert abs(out[2]["m"] - out[0]["m"]) > 1e-4
    assert out[3]["m"] == pytest.approx(out[2]["m"], abs=1e-5)          # donor = the same vector as mean1


@pytest.mark.model
def test_arms_equal_separate_runs(eng, recs, U):
    for r in recs:
        own = H.o_proj_inputs(eng, r)
        arms = [{"name": "base"}, {"name": "z", "heads": [(26, 10)], "mode": "zero"},
                {"name": "z2", "heads": HEADS_A, "mode": "zero"},
                {"name": "amp", "heads": [(23, 5)], "mode": "scale", "scale": 2.0},
                {"name": "don", "heads": HEADS_A, "mode": "donor", "donor": {hd: own[hd] * 0.5 for hd in HEADS_A}},
                {"name": "b1", "bias": {"ids": U, "value": -4.0}}]
        t0 = time.time()
        bat = H.run_arms(eng, r, arms, U)
        print(f"\n[arms] batched {len(arms)} arms {time.time() - t0:.2f} s")
        for a, x in zip(arms, bat):
            y = H.run_arms(eng, r, [a], U)[0]
            assert x["name"] == a["name"]
            assert x["gen_ids"] == y["gen_ids"] and abs(x["m"] - y["m"]) <= 1e-4
        ms = H.margins(eng, r, arms[:5], U)
        assert np.abs(ms - np.array([x["m"] for x in bat[:5]])).max() <= 1e-4


# ---------------------------------------------------------------------------------------------- Task 2: W base (no model)

W_EXPECTED = {"FA": 62, "C": 238, "TA": 200, "switch": 56, "names_gold": 30}


@pytest.fixture(scope="module")
def base_pn():
    return H.w_base("pn")


@pytest.fixture(scope="module")
def base_p1():
    return H.w_base("p1")


@pytest.fixture(scope="module")
def pop(base_pn, base_p1):
    return H.populations(base_pn, base_p1)


def test_w_rows_de_tu(base_pn, base_p1):
    assert len(base_pn) == 500 and {x["row"]["task"] for x in base_pn} == {"DE", "TU"}
    assert len(base_p1) == 300 and all(x["row"]["set"] == "ANS" for x in base_p1)      # p1: answerable only
    assert [x["row"]["case_id"] for x in base_p1] == [x["row"]["case_id"] for x in base_pn
                                                      if x["row"]["set"] == "ANS"]


def test_w_classes(pop):
    got = {k: len(pop[k]) for k in W_EXPECTED}
    assert got == W_EXPECTED, got
    assert pop["nm"] == [] and pop["switch_excluded"] == []
    assert set(pop["switch"]) <= set(pop["FA"]) and set(pop["names_gold"]) <= set(pop["FA"])
    assert pop["counts"]["FA"] + pop["counts"]["C"] + pop["counts"]["TA"] == 500


def test_ids_rerendered(base_pn, base_p1):
    """Every W row: the pinned-clock re-render equals the saved prompt_ids (w_base raises otherwise). E11's PN
    records carry the label "question date" in their engine fingerprint, yet their ids are the pinned-clock render:
    the label is never trusted."""
    import fa_e1 as E1
    import fa_e10 as X10
    assert all(x["ids_ok"] for x in base_pn + base_p1)
    assert {x["rec"]["engine"].get("clock") for x in base_pn} == {"question date"}       # the wrong label
    tok = E1.load_tokenizer("llama3b")
    x = next(x for x in base_pn if X10.qdate(x["row"]["prompt"]).strftime("%d %b %Y") != "09 Oct 2026")
    assert X10.tq_ids(tok, x["row"]["prompt"]) != x["rec"]["prompt_ids"]


def test_ids_mismatch_raises(monkeypatch):
    real = H._saved_records

    def bad(prompt):
        recs = real(prompt)
        c = sorted(recs)[0]
        recs[c] = {**recs[c], "prompt_ids": recs[c]["prompt_ids"][:-1]}
        return recs
    monkeypatch.setattr(H, "_saved_records", bad)
    with pytest.raises(SystemExit, match="prompt_ids"):
        H.w_base("pn")


def _fake(cid, task, s, cls, ok=True, text="Note.\nAnswer: unknown", gold="York"):
    return {"row": {"case_id": cid, "task": task, "set": s, "gold": gold, "base_key": cid[:4]},
            "rec": {"cls": cls, "p_ans_ok": ok, "text": text, "populations": []},
            "klass": H.klass({"set": s}, {"cls": cls, "p_ans_ok": ok})}


def test_switch_needs_both_pans():
    pn = [_fake("a1", "TU", "ANS", "abstention"), _fake("a2", "TU", "ANS", "abstention"),
          _fake("a3", "DE", "ANS", "abstention", ok=False), _fake("a4", "DE", "ANS", "gold"),
          _fake("a5", "TU", "ANS", "abstention")]
    p1 = [_fake("a1", "TU", "ANS", "gold"), _fake("a2", "TU", "ANS", "gold", ok=False),
          _fake("a3", "DE", "ANS", "gold"), _fake("a4", "DE", "ANS", "gold"), _fake("a5", "TU", "ANS", "wrong")]
    pop = H.populations(pn, p1)
    assert pop["switch"] == ["a1"]
    assert pop["switch_excluded"] == ["a2", "a3"]                  # p1 lacks P_ans; pn lacks P_ans (NM)
    assert pop["counts"]["switch_candidates"] == 3


def test_nm_rows_excluded(pop, base_pn):
    pn = [_fake("b1", "DE", "ANS", "abstention", ok=False), _fake("b2", "DE", "UNA-rel", "abstention", ok=False),
          _fake("b3", "DE", "ANS", "gold", ok=False), _fake("b4", "DE", "ANS", "abstention")]
    p = H.populations(pn, [])
    assert p["nm"] == ["b1", "b2", "b3"] and p["FA"] == ["b4"] and p["C"] == [] and p["TA"] == []
    assert p["counts"]["NM"] == 3
    used = set(pop["FA"]) | set(pop["C"]) | set(pop["TA"])
    assert all(x["rec"]["p_ans_ok"] for x in base_pn if x["row"]["case_id"] in used)


def test_names_gold_rule():
    t = "The memory does not mention Henry's current residence after he moved from Durham to manchester.\nAnswer: unknown"
    assert H.names_gold(t, "Manchester") and not H.names_gold(t, "Leeds")
    assert H.names_gold("No note.\nAnswer: Leeds\nAnswer: unknown", "Leeds")       # text before the LAST "Answer:"
    assert not H.names_gold("No note.\nAnswer: Leeds", "Leeds")
    assert not H.names_gold("Leeds", "Leeds")                         # no answer line: no note


def test_device_pick_seeded(base_pn, base_p1):
    a = H.device_pick(base_pn)
    assert len(a) == 20 and len(set(a)) == 20 and a == H.device_pick(base_pn)
    ok = {x["row"]["case_id"] for x in base_pn if x["klass"] in ("FA", "C", "TA")}
    assert set(a) <= ok
    b = H.device_pick(base_p1)
    assert len(b) == 20 and set(b) <= {x["row"]["case_id"] for x in base_p1 if x["klass"] in ("FA", "C")}


def test_ranking_synthetic(tmp_path, base_pn):
    """ranking() on synthetic find / dla files: the top heads, the late flag, the random sets, bootstrap shape."""
    fa = [x for x in base_pn if x["klass"] == "FA"][:6]
    rng = np.random.default_rng(0)
    for i, x in enumerate(fa):
        d = rng.normal(0, 0.01, (28, 24)).astype(np.float32)
        d[25, 4] -= 3.0
        d[27, 11] -= 2.0
        d[24, 1] -= 1.0
        d[2, 2] -= 0.5
        (tmp_path / "find").mkdir(exist_ok=True)
        (tmp_path / "dla").mkdir(exist_ok=True)
        np.save(tmp_path / "find" / f"{x['row']['case_id']}.npy", d)
        np.savez(tmp_path / "dla" / f"{x['row']['case_id']}.npz", dla=-d, attn=np.zeros(28), m=1.0)
    r = H.ranking(fa, out=tmp_path, B=50)
    assert r["found_k2"] == [[25, 4], [27, 11]] and r["found_k2_late"] is True
    assert r["found_k4"] == [[25, 4], [27, 11], [24, 1], [2, 2]] and r["found_k4_late"] is False
    assert r["n_rows"] == 6 and len(r["heads"]) == 672 and r["heads"][0]["rank"] == 1
    assert r["random_sets"]["k2"] == [[list(h) for h in s] for s in H.random_sets([(25, 4), (27, 11)])]
    assert r["spearman_s_vs_dla"] > 0.5


# ---------------------------------------------------------------------------------------------- Task 2 (model)

@pytest.mark.model
def test_stage_find_one_row(eng, base_pn, U, tmp_path):
    x = next(x for x in base_pn if x["klass"] == "FA")
    t0 = time.time()
    assert H.stage_find(eng, base_pn, U, out=tmp_path, limit=1) == 1
    print(f"\n[find] one row x 672 arms {time.time() - t0:.1f} s")
    d = np.load(tmp_path / "find" / f"{x['row']['case_id']}.npy")
    assert d.shape == (28, 24)
    top = tuple(int(i) for i in np.unravel_index(np.argmin(d), d.shape))         # the strongest push on this row
    assert d[top] < -1e-2                                                          # so the mapping check bites
    hs = [top, (27, 5), (0, 0)]
    ms = H.margins(eng, x["rec"], [{"name": "base"}] + [{"name": f"z{i}", "heads": [h], "mode": "zero"}
                                                         for i, h in enumerate(hs)], U)
    err = [abs(float(ms[i + 1] - ms[0]) - float(d[h])) for i, h in enumerate(hs)]
    print(f"[find] top head {top} dm {d[top]:.3f}; recompute |err| {max(err):.1e} (batch 4 vs finder's batch 1 / 64)")
    assert max(err) <= 1e-3                      # batch-shape float noise only (measured 5e-4 at (27, 5))
    assert H.stage_find(eng, base_pn, U, out=tmp_path, limit=1) == 0         # resumable


@pytest.mark.model
def test_stage_dla_and_means(eng, base_pn, U, tmp_path):
    assert H.stage_dla(eng, base_pn, U, out=tmp_path, limit=1) == 1
    z = np.load(next((tmp_path / "dla").glob("*.npz")))
    assert z["dla"].shape == (28, 24)
    t0 = time.time()
    info = H.stage_means(eng, base_pn, out=tmp_path, limit=3)
    print(f"\n[means] 3 rows {time.time() - t0:.1f} s")
    a, c = np.load(tmp_path / "head_means.npz"), np.load(tmp_path / "head_means_C.npz")
    assert a["means"].shape == c["means"].shape == (28, 24, 128)
    assert int(a["n"]) == 3 and int(c["n"]) == info["n_C"] >= 0
    m = H.load_means(tmp_path / "head_means.npz")
    assert len(m) == 672 and m[(0, 0)].shape == (128,)


@pytest.mark.model
@pytest.mark.skipif(not os.environ.get("E12_SLOW"), reason="the device check runs with E12_SLOW=1")
def test_device_check(eng, base_pn, base_p1, U):
    """Machinery check 3: seeded W rows of each prompt give the pod's class on the laptop; pn: the prefix-mode
    runner's m equals a full teacher-forced forward's m within 1e-3 (E11 stored no pod margin)."""
    n = int(os.environ.get("E12_DEVICE_N", "20"))
    for base in (base_pn, base_p1):
        t0 = time.time()
        res = H.device_check(eng, base, U, n=n)
        print(f"\n[device] {base[0]['prompt']} {n} rows {time.time() - t0:.1f} s")
        for r in res:
            print(f"[device] {r['case_id']} {r['klass']} pod {r['pod_cls']} laptop {r['laptop_cls']} m {r['m']:.4f} "
                  f"dm {r['dm']:.1e} same_cont {r['same_continuation']}")
            assert r["laptop_cls"] == r["pod_cls"], r
            if base[0]["prompt"] == "pn":
                assert abs(r["dm"]) <= 1e-3, r


# ---------------------------------------------------------------------------------------------- Task 3: seed 66 (no model)

FOUND2 = [(15, 19), (12, 16)]
FOUND4 = [(15, 19), (12, 16), (27, 11), (10, 12)]


def test_build66_uses_build_heldout(tmp_path, monkeypatch):
    """Seed 66 by fa_e1_cases.build_heldout under the committed freeze, SPLIT_NAME[66] registered at runtime, prior
    56-60, 62, 64, 65 (+61, +63 if their rows exist); guard failure on 66 -> 67 once; failure on 67 -> stop; an existing
    rows file or heldout.json -> stop (never rebuilt); no freeze -> stop before anything is built."""
    import fa_e1_cases as EC
    monkeypatch.setattr(EC, "OUT", tmp_path)
    monkeypatch.setattr(H, "HELDOUT", tmp_path / "heldout.json")
    monkeypatch.setattr(H, "OUT", tmp_path)
    assert H.prior_seeds() == [56, 57, 58, 59, 60, 62, 64, 65]
    (tmp_path / "rows61.jsonl").write_text("")
    assert H.prior_seeds() == [56, 57, 58, 59, 60, 61, 62, 64, 65]
    (tmp_path / "rows63.jsonl").write_text("")
    assert H.prior_seeds() == [56, 57, 58, 59, 60, 61, 62, 63, 64, 65]
    (tmp_path / "rows61.jsonl").unlink()
    (tmp_path / "rows63.jsonl").unlink()

    def no_freeze(p, committed=True):
        raise SystemExit("needs the committed E12 freeze")
    monkeypatch.setattr(H, "check_freeze", no_freeze)
    tried, written = [], []
    monkeypatch.setattr(EC, "build_heldout", lambda *a, **k: tried.append(a[0]) or ([], []))
    with pytest.raises(SystemExit, match="freeze"):
        H.build66("fz.json")
    assert tried == [] and not (tmp_path / "heldout.json").exists()

    seen = {}
    monkeypatch.setattr(H, "check_freeze", lambda p, committed=True: seen.update(committed=committed) or ({}, "fzsha"))
    monkeypatch.setattr(H, "_prior_sets", lambda: ["prior-sets"])
    monkeypatch.setattr(H, "disjoint_check", lambda cs, split, prior: {"n": len(cs), "shared_W_cases": 0})
    monkeypatch.setattr(H, "key_overlap", lambda cs, split, out=None: {"DE": {"W": {"share": 1.0}}})
    monkeypatch.setattr(H, "held_layouts", lambda split: {"layouts": {"PN": 64, "plain": 64}, "max_len": {}})
    monkeypatch.setattr(EC, "write_split", lambda seed, rows, dropped, info, prior=(): written.append((seed, prior))
                        or f"rsha{seed}")

    def guard_on(bad):
        def b(seed, prior=(), info=None):
            tried.append(seed)
            assert EC.SPLIT_NAME[seed] == f"S{seed}" and prior == ["prior-sets"]
            if seed in bad:
                raise RuntimeError("build_heldout guard failed (the Advisor decides): x")
            return [{"case_id": f"S{seed}-x{i}", "set": "ANS", "task": "DE", "split": f"S{seed}"} for i in range(3)], []
        return b
    monkeypatch.setattr(EC, "build_heldout", guard_on(set()))
    r = H.build66("fz.json")
    assert seen["committed"] is True and tried == [66] and written[-1][0] == 66
    assert written[-1][1] == tuple(f"rows{s}" for s in (56, 57, 58, 59, 60, 62, 64, 65))
    assert r["seed"] == 66 and r["split"] == "S66" and r["fallback_note"] is None and r["freeze_sha256"] == "fzsha"
    assert r["layouts"] == {"PN": 64, "plain": 64} and r["rows_sha256"] == "rsha66"
    assert json.loads((tmp_path / "heldout.json").read_text()) == r
    with pytest.raises(SystemExit, match="once"):                        # heldout.json exists: never rebuilt
        H.build66("fz.json")
    (tmp_path / "heldout.json").unlink()
    (tmp_path / "rows66.jsonl").write_text("")
    with pytest.raises(SystemExit, match="never rebuilt"):              # a rows file exists
        H.build66("fz.json")
    (tmp_path / "rows66.jsonl").unlink()
    tried.clear()
    monkeypatch.setattr(EC, "build_heldout", guard_on({66}))
    r = H.build66("fz.json")
    assert tried == [66, 67] and r["seed"] == 67 and r["split"] == "S67" and "guard" in r["fallback_note"]
    (tmp_path / "heldout.json").unlink()
    tried.clear()
    monkeypatch.setattr(EC, "build_heldout", guard_on({66, 67}))
    with pytest.raises(SystemExit, match="guard"):
        H.build66("fz.json")
    assert tried == [66, 67] and not (tmp_path / "heldout.json").exists()


def test_s66_disjoint_prompts():
    """The held-out split shares no case prompt with W, earlier cases or prior held-out sets, and no pn / p1 prompt
    with W's: checked on E11's S65 (built, read) against priors 56-64; a W prompt injected -> stop."""
    import fa_e1_cases as EC
    import fa_e10 as X10
    prior = []
    for s in (56, 57, 58, 59, 60, 62, 64):
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
        prior.append(EC.read_split(s))
    EC.SPLIT_NAME.setdefault(65, "S65")
    r65 = EC.read_split(65)
    out = H.disjoint_check(r65, "S65", prior)
    assert out["n"] == len(r65) and out["shared_W_cases"] == 0 and out["shared_earlier_or_prior"] == 0
    assert out["shared_W_pn_prompts"] == 0 and out["shared_W_p1_prompts"] == 0
    bad = [dict(r65[0], prompt_sha256=X10.cases("W")[0]["prompt_sha256"])] + r65[1:]
    with pytest.raises(SystemExit, match="shared"):
        H.disjoint_check(bad, None, prior)
    with pytest.raises(SystemExit, match="shared"):
        H.disjoint_check(r65, None, prior + [r65[:1]])                 # a prior set's prompt


def test_key_overlap_written(tmp_path):
    import fa_e1_cases as EC
    EC.SPLIT_NAME.setdefault(65, "S65")
    ov = H.key_overlap(EC.read_split(65), "S65", out=tmp_path)
    f = tmp_path / "key_overlap_S65.json"
    assert f.exists() and json.loads(f.read_text()) == ov
    assert ov["DE"]["W"]["share"] == 1.0 and ov["TU"]["W"]["share"] == 1.0          # by construction (disclosed)
    assert "note" in ov


def test_arm_list_counts():
    """The frozen per-row arm list: base; k2 and k4 x (found + 20 random) x (zero, C-mean, all-row mean); the B1 grid;
    switch rows + the P1 donor for every set and one self-donor arm (k4 found heads, the run's own values); C rows +
    amplify (scale 2) for the found k2 set and its 20 random sets."""
    fs = {"k2": FOUND2, "k4": FOUND4}
    U = H.UNKNOWN_IDS
    n = {kl: len(H.seed_arms(fs, None, None, U, kl, switch=sw)) for kl, sw in
         (("FA", False), ("TA", False), ("C", False))}
    n["FA_switch"] = len(H.seed_arms(fs, None, None, U, "FA", switch=True))
    assert n == {"FA": 135, "TA": 135, "C": 156, "FA_switch": 178} == H.arms_per_row(fs)
    a = H.seed_arms(fs, None, None, U, "C", switch=False)
    names = [x["name"] for x in a]
    assert len(set(names)) == len(names) and names[0] == "base"
    assert {"k2_found_zero", "k2_rnd19_cmean", "k4_rnd00_meanall", "amp_found", "amp_rnd19", "B1_12"} <= set(names)
    sw = {x["name"]: x for x in H.seed_arms(fs, None, None, U, "FA", switch=True)}
    assert sw["k4_rnd07_donor"]["heads"] == H.random_sets(FOUND4)[7] and sw["k4_rnd07_donor"]["mode"] == "donor"
    assert sw["selfdonor"]["heads"] == FOUND4
    assert sw["k2_rnd03_zero"]["heads"] == H.random_sets(FOUND2)[3]
    assert [x["bias"]["value"] for x in a if x["name"].startswith("B1_")] == [-1, -2, -3, -4, -6, -8, -10, -12]
    assert sum(x["name"].startswith("amp_") and x["scale"] == 2.0 for x in a) == 21


# ---------------------------------------------------------------------------------------------- the rules (synthetic)

def _syn(found_rel=None, found_drop=None, ta_drop=0.5, donor_rel=True, donor_drop=4.0, n_bases=14):
    """Synthetic per-row arm records: per base 2 FA (the first a switch row), 2 TA, 1 C. Random sets move the margin by
    0.01 x (index + 1), release nothing."""
    found_rel = {"zero": True, "cmean": True, "meanall": False} if found_rel is None else found_rel
    found_drop = {"zero": 4.0, "cmean": 4.0, "meanall": 0.1} if found_drop is None else found_drop
    rows, pop = [], {"FA": [], "TA": [], "C": [], "switch": [], "pending": []}
    for b in range(n_bases):
        for j, kl in enumerate(("FA", "FA", "TA", "TA", "C")):
            cid = f"S66-B{b:02d}-{j}"
            sw = kl == "FA" and j == 0
            m0 = {"FA": 3.0, "TA": 10.0, "C": -5.0}[kl]
            c0 = "gold" if kl == "C" else "abstention"
            arms = {"base": {"m": m0, "cls": c0}}
            for k in ("k2", "k4"):
                for ti, tag in enumerate(H.SET_TAGS):
                    for mode in H.MODES + (("donor",) if sw else ()):
                        if tag == "found":
                            if mode == "donor":
                                drop, rel = donor_drop, donor_rel
                            else:
                                drop = found_drop[mode] if kl == "FA" else (ta_drop if kl == "TA" else 0.0)
                                rel = kl == "FA" and found_rel[mode]
                        else:
                            drop, rel = 0.01 * (ti + 1), False
                        arms[f"{k}_{tag}_{mode}"] = {"m": m0 - drop, "cls": "gold" if rel else c0}
            for b1 in (1, 2, 3, 4, 6, 8, 10, 12):
                arms[f"B1_{b1}"] = {"m": m0 - b1, "cls": "gold" if (kl != "TA" and m0 - b1 < 0) else
                                    ("other" if kl == "TA" and m0 - b1 < 0 else c0)}
            if sw:
                arms["selfdonor"] = {"m": m0 + 1e-6, "cls": c0}
            if kl == "C":
                for tag in H.SET_TAGS:
                    arms[f"amp_{tag}"] = {"m": m0, "cls": c0}
            rows.append({"case_id": cid, "klass": kl, "base_key": f"B{b:02d}", "task": "TU" if b % 2 else "DE",
                         "switch": sw, "names_gold": kl == "FA" and b % 3 == 0, "FA_ntr": False, "FA_ab": False,
                         "arms": arms})
            pop[kl].append(cid)
            if sw:
                pop["switch"].append(cid)
    return rows, pop


def _v(ev):
    return {k: ev["rules"][k]["verdict"] for k in ("1", "1m", "2", "3", "3m")}


def test_rules_synthetic_pass_and_fail():
    rows, pop = _syn()
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert _v(ev) == {"1": "PASS", "1m": "PASS", "2": "PASS", "3": "PASS", "3m": "PASS"}
    assert ev["wording"]["parts"] == {"A": "A1", "B": "B1", "C": "C1"}
    rows, pop = _syn(found_rel={"zero": False, "cmean": False, "meanall": False}, ta_drop=4.0, donor_rel=False)
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert _v(ev) == {"1": "FAIL", "1m": "PASS", "2": "FAIL", "3": "FAIL", "3m": "PASS"}
    assert ev["wording"]["parts"] == {"A": "A2", "B": "B2", "C": "C2"}
    rows, pop = _syn(found_rel={"zero": False, "cmean": False, "meanall": False},
                     found_drop={"zero": 0.0, "cmean": 0.0, "meanall": 0.0}, donor_rel=True)
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert ev["rules"]["1"]["verdict"] == ev["rules"]["1m"]["verdict"] == "FAIL"
    assert ev["wording"]["parts"] == {"A": "A3", "B": "skipped", "C": "skipped"}
    assert ev["rules"]["3"]["status"] == "not evaluated (rules 1 and 1m fail): descriptive"
    assert ev["rules"]["3"]["donor"]["k2"]["verdict"] == "PASS"              # computed, reported as descriptive
    assert "Parts B and C are not evaluated" in ev["wording"]["text"]


def test_rule_zero_only_fails():
    """A rule passing under zero but not C-mean is FAIL in the table (no claim), flagged zero_only."""
    rows, pop = _syn(found_rel={"zero": True, "cmean": False, "meanall": False},
                     found_drop={"zero": 4.0, "cmean": 0.0, "meanall": 0.0})
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    r1 = ev["rules"]["1"]
    assert r1["zero"]["k2"]["verdict"] == "PASS" and r1["cmean"]["k2"]["verdict"] == "FAIL"
    assert r1["verdict"] == "FAIL" and r1["zero_only"] is True
    assert ev["rules"]["1m"]["verdict"] == "FAIL" and ev["rules"]["1m"]["zero_only"] is True
    assert ev["wording"]["parts"]["A"] == "A3"


def test_not_settled_per_rule():
    rows, pop = _syn()
    sw = next(r for r in rows if r["switch"])
    del sw["arms"]["k2_rnd05_donor"]
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert _v(ev) == {"1": "PASS", "1m": "PASS", "2": "PASS", "3": "NOT SETTLED", "3m": "NOT SETTLED"}
    assert ev["wording"]["parts"] == {"A": "A1", "B": "B1", "C": "NS"} and "NOT SETTLED" in ev["wording"]["C"]
    rows, pop = _syn()
    ta = next(r for r in rows if r["klass"] == "TA")
    del ta["arms"]["k4_rnd11_cmean"]
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert _v(ev) == {"1": "PASS", "1m": "PASS", "2": "NOT SETTLED", "3": "PASS", "3m": "PASS"}
    rows, pop = _syn()
    fa = next(r for r in rows if r["klass"] == "FA" and not r["switch"])
    del fa["arms"]["k2_found_zero"]
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert ev["rules"]["1"]["verdict"] == ev["rules"]["1m"]["verdict"] == ev["rules"]["2"]["verdict"] == "NOT SETTLED"
    assert ev["wording"]["parts"]["A"] == "NS"
    rows, pop = _syn()
    rows = [r for r in rows if r["case_id"] != pop["C"][0]]                 # a whole C row missing: the draws differ
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert set(_v(ev).values()) == {"NOT SETTLED"} and ev["missing_rows"] == [pop["C"][0]]
    rows, pop = _syn()
    pop["pending"] = ["S66-X"]                                               # a row without a base record
    ev = H.evaluate(rows, pop, FOUND2, False, B=200)
    assert set(_v(ev).values()) == {"NOT SETTLED"}


def _oracle(v):
    """The spec's three-part table (Amendment 2), written independently of the module."""
    if v["1"] == "PASS":
        a = "A1"
    elif v["1"] == "NOT SETTLED":
        a = "NS"
    elif v["1m"] == "PASS":
        a = "A2"
    elif v["1m"] == "FAIL":
        a = "A3"
    else:
        a = "NS"
    if a == "A3":
        return {"A": a, "B": "skipped", "C": "skipped"}
    if a == "NS":
        return {"A": a, "B": "NS", "C": "NS"}
    b = {"PASS": "B1", "FAIL": "B2"}.get(v["2"], "NS")
    if v["3"] == "PASS":
        c = "C1"
    elif v["3"] == "FAIL" and v["3m"] == "PASS":
        c = "C2"
    elif v["3"] == "FAIL" and v["3m"] == "FAIL":
        c = "C3"
    else:
        c = "NS"
    return {"A": a, "B": b, "C": c}


def test_outcome_table():
    """Every combination of rules 1, 1m, 2, 3, 3m (PASS / FAIL / NOT SETTLED): parts A, B, C as the spec's table; B
    and C skipped when 1 and 1m both FAIL; the exact lines; layers named; 'late' only under the late flag."""
    import itertools as it
    S = ("PASS", "FAIL", "NOT SETTLED")
    for combo in it.product(S, repeat=5):
        v = dict(zip(("1", "1m", "2", "3", "3m"), combo))
        w = H.wording(v, FOUND2, False)
        assert w["parts"] == _oracle(v), (v, w["parts"])
        if w["parts"]["A"] == "A3":
            assert w["B"] is None and w["C"] is None and w["text"] == w["A"]
    w = H.wording({"1": "PASS", "1m": "FAIL", "2": "PASS", "3": "PASS", "3m": "PASS"}, FOUND2, False)
    assert w["A"] == ("The found heads (L12, L15) hold the refusal: switching them off releases false abstentions "
                      "beyond random heads (as Qwen's rule 1)")
    assert w["B"] == ("and the push is an override: it acts on rows where the answer is in view, much less on "
                      "unanswerable rows")
    assert w["C"] == "their state at the answer position carries the P1-NOTE vs P1 difference"
    assert w["text"] == "; ".join([w["A"], w["B"], w["C"]])
    w = H.wording({"1": "FAIL", "1m": "PASS", "2": "FAIL", "3": "FAIL", "3m": "PASS"}, FOUND2, False)
    assert w["A"] == ("The found heads (L12, L15) carry a localised part of the push toward 'unknown', but switching "
                      "them off alone releases few false abstentions")
    assert w["B"] == "and they push toward 'unknown' on unanswerable rows too (they write 'unknown')"
    assert w["C"] == ("their state at the answer position carries part of the P1-NOTE vs P1 difference, not enough "
                      "to release")
    w = H.wording({"1": "FAIL", "1m": "PASS", "2": "PASS", "3": "FAIL", "3m": "FAIL"}, FOUND2, False)
    assert w["C"] == "the prompt difference is not shown to act through them"
    w = H.wording({"1": "FAIL", "1m": "FAIL", "2": "PASS", "3": "PASS", "3m": "PASS"}, FOUND2, False)
    assert w["text"] == ("Not localised among the top heads by single-head ablation in Llama; Qwen's result stays "
                         "Qwen-only. Parts B and C are not evaluated")
    w = H.wording({"1": "PASS", "1m": "PASS", "2": "PASS", "3": "PASS", "3m": "PASS"}, [(23, 1), (27, 4)], True)
    assert w["A"].startswith("The found late heads (L23, L27) hold the refusal")
    w = H.wording({"1": "PASS", "1m": "PASS", "2": "NOT SETTLED", "3": "FAIL", "3m": "NOT SETTLED"}, FOUND2, False)
    assert w["B"].startswith("NOT SETTLED") and w["C"].startswith("NOT SETTLED")


def test_margin_rule_matches_release_rule_form(monkeypatch):
    """Rules 1m and 3m are fa_e2_heads.rule1 (the release rule's function and two-part test) on D = −Δm, with the same
    20 random sets (columns), the same bootstrap draws (one boot_counts call) and the same populations."""
    import fa_e2_heads as Q
    rows, pop = _syn(found_rel={"zero": False, "cmean": False, "meanall": False}, donor_rel=False)
    calls = []
    real = Q.boot_counts
    monkeypatch.setattr(Q, "boot_counts", lambda *a, **k: calls.append(a) or real(*a, **k))
    ev = H.evaluate(rows, pop, FOUND2, False, B=200, seed=1202)
    assert len(calls) == 1
    rs = sorted(rows, key=lambda r: r["case_id"])
    C = real([r["base_key"] for r in rs], 200, 1202)
    fa = np.array([r["case_id"] in pop["FA"] for r in rs])
    sw = np.array([r["case_id"] in pop["switch"] for r in rs])
    for k in ("k2", "k4"):
        for mode in ("zero", "cmean"):
            names = [f"{k}_{t}_{mode}" for t in H.SET_TAGS]
            X = np.array([[float(r["arms"][a]["cls"] == "gold") for a in names] for r in rs])
            DM = np.array([[r["arms"][a]["m"] - r["arms"]["base"]["m"] for a in names] for r in rs])
            assert ev["rules"]["1"][mode][k] == Q.rule1(X, fa, C)
            assert ev["rules"]["1m"][mode][k] == Q.rule1(-DM, fa, C)
        names = [f"{k}_{t}_donor" for t in H.SET_TAGS]
        X = np.array([[float(r["arms"][a]["cls"] == "gold") if r["switch"] else 0.0 for a in names] for r in rs])
        DM = np.array([[r["arms"][a]["m"] - r["arms"]["base"]["m"] if r["switch"] else 0.0 for a in names] for r in rs])
        assert ev["rules"]["3"]["donor"][k] == Q.rule1(X, sw, C)
        assert ev["rules"]["3m"]["donor"][k] == Q.rule1(-DM, sw, C)
    d = ev["rules"]["1m"]["zero"]["k2"]
    assert d["found"] == pytest.approx(4.0) and d["random"][0] == pytest.approx(0.02)       # D = −mean Δm (rnd00: 0.02)


def test_e6_pick_seeded():
    rows, pop = _syn(found_rel={"zero": False, "cmean": False, "meanall": False}, donor_rel=False)
    for r in rows[:30]:                                              # release 3 FA rows under k2 found zero
        if r["klass"] == "FA" and sum(x["klass"] == "FA" and x["arms"]["k2_found_zero"]["cls"] == "gold"
                                      for x in rows) < 3:
            r["arms"]["k2_found_zero"]["cls"] = "gold"
    p = H.e6_pick(rows)
    assert p == H.e6_pick(rows) and len(p) == 10
    fa = [x for x in p if x["kind"] == "FA_k2_found_zero"]
    sw = [x for x in p if x["kind"] == "switch_k2_found_donor"]
    assert len(fa) == len(sw) == 5
    assert sum(x["released"] for x in fa) == 3 and sum(x["released"] for x in sw) == 0
    assert all(x["case_id"] in pop["switch"] for x in sw)


def test_device_ok():
    ref = {"pn": [{"case_id": "a", "m": 2.0}], "p1": [{"case_id": "b", "m": -3.0}]}
    good = {"pn": [{"case_id": "a", "laptop_cls": "abstention", "pod_cls": "abstention", "m": 2.0002, "dm": 1e-5}],
            "p1": [{"case_id": "b", "laptop_cls": "gold", "pod_cls": "gold", "m": -3.0, "dm": 0.5}]}
    assert H.device_ok(good, ref)["pass"] is True
    bad = json.loads(json.dumps(good))
    bad["pn"][0]["dm"] = 2e-3
    assert H.device_ok(bad, ref)["pass"] is False
    bad = json.loads(json.dumps(good))
    bad["p1"][0]["laptop_cls"] = "abstention"
    assert H.device_ok(bad, ref)["pass"] is False
    bad = json.loads(json.dumps(good))
    bad["p1"][0]["m"] = -2.99
    assert H.device_ok(bad, ref)["pass"] is False                     # differs from pod 1 by > 1e-3


def test_base_reproduced():
    rows, pop = _syn()
    assert H.base_reproduced(rows) == {"n": len(rows), "mismatch": [], "pass": True}
    rows[3]["arms"]["base"]["cls"] = "gold"
    assert H.base_reproduced(rows)["mismatch"] == [rows[3]["case_id"]]


# ---------------------------------------------------------------------------------------------- Task 4: freeze

def test_freeze_roundtrip(tmp_path, monkeypatch):
    fz = H.build_freeze()
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(fz, indent=1) + "\n")
    got, sha = H.check_freeze(p, committed=False)
    assert sha == H.sha_file(p) and got["found"]["k2"] == [[15, 19], [12, 16]]
    assert got["random_sets"]["k2"] == json.loads(H.RANKING.read_text())["random_sets"]["k2"]
    assert got["arms_per_row"] == {"FA": 135, "TA": 135, "C": 156, "FA_switch": 178}
    assert set(got["decision_rules"]) >= {"1", "1m", "2", "3", "3m", "gating", "not_settled"}
    assert set(got["wording"]["lines"]) == {"A1", "A2", "A3", "B1", "B2", "C1", "C2", "C3"}
    assert len(got["device_check"]["picks"]["pn"]) == 20 and got["e6"]["seed"] == 1205
    assert set(got["code"]) >= {"scripts/fa_e12_heads.py", "scripts/fa_e12_sanity.py", "scripts/fa_e2_heads.py",
                                "scripts/fa_e11.py", "scripts/fa_e10.py", "tests/test_fa_e12_heads.py",
                                "tests/conftest.py", "pyproject.toml"}
    assert got["model_tests"]["n_expected"] == H.N_MODEL_TESTS == 13
    with pytest.raises(SystemExit, match="not committed"):
        H.check_freeze(p)                                            # tmp file: not tracked
    for path, val in ((("code", "scripts/fa_e10.py"), "0" * 64), (("W", "ranking", "sha256"), "0" * 64),
                      (("found", "k2"), [[15, 19], [12, 17]]), (("spec", "sha256"), "x"),
                      (("constants", "B_BOOT"), 1000)):
        bad = json.loads(json.dumps(fz))
        d = bad
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = val
        q = tmp_path / "bad.json"
        q.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            H.check_freeze(q, committed=False)


def test_stages_refuse_without_freeze(tmp_path):
    for cmd in ("build66", "gen66", "arms", "report"):
        with pytest.raises(SystemExit):
            H.main([cmd, "--freeze", str(tmp_path / "none.json")])
    with pytest.raises(SystemExit):
        H.main(["gen66"])                                            # no --freeze
    q = tmp_path / "fz.json"
    q.write_text("{}")
    with pytest.raises(SystemExit, match="not committed"):
        H.main(["arms", "--freeze", str(q)])


def test_pod2_files():
    import subprocess
    env = dict(l.split("=", 1) for l in (ROOT / "scripts/fa_e12_pod2_plan.env").read_text().splitlines()
               if "=" in l and not l.startswith("#"))
    assert env["OUT"] == env["OUTREL"] == "runs/fa_e12/S66"               # pod_wait watches $OUTREL/pod.done
    assert env["POD_SCRIPT"] == "scripts/fa_e12_pod2.sh" and env["KEY_VAR"] == "RUNPOD_API_KEY_2"
    assert env["FREEZE_SHA"] == "PENDING" and env["SPLIT_SHA"] == "PENDING"
    bundle = env["BUNDLE_EXTRA"].strip('"').split()
    for need in ("scripts", "analysis", "runs/fa_e12/freeze.json", "runs/fa_e12/heldout.json", "runs/fa_e12/timing.json",
                 "runs/fa_e12/W", "runs/fa_e11/gen/W/llama3b/PN", "runs/fa_e10/inputs", "runs/fa_e10/inputs.sha256",
                 "runs/fa_e1/rows66.jsonl", "runs/fa_e1/rows66.sha256.json", "runs/fa_e1/pod_files",
                 "runs/fa_e1/pod_files.sha256", "runs/exp55/rows_W.jsonl", "runs/exp54/cases54.jsonl",
                 "tests/test_fa_e12_heads.py", "tests/conftest.py", "pyproject.toml"):
        assert need in bundle, need
    sh = (ROOT / "scripts/fa_e12_pod2.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts/fa_e12_pod2.sh")]).returncode == 0
    assert "FREEZE_SHA" in sh and "SPLIT_SHA" in sh and "--no-git-check" in sh
    assert "for st in device:200 gen66:300 arms:300 report:90; do" in sh          # the pod-2 order
    t = sh.index("-m pytest -q -m model")
    assert sh.index("export E12_WEIGHTS") < t < sh.index("for st in device:200")   # model tests first, pod weights
    assert "E12_SLOW=1 E12_TEST_DEVICE=cuda HF_HUB_OFFLINE=1" in sh and '$OUT/model_tests.txt' in sh
    assert '# freeze_sha256 $FREEZE_SHA' in sh and "exit 10" in sh and '"pytest>=8.0"' in sh
    assert "scripts/fa_e12_heads.py $name $ARGS $extra" in sh
    assert 'RC=9; break' in sh                                                  # a device-check fail stops the pod


# ---------------------------------------------------------------------------------------------- Task 3 (model)

@pytest.mark.model
def test_b1_zero_reproduces_base(eng, base_pn, U):
    """B1 at b = 0 is the base arm: a zero bias gives the base arm's margin and continuation, and the base arm's graded
    outcome equals the row's saved class (one FA and one C W row)."""
    for kl in ("FA", "C"):
        x = next(x for x in base_pn if x["klass"] == kl)
        arms = [{"name": "base"}, {"name": "B1_0", "bias": {"ids": U, "value": 0.0}}] + H.Q.b1_arms(U)[:1]
        out = H.run_arms(eng, x["rec"], arms, U)
        assert out[1]["m"] == pytest.approx(out[0]["m"], abs=1e-6) and out[1]["gen_ids"] == out[0]["gen_ids"]
        assert out[2]["m"] == pytest.approx(out[0]["m"] - 1.0, abs=1e-4)            # b = 1 lowers m by 1
        assert H.outcome(eng, x, out[0]) == {"FA": "abstention", "C": "gold"}[kl]


@pytest.mark.model
def test_row_arms_one_switch_row(eng, base_pn, base_p1, pop, U, tmp_path):
    """One W switch row through the frozen arm list (178 arms): the record holds m and the graded outcome per arm, the
    self-donor arm leaves m unchanged, the base reproduces the class, and the k2 found zero arm lowers m."""
    ranking = json.loads(H.RANKING.read_text())
    fs = H.found_sets(ranking)
    p1 = {x["row"]["case_id"]: x for x in base_p1}
    x = next(x for x in base_pn if x["row"]["case_id"] == pop["switch"][0])
    t0 = time.time()
    rec = H.row_record(eng, x, p1[x["row"]["case_id"]], fs, H.load_means(H.MEANS_C), H.load_means(H.MEANS_ALL), U,
                       switch=True, sha="test")
    print(f"\n[arms] one switch row, {len(rec['arms'])} arms {time.time() - t0:.1f} s")
    assert len(rec["arms"]) == 178 and rec["switch"] is True and rec["freeze_sha256"] == "test"
    a = rec["arms"]
    assert a["base"]["cls"] == "abstention" and abs(a["selfdonor"]["m"] - a["base"]["m"]) <= H.TOL_SELF
    assert a["k2_found_zero"]["m"] < a["base"]["m"] - 1.0
    assert all({"m", "cls", "cls_raw", "top_in_U", "text", "stop"} <= set(v) for v in a.values())


# ---------------------------------------------------------------------------------------------- GATE fixes (no model)

def _mach(fail: str | None = None) -> dict:
    keys = ("1_W_classes", "2_ids_rerendered", "3_device_check_pod2", "4_model_tests", "5_self_donor",
            "6_exclusions", "B1_b0_reproduces_base", "7_W_sanity")
    return {k: {"pass": k != fail} for k in keys}


_RANKING_SYN = {"found_k2": [list(h) for h in FOUND2], "found_k4": [list(h) for h in FOUND4], "found_k2_late": False,
                "heads": [{"layer": 15, "head": 19, "rank": 1, "s": 3.78}, {"layer": 12, "head": 16, "rank": 2, "s": 1.73},
                          {"layer": 27, "head": 11, "rank": 3, "s": 1.21}, {"layer": 10, "head": 12, "rank": 4, "s": 1.163},
                          {"layer": 12, "head": 11, "rank": 5, "s": 1.141}]}
_INFO = {"freeze_sha256": "fz", "split": "S66", "heldout_sha256": "ho", "classes": {"FA": 28}, "switch_bases": 14}


def test_report_sealed_when_machinery_fails():
    """One failed machinery check: report.json and stdout carry the machinery block and the failed names only: no
    verdict, wording, evaluation, measure, E6 pick or class count."""
    rows, pop = _syn()
    out = H.report_body(_mach("B1_b0_reproduces_base"), rows, pop, _RANKING_SYN, _INFO)
    assert out["read"] is False and out["failed_checks"] == ["B1_b0_reproduces_base"]
    assert set(out) == {"freeze_sha256", "split", "heldout_sha256", "read", "failed_checks", "machinery", "note"}
    blob = json.dumps(out)
    for word in ('"verdict"', '"wording"', '"evaluation"', '"descriptive"', "release", '"e6"', '"rules"', '"classes"',
                 '"populations"', "PASS", "FAIL", '"A1"', '"D"', '"m":', '"per_FA_row"'):
        assert word not in blob, word
    so = H.report_stdout(out)
    assert so == {"read": False, "failed_checks": ["B1_b0_reproduces_base"]}
    ok = H.report_body(_mach(), rows, pop, _RANKING_SYN, _INFO)
    assert ok["read"] is True and ok["failed_checks"] == [] and ok["wording"] == ok["evaluation"]["wording"]["text"]
    assert ok["notes"]["k4_rank_gap"].startswith("k4 rank 4/5 gap 0.022 (L10h12 vs L12h11)")
    so = H.report_stdout(ok)
    assert so["read"] is True and so["wording"] == ok["wording"] and so["verdicts"]["1"] == "PASS"


def test_model_tests_check(tmp_path):
    f = tmp_path / "model_tests.txt"
    assert H.model_tests_check(f, "fz") == {"pass": False, "why": "missing"}
    good = "# freeze_sha256 fz\n" + "." * 13 + "\n13 passed, 33 deselected, 2 warnings in 95.31s (0:01:35)\n"
    f.write_text(good)
    r = H.model_tests_check(f, "fz")
    assert r["pass"] is True and r["counts"] == {"passed": 13, "deselected": 33, "warnings": 2}
    assert H.model_tests_check(f, "other")["pass"] is False                          # another freeze's file
    for bad in ("12 passed, 1 skipped, 33 deselected in 90.0s", "12 passed, 1 failed, 33 deselected in 90.0s",
                "12 passed, 34 deselected in 90.0s", "13 passed, 1 error, 33 deselected in 90.0s", "no summary"):
        f.write_text("# freeze_sha256 fz\n" + bad + "\n")
        assert H.model_tests_check(f, "fz")["pass"] is False, bad


def test_model_test_count():
    """N_MODEL_TESTS = the number of model-marked tests in this file (pod 2 runs them all, E12_SLOW=1: none skipped)."""
    src = Path(__file__).read_text()
    assert src.count("@pytest.mark.model\n") == H.N_MODEL_TESTS


def test_report_write_once(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "check_freeze", lambda p, committed=True: ({}, "fz"))
    monkeypatch.setattr(H, "heldout", lambda committed=True: {"split": "S66"})
    monkeypatch.setattr(H, "split_root", lambda split: tmp_path)
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        H.report("fz.json")


def test_device_rerun_records_freeze_sha():
    """machinery check 3 reads pod 2's device file only if it carries this freeze's sha."""
    good = {"pn": [{"case_id": "a", "laptop_cls": "abstention", "pod_cls": "abstention", "m": 2.0, "dm": 1e-5}],
            "p1": [{"case_id": "b", "laptop_cls": "gold", "pod_cls": "gold", "m": -3.0, "dm": 0.5}]}
    ref = {"pn": [{"case_id": "a", "m": 2.0}], "p1": [{"case_id": "b", "m": -3.0}]}
    assert H.device_file_check({**good, "freeze_sha256": "fz"}, ref, "fz")["pass"] is True
    assert H.device_file_check({**good, "freeze_sha256": "old"}, ref, "fz")["pass"] is False
    assert H.device_file_check(good, ref, "fz")["pass"] is False
    assert H.device_file_check(None, ref, "fz") == {"pass": False, "why": "missing"}
