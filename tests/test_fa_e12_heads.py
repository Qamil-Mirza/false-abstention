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
    e = H.engine()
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
