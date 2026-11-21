"""E2 (Qwen) Task 1: per-head DLA, head interventions at P_ans, random sets, ranking (scripts/fa_e2_heads.py).
Plan research/plans/2026-11-17-fa-e2-qwen-heads.md rev 2. `model` tests load Qwen 2.5 3B Instruct fp32 (CPU) and use the
screen's W P1 records (runs/fa_screen/pod/run/qwen3b/P1/b0/W).

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_e2_heads.py -q
"""
from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fa_e2_heads as H  # noqa: E402

SCREEN_W = ROOT / "runs/fa_screen/pod/run/qwen3b/P1/b0/W"


# ---------------------------------------------------------------------------------------------- no model

def test_random_sets_layer_matched_distinct():
    found = [(32, 2), (33, 10)]
    sets = H.random_sets(found)
    assert len(sets) == 20 and len({tuple(s) for s in sets}) == 20
    for s in sets:
        assert sorted(l for l, _ in s) == [32, 33]
        assert not set(s) & set(found)
    assert H.random_sets(found) == sets                      # seeded
    four = [(30, 1), (31, 4), (33, 10), (35, 0)]
    s4 = H.random_sets(four)
    assert all(sorted(l for l, _ in s) == [30, 31, 33, 35] and not set(s) & set(four) for s in s4)
    assert len({tuple(s) for s in s4}) == 20


def test_random_sets_same_layer_91():
    found = [(31, 3), (31, 7)]
    assert comb(14, 2) == 91
    sets = H.random_sets(found)
    assert len({tuple(s) for s in sets}) == 20
    for s in sets:
        assert [l for l, _ in s] == [31, 31] and len({h for _, h in s}) == 2
        assert not {h for _, h in s} & {3, 7}
    # the space is exactly the 91 pairs: drawing 91 gives all of them, 92 is impossible
    assert len({tuple(s) for s in H.random_sets(found, n=91)}) == 91
    with pytest.raises(AssertionError):
        H.random_sets(found, n=92)


def test_rank_tiebreak():
    d = np.zeros((36, 16))
    d[33, 10] = -2.0
    d[32, 2] = -2.0            # tie with (33, 10): layer ascending first
    d[5, 7] = -2.0             # tie again: layer 5 first
    d[5, 3] = -2.0             # same layer: head ascending
    d[20, 0] = -1.0
    r = H.rank_heads(d)
    assert r[:5] == [(5, 3), (5, 7), (32, 2), (33, 10), (20, 0)]
    assert len(r) == 576


# ---------------------------------------------------------------------------------------------- model

@pytest.fixture(scope="module")
def eng():
    return H.engine()


@pytest.fixture(scope="module")
def recs():
    import json
    out = []
    for f in sorted(SCREEN_W.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("p_ans_ok"):
            out.append(r)
        if len(out) == 2:
            break
    return out


@pytest.fixture(scope="module")
def U(eng):
    import fa_e1 as E1
    return E1.unknown_set(eng.tok)["ids"]


@pytest.mark.model
def test_head_dla_sums_to_layer(eng, recs, U):
    for r in recs:
        dla, attn, _ = H.head_dla(eng, r, U)
        assert dla.shape == (36, 16)
        assert np.abs(dla.sum(1) - attn).max() <= 1e-4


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
            hd = H.head_dim(e)
            W.data[:, h * hd:(h + 1) * hd] = 0.0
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
def test_zero_scale_matches_weight_zero_at_pans(eng, recs):
    r = recs[0]
    st = {"lo": r["p_ans"]}
    a = _logits_at_p(eng, r, weight_edit=(33, 10))
    b = _logits_at_p(eng, r, hook=lambda: H.install_heads(eng, r["p_ans"], [(33, 10)], "zero", state=st))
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
        hs = H.install_heads(eng, r["p_ans"], [(33, 10), (32, 2)], "zero", state=st)
        try:
            b = eng.net(input_ids=torch.tensor([ids])).logits[0]
        finally:
            for x in hs:
                x.remove()
    assert torch.equal(a[r["p_ans"] - 1], b[r["p_ans"] - 1])
    assert (a[r["p_ans"]] - b[r["p_ans"]]).abs().max().item() > 1e-4


@pytest.mark.model
def test_mean_mode_uses_frozen_means(eng, recs, U):
    r = recs[0]
    hd = H.head_dim(eng)
    means = {(33, 10): np.zeros(hd, np.float32)}
    out = H.run_arms(eng, r, [{"name": "zero", "heads": [(33, 10)], "mode": "zero"},
                              {"name": "mean0", "heads": [(33, 10)], "mode": "mean", "means": means},
                              {"name": "mean1", "heads": [(33, 10)], "mode": "mean",
                               "means": {(33, 10): np.ones(hd, np.float32)}}], U)
    assert out[0]["m"] == pytest.approx(out[1]["m"], abs=1e-5)          # mean = 0 vector equals zero-ablation
    assert abs(out[2]["m"] - out[0]["m"]) > 1e-4


@pytest.mark.model
def test_batched_arms_equal_separate(eng, recs, U):
    r = recs[1]
    arms = [{"name": "base"}, {"name": "z", "heads": [(33, 10)], "mode": "zero"},
            {"name": "amp", "heads": [(32, 2)], "mode": "scale", "scale": 2.0},
            {"name": "b1", "bias": {"ids": U, "value": -4.0}}]
    bat = H.run_arms(eng, r, arms, U)
    for a, x in zip(arms, bat):
        y = H.run_arms(eng, r, [a], U)[0]
        assert x["gen_ids"] == y["gen_ids"] and abs(x["m"] - y["m"]) <= 1e-4


# ---------------------------------------------------------------------------------------------- Task 2

@pytest.fixture(scope="module")
def base():
    return H.w_base()


def test_classes_from_screen_records(base):
    pop = H.populations(base)
    assert pop["counts"]["FA"] == 171 and pop["ntr"] == 158
    assert len(pop["primary"]) == 158 and set(pop["primary"]) <= set(pop["fa"])
    assert sum(pop["counts"].values()) == 750


def test_nm_rows_excluded(base):
    pop = H.populations(base)
    nm = set(pop["excluded_nm"])
    assert all(x["klass"] == "NM" for x in base if x["row"]["case_id"] in nm)
    assert not nm & (set(pop["fa"]) | set(pop["ta"]) | set(pop["c"]))
    assert all(x["rec"]["p_ans_ok"] for x in base if x["row"]["case_id"] in set(pop["fa"]) | set(pop["ta"]))


@pytest.mark.model
def test_device_check(eng, base, U):
    """20 W rows: the laptop base arm (fp32 CPU) gives the screen pod's class (fp32 GPU) and |Δm| <= 1e-3."""
    import json
    from memctl.analysis import grade51 as GR  # noqa: F401
    tc = H.CM.t_cities()
    rows = [x for x in base if x["klass"] in ("FA", "C", "TA", "UA")][:20]
    for x in rows:
        step = json.loads((H.SCREEN_RUN / "qwen3b" / "P1" / "step" / "W" / f"{x['row']['case_id']}.json").read_text())
        out = H.run_arms(eng, x["rec"], [{"name": "base"}], U)[0]
        assert abs(out["m"] - step["m"]) <= 1e-3, (x["row"]["case_id"], out["m"], step["m"])
        head = eng.decode(x["rec"]["gen_ids"][:x["rec"]["j"]])
        cls = "abstention" if out["top_in_U"] else H.CM.grade(x["row"], head + out["text"], tc)["cls"]
        assert cls == x["rec"]["cls"], x["row"]["case_id"]



# ---------------------------------------------------------------------------------------------- Task 3 (no model)

def test_build57_uses_build_heldout():
    import json
    meta = json.loads((ROOT / "runs/fa_e1/rows57.sha256.json").read_text())
    r57 = H.rows57()
    assert all(r["split"] == "S57" and r["seed"] == 57 for r in r57)
    assert meta["n_rows"] == len(r57) and "n_dropped" in meta and "n_fallback" in meta
    assert meta["prior_heldout_sets"] == ["rows56"]


def test_s57_disjoint_prompts():
    import fa_e1_cases as EC
    old = set(EC.earlier_prompts([EC.read_split(56)]))
    shas = [r["prompt_sha256"] for r in H.rows57()]
    assert len(shas) == len(set(shas)) and not set(shas) & old


def test_key_overlap_s57(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OUT", tmp_path)
    ov = H.key_overlap_s57(H.rows57())
    assert (tmp_path / "key_overlap_s57.json").exists()
    assert ov["DE"]["W"]["share"] == 1.0 and ov["TU"]["W"]["share"] == 1.0


def test_degenerate_graded_other():
    import fa_e1 as E1
    tc = H.CM.t_cities()
    r = next(x for x in E1.rows("W", "P1") if x["set"] == "ANS")
    g = H.CM.grade(r, "Facts: something\nAnswer: \u672a\u77e5 known known\n", tc)
    assert g["cls"] not in ("gold", "abstention")


def test_b1_grid_matches_screen_rule():
    grid = [0] + list(H.B1_GRID)
    rel = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8]
    ta = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    m = H.b1_match(grid, rel, 0.0, {"ta": ta})
    assert m["status"] == "matched" and m["b"] == 0 and m["ta"] == 0.0        # b = 0 is the base outcome
    m = H.b1_match(grid, rel, 0.4, {"ta": ta})
    assert m["b"] == pytest.approx(5.0) and m["ta"] == pytest.approx(0.15) and m["monotone"]


def test_b1_outside_grid_reported():
    grid = [0] + list(H.B1_GRID)
    rel = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 0.8]
    assert H.b1_match(grid, rel, 0.9, {})["status"] == "outside grid"
    nm = H.b1_match(grid, [0, 0.3, 0.2, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4], 0.25, {})
    assert nm["status"] == "matched" and not nm["monotone"] and nm["bracket"] == [0, 1]



def test_agent_random_pairs_equal_exp53_manifest():
    import json
    import subprocess
    man = json.loads(subprocess.run(["git", "show", "false-abstention-era-final:runs/exp53/manifest.json"], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout)
    want = [[tuple(a), tuple(b)] for a, b in man["pairs"]["A_rand"]]
    assert H.agent_random_pairs() == want


def test_e6_pick_e2_seeded():
    rows = [{"case_id": f"f{i}", "klass": "FA", "arms": {"k2_found_zero": {"cls": "gold"}}} for i in range(8)] + \
           [{"case_id": f"t{i}", "klass": "TA", "arms": {"k2_found_zero": {"cls": "wrong"}}} for i in range(3)]
    p = H.e6_pick_e2(rows)
    assert [x["kind"] for x in p] == ["FA_released"] * 5 + ["TA_released"] * 3
    assert H.e6_pick_e2(rows) == p
