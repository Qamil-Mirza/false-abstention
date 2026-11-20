"""A2 (scripts/fa_a2.py): plan research/plans/2026-11-19-fa-a1-a4-analyses.md tests. `model` tests load Qwen 2.5 3B
Instruct fp32 (CPU) with E2's W base records; the Gemma and Phi DLA identities run on tiny random-weight models of
the same classes (the sandwich norm and the (1 + w) gain are what differ).

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python -m pytest tests/test_fa_a2.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_a2 as A2  # noqa: E402


# ---------------------------------------------------------------------------------------------- no model

def test_p1_is_p2_plus_option_phrases():
    import fa_e1 as E1
    p2 = {r["case_id"]: r["prompt"] for r in E1.rows("W", "P2")}
    for r in E1.rows("W", "P1"):
        t = r["prompt"]
        for ph in A2.OPTION_PHRASES:
            assert t.count(ph) == 1
            t = t.replace(ph, "")
        assert " ".join(t.split()) == " ".join(p2[r["case_id"]].split())
        assert all(ph not in p2[r["case_id"]] for ph in A2.OPTION_PHRASES)


def test_random_keys_match_count_and_avoid_option():
    opt = [5, 6, 7, 30, 31]
    ks = A2.random_keys("W-DE00_ANSa_H0", opt, range(200))
    assert len(ks) == 20 and len({tuple(k) for k in ks}) == 20
    for k in ks:
        assert len(k) == len(opt) and not set(k) & set(opt) and max(k) < 200
    assert ks == A2.random_keys("W-DE00_ANSa_H0", opt, range(200))           # seeded, order-free
    assert ks != A2.random_keys("W-DE00_ANSb_H0", opt, range(200))


def test_knock_arms_layout():
    seg = {"option": [3, 4, 5]}
    arms = A2.knock_arms("W-x", seg, 50, [1, 2])
    names = [a["name"] for a in arms]
    assert names[:2] == ["base", "ko_option"] and sum(n.startswith("ko_rnd") for n in names) == 20
    assert sum(n.startswith("B1_") for n in names) == 8
    ed = A2.edits_for(arms)
    assert set(ed) == {33, 28}
    for l, items in ed.items():
        assert {h for _, h, _ in items} == {dict(A2.FOUND)[l]}
        assert len(items) == 21                                               # ko_option + 20 random, not base / B1


# ---------------------------------------------------------------------------------------------- tiny models

def _tiny(kind: str):
    import torch
    torch.manual_seed(0)
    if kind == "gemma":
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig
        cfg = Gemma3TextConfig(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=24, sliding_window=16,
                               max_position_embeddings=128)
        net = Gemma3ForCausalLM(cfg).eval()
        for m in net.modules():                                    # random gains, so (1 + w) matters
            if "RMSNorm" in type(m).__name__:
                m.weight.data.normal_(0, 0.5)
    else:
        from transformers import Phi3Config, Phi3ForCausalLM
        cfg = Phi3Config(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                         partial_rotary_factor=0.75, pad_token_id=0, tie_word_embeddings=True)
        net = Phi3ForCausalLM(cfg).eval()
        for m in net.modules():
            if "RMSNorm" in type(m).__name__:
                m.weight.data.normal_(1, 0.5)
    return net, net.model.layers


@pytest.mark.parametrize("kind", ["gemma", "phi"])
def test_dla_sums_to_layer_tiny(kind):
    net, layers = _tiny(kind)
    ids = list(range(3, 40))
    dla, attn, info = A2.head_dla_family(net, layers, ids, [7, 9, 11])
    assert dla.shape == (3, 4)
    assert np.abs(dla.sum(1) - attn).max() <= 1e-4
    assert np.abs(attn).max() > 1e-4


def test_gemma_sandwich_detected():
    net, layers = _tiny("gemma")
    assert A2.sandwich(layers[0]) is layers[0].post_attention_layernorm
    net2, layers2 = _tiny("phi")
    assert A2.sandwich(layers2[0]) is None


# ---------------------------------------------------------------------------------------------- Qwen (model)

@pytest.fixture(scope="module")
def eng():
    import fa_e2_heads as H
    return H.engine()


@pytest.fixture(scope="module")
def base():
    return A2.qwen_rows()


@pytest.fixture(scope="module")
def U(eng):
    import fa_e1 as E1
    return E1.unknown_set(eng.tok)["ids"]


@pytest.mark.model
def test_dla_family_equals_e2_on_qwen(eng, base, U):
    import fa_e2_heads as H
    for x in base[:2]:
        ids = A2.CM.prefix_ids(x["rec"])
        d, a, i = A2.head_dla_family(eng.net, eng.layers, ids, U)
        d2, a2, i2 = H.head_dla(eng, x["rec"], U)
        assert np.abs(d - d2).max() <= 1e-5 and np.abs(d.sum(1) - a).max() <= 1e-4


@pytest.mark.model
def test_option_span_exact_on_p1(eng, base):
    for x in base[:5]:
        seg = A2.segments(eng.tok, x["rec"])
        opt = seg["option"]
        pids = x["rec"]["prompt_ids"]
        text = eng.tok.decode([pids[i] for i in opt])
        for ph in A2.OPTION_PHRASES:
            assert ph in text
        sp = A2.token_spans(eng.tok, pids)
        full = eng.tok.decode(pids)
        cov = set()
        for ph in A2.OPTION_PHRASES:
            a = full.index(ph)
            cov |= {i for i, (s, t) in enumerate(sp) if s < a + len(ph) and t > a}
        assert cov == set(opt)                                       # minimal covering set, nothing else
        n = len(pids) + x["rec"]["j"]
        assert sorted(sum(seg.values(), [])) == list(range(n))      # every position exactly once
        assert x["rec"]["p_ans"] in seg["marker"]


@pytest.mark.model
def test_option_span_absent_on_p2(eng):
    import fa_e1 as E1
    r = E1.rows("W", "P2")[0]
    ids = E1.chat_ids(eng.tok, "qwen3b", r["prompt"], "P2")
    text = eng.tok.decode(ids)
    assert all(ph not in text for ph in A2.OPTION_PHRASES)


@pytest.mark.model
def test_knockout_only_two_heads_at_pans(eng, base, U):
    """Each head's knockout changes, at P_ans, only that head's o_proj input columns in its layer (the other heads of
    the layer and every earlier layer equal), nothing at earlier positions, and gives the option keys weight 0 (the
    rest renormalised). Both together leave every layer below 28 unchanged."""
    import torch
    x = base[0]
    rec = x["rec"]
    ids = A2.CM.prefix_ids(rec)
    p = rec["p_ans"]
    seg = A2.segments(eng.tok, rec)
    ae = A2.AttnEdit(eng)
    hd = A2.head_dim(eng.net)

    def run(edits, want=()):
        cap = {}
        hs = [eng.layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: cap.__setitem__(l, a[0][0].detach().clone())) for l in range(eng.n_layers)]
        try:
            with torch.no_grad(), ae.active(p, edits=edits, want=set(want)):
                lg = eng.net(input_ids=torch.tensor([ids])).logits[0]
                w = dict(ae.cap)
        finally:
            [h.remove() for h in hs]
        return lg, cap, w
    la, ca, _ = run({})
    for l, h in A2.FOUND:
        lb, cb, w = run({l: [(0, h, seg["option"])]}, [(l, h)])
        assert torch.equal(la[:p], lb[:p])
        for k in range(l):
            assert torch.equal(ca[k], cb[k])
        assert torch.equal(ca[l][:p], cb[l][:p])
        for k in range(A2.n_heads(eng.net)):
            same = torch.equal(ca[l][p, k * hd:(k + 1) * hd], cb[l][p, k * hd:(k + 1) * hd])
            assert same == (k != h), (l, k)
        assert w[(l, h)][seg["option"]].max() == 0.0 and abs(w[(l, h)].sum() - 1) < 1e-5
    lb, cb, _ = run(A2.edits_for([{"name": "ko_option", "ko": seg["option"]}]))
    assert all(torch.equal(ca[k], cb[k]) for k in range(28)) and (la[p] - lb[p]).abs().max().item() > 1e-5


@pytest.mark.model
def test_eager_base_matches_sdpa(eng, base, U):
    """The eager attention used for the knockout gives the same answer-step margin as the default path."""
    import fa_e2_heads as H
    x = base[1]
    eng.net.set_attn_implementation("sdpa")
    m0 = H.margins(eng, x["rec"], [{"name": "base"}], U)[0]
    ae = A2.AttnEdit(eng)
    with ae.active(x["rec"]["p_ans"]):
        m1 = H.margins(eng, x["rec"], [{"name": "base"}], U)[0]
    assert abs(m0 - m1) < 1e-3
