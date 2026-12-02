"""E13: Qwen 2.5 3B base <-> instruct transplant on identical text (scripts/fa_e13_transplant.py). Spec
docs/superpowers/specs/2026-12-01-fa-e13-qwen-transplant-design.md; plan research/plans/2026-12-01-fa-e13-qwen-
transplant.md.

No-model tests use the real tokenizer and config files only (no weights) and a tiny random Qwen2 (36 layers, 16 heads,
2 KV heads, the real vocabulary) for every swap / probe path. `model` tests need BOTH real checkpoints resident and run
only with E13_TWO_MODELS=1 (on Modal; never on the laptop: 23 GB RAM). E13_TEST_DEVICE picks the device (default cpu).

    HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_fa_e13_transplant.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_e13_transplant as T  # noqa: E402

TWO = pytest.mark.skipif(not os.environ.get("E13_TWO_MODELS"),
                         reason="needs both real checkpoints resident (E13_TWO_MODELS=1, on Modal)")


# ---------------------------------------------------------------------------------------------- fixtures

def _tiny(seed: int):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=151936, hidden_size=64, intermediate_size=48, num_hidden_layers=36,
                      num_attention_heads=16, num_key_value_heads=2, tie_word_embeddings=True,
                      max_position_embeddings=4096, rms_norm_eps=1e-6, use_sliding_window=False)
    torch.manual_seed(seed)
    net = Qwen2ForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.endswith("layernorm.weight") or n == "model.norm.weight":
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
    net.set_attn_implementation("sdpa")
    return net


@pytest.fixture(scope="module")
def tiny():
    """Two tiny random Qwen2s with the real model's layout ("I" and "B"), and a fake row (ids, gold id)."""
    nets = {"I": _tiny(1), "B": _tiny(2)}
    rng = np.random.default_rng(0)
    rows = [{"id": f"r{i}", "ids": [int(x) for x in rng.integers(0, 151936, 40 + 7 * i)], "gold_id": 24688}
            for i in range(3)]
    return nets, rows


@pytest.fixture(scope="module")
def meta_net():
    """The real Qwen2.5-3B-Instruct module on the meta device (config only, no weights)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import fa_e1 as E1
    cfg = AutoConfig.from_pretrained(str(T.weights_dir("I") or E1.snapshot("qwen3b")))
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def _D(net, row, **kw):
    return T.forward(net, row["ids"], row["gold_id"], **kw)["D"]


# ---------------------------------------------------------------------------------------------- Task 1: swap engine

def test_units_cover_all_params(meta_net, tiny):
    assert len(T.UNITS) == 13 and T.UNITS[-1] == "embed_norm"
    assert T.UNITS[:2] == ["attn_0_5", "mlp_0_5"] and T.UNITS[-3:-1] == ["attn_30_35", "mlp_30_35"]
    for net in (meta_net, tiny[0]["I"]):
        names = [n for n, _ in net.named_parameters()]
        assert len(names) == 434 == len(set(names))
        assert not any(n.startswith("lm_head") for n in names)           # tied: lm_head is the embedding
        seen = [n for u in T.UNITS for n in T.unit_params(u)]
        assert sorted(seen) == sorted(names) and len(seen) == len(set(seen))
    assert len(T.unit_params("attn_6_11")) == 48 and len(T.unit_params("mlp_6_11")) == 24
    assert T.unit_params("embed_norm") == ["model.embed_tokens.weight", "model.norm.weight"]
    with pytest.raises(KeyError):
        T.unit_params("attn_1_6")


def test_head_slices_shapes(meta_net):
    P = dict(meta_net.named_parameters())
    for (l, h) in ((33, 10), (28, 2)):
        s = T.head_slices(l, h)
        assert set(s) == {"q_w", "q_b", "o_w"}
        for k, (name, sl, dim) in s.items():
            t = P[name][T.index_of(P[name], sl, dim)]
            assert t.shape[dim] == 128 and sl == slice(h * 128, (h + 1) * 128)
        assert P[s["q_w"][0]][T.index_of(P[s["q_w"][0]], s["q_w"][1], 0)].shape == (128, 2048)
        assert P[s["o_w"][0]][T.index_of(P[s["o_w"][0]], s["o_w"][1], 1)].shape == (2048, 128)
        assert s["q_b"][0].endswith("q_proj.bias") and s["o_w"][0].endswith("o_proj.weight")
    assert T.kv_group(10) == 1 and T.kv_group(2) == 0 and T.kv_group(7) == 0 and T.kv_group(8) == 1
    kv = T.kv_slices(33, 1)
    assert set(kv) == {"k_w", "k_b", "v_w", "v_b"}
    for name, sl, dim in kv.values():
        assert P[name][T.index_of(P[name], sl, dim)].shape[0] == 128 and sl == slice(128, 256) and dim == 0
    assert P["model.layers.33.self_attn.o_proj.weight"].shape == (2048, 2048)
    assert meta_net.model.layers[33].self_attn.o_proj.bias is None


def test_restore_checksums(tiny):
    import torch
    nets, rows = tiny
    I, B = nets["I"], nets["B"]
    c0, d0 = T.checksums(B), T.checksums(I)
    for arm in T.arm_list("W"):
        if arm["kind"] == "machinery":
            continue
        host, donor = nets[arm["host"]], nets[arm["donor"]]
        h0 = T.checksums(host)
        items = T.arm_items(arm, host)
        with T.swap(host, donor, items):
            moved = T.norm_items(host, items)
            P, Q = dict(host.named_parameters()), dict(donor.named_parameters())
            for name, idx in moved:                                     # every slice now holds the donor's values
                assert torch.equal(P[name].data[idx], Q[name].data[idx])
        assert T.checksums(host) == h0, arm["name"]
    assert T.checksums(B) == c0 and T.checksums(I) == d0
    # a leak (a write the swap did not make) is caught at exit
    w = B.model.layers[3].mlp.up_proj.weight
    keep = w[0, 0].item()
    with pytest.raises(T.RestoreError):
        with T.swap(B, I, T.arm_items(T.arm_by_name("A_found_I2B"), B)):
            with torch.no_grad():
                w[0, 0] += 1.0
    with torch.no_grad():
        w[0, 0] = keep
    assert T.checksums(B)["model.layers.3.mlp.up_proj.weight"] == c0["model.layers.3.mlp.up_proj.weight"]


def test_checksum_sensitive():
    import torch
    a = torch.arange(10, dtype=torch.float32)
    b = a.clone()
    b[[2, 3]] = b[[3, 2]]                          # a permutation keeps the plain sum: the positional sum catches it
    assert T.tensor_checksum(a) != T.tensor_checksum(b)
    c = a.clone()
    c[5] = torch.nextafter(c[5], torch.tensor(100.0))
    assert T.tensor_checksum(a) != T.tensor_checksum(c)
    assert T.tensor_checksum(a) == T.tensor_checksum(a.clone())


def test_self_swap_zero(tiny):
    nets, rows = tiny
    for k in ("I", "B"):
        net = nets[k]
        for r in rows:
            d0 = _D(net, r)
            for arm in ("A_found_I2B", "B_attn_30_35_I2B", "B_mlp_0_5_B2I"):
                with T.swap(net, net, T.arm_items(T.arm_by_name(arm), net)):
                    assert _D(net, r) == d0
            cache = T.resid_at(net, r["ids"], T.REUSE_LAYER)
            with T.swap(net, net, T.arm_items(T.arm_by_name("A_found_I2B"), net)):
                assert _D(net, r, resid=cache, start=T.REUSE_LAYER) == d0     # reuse path is bit-identical


def test_reuse_path_matches_full(tiny):
    """The residual reuse path (layers below 28 replaced by the cached input of layer 28) equals the full forward
    on a swapped model bit for bit, for an arm that moves only layers >= 28."""
    nets, rows = tiny
    I, B = nets["I"], nets["B"]
    for r in rows:
        cache = T.resid_at(B, r["ids"], T.REUSE_LAYER)
        for arm in ("A_found_I2B", "A_kv_I2B", "A_agent_I2B"):
            with T.swap(B, I, T.arm_items(T.arm_by_name(arm), B)):
                full = T.forward(B, r["ids"], r["gold_id"])
                re = T.forward(B, r["ids"], r["gold_id"], resid=cache, start=T.REUSE_LAYER)
            for k in ("D", "D_setmax", "P", "dla_L33h10", "dla_L28h2", "dla_L32h2", "top_token"):
                assert full[k] == re[k], (arm, k)


def test_slicing_equals_attention_unit_tiny(tiny):
    nets, rows = tiny
    I, B = nets["I"], nets["B"]
    for r in rows[:2]:
        for l in (33, 4):
            with T.swap(B, I, T.slice_layer_items(l, B)):
                a = _D(B, r)
            with T.swap(B, I, T.layer_attn_params(l)):
                b = _D(B, r)
            assert abs(a - b) <= T.TOL_SLICE and a != _D(B, r)


def test_full_swap_reproduces_donor_tiny(tiny):
    nets, rows = tiny
    I, B = nets["I"], nets["B"]
    for r in rows:
        dI, dB = _D(I, r), _D(B, r)
        with T.swap(B, I, T.arm_items(T.arm_by_name("full_I2B"), B)):
            assert abs(_D(B, r) - dI) <= T.TOL_FULL
        with T.swap(I, B, T.arm_items(T.arm_by_name("full_B2I"), I)):
            assert abs(_D(I, r) - dB) <= T.TOL_FULL
        assert _D(B, r) == dB and _D(I, r) == dI


# ---------------------------------------------------------------------------------------------- model (both checkpoints)

@pytest.fixture(scope="module")
def real():
    dev = os.environ.get("E13_TEST_DEVICE", "cpu")
    ctx = T.Ctx.load(dev)
    data = T.load_rows("W")
    return ctx, data


@pytest.mark.model
@TWO
def test_slicing_equals_attention_unit(real):
    ctx, data = real
    I, B = ctx.nets["I"], ctx.nets["B"]
    for x in T.mach_rows(data):
        with T.swap(B, I, T.slice_layer_items(33, B)):
            a = T.forward(B, x["chat"], x["gold_id"])["D"]
        with T.swap(B, I, T.layer_attn_params(33)):
            b = T.forward(B, x["chat"], x["gold_id"])["D"]
        assert abs(a - b) <= T.TOL_SLICE


@pytest.mark.model
@TWO
def test_full_swap_reproduces_donor(real):
    ctx, data = real
    I, B = ctx.nets["I"], ctx.nets["B"]
    for x in T.mach_rows(data):
        dI = T.forward(I, x["chat"], x["gold_id"])["D"]
        dB = T.forward(B, x["chat"], x["gold_id"])["D"]
        with T.swap(B, I, T.arm_items(T.arm_by_name("full_I2B"), B)):
            assert abs(T.forward(B, x["chat"], x["gold_id"])["D"] - dI) <= T.TOL_FULL
        with T.swap(I, B, T.arm_items(T.arm_by_name("full_B2I"), I)):
            assert abs(T.forward(I, x["chat"], x["gold_id"])["D"] - dB) <= T.TOL_FULL


# ---------------------------------------------------------------------------------------------- Task 2: rendering, probe, base

@pytest.fixture(scope="module")
def wdata():
    return T.load_rows("W")


@pytest.fixture(scope="module")
def itok():
    return T.tok_instruct()


def test_render_uses_instruct_template_only(monkeypatch, wdata, itok):
    import fa_e1 as E1
    import fa_e9 as E9
    called = []
    real_load = E1.load_tokenizer

    def guard(key, snap=None):
        if key != "qwen3b":
            raise AssertionError(f"rendering loaded the {key} tokenizer")
        return real_load(key, snap)
    monkeypatch.setattr(E1, "load_tokenizer", guard)
    cls = type(itok)
    real_apply = cls.apply_chat_template

    def spy(self, *a, **k):
        called.append(self is itok)
        return real_apply(self, *a, **k)
    monkeypatch.setattr(cls, "apply_chat_template", spy)
    r, rec = next((r, rec) for r, rec in E9.records("task", "W", "qwen3b", "P1") if r["set"] == "ANS" and rec["p_ans_ok"])
    chat, plain = T.render(r, rec, "chat", itok), T.render(r, rec, "plain", itok)
    assert called and all(called)                                    # only the instruct tokenizer's template
    tc, tp = itok.decode(chat), itok.decode(plain)
    assert tc.startswith("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    assert "<|im_start|>" not in tp and "<|im_end|>" not in tp and tp.startswith("Below is your memory")
    assert chat[:len(rec["prompt_ids"])] == list(rec["prompt_ids"])  # the saved generation's own ids
    with pytest.raises(ValueError):
        T.render(r, rec, "base_chat", itok)
    # base's own template would differ (a different default system line): it is never used
    btok = real_load("qwen3b_base", T.weights_dir("B"))
    from memctl.analysis.jacobian import wrap_chat
    assert "You are Qwen, created by Alibaba Cloud" not in wrap_chat(btok, r["prompt"])
    assert wdata["tokenizer"]["instruct_sha256"] == T.sha_file(Path(itok.name_or_path) / "tokenizer.json")


def test_pans_is_last_answer_colon(wdata, itok):
    for x in wdata["rows"]:
        for m in T.MODES:
            ids = x[m]
            assert itok.decode(ids).endswith("Answer:") and itok.decode(ids[-1:]) == ":"
            assert x[f"sha_{m}"] == T.sha_ids(ids) and x[f"n_{m}"] == len(ids)
        assert x["p_ans_chat"] == len(x["chat"]) - 1


def test_nm_rows_excluded_counted(wdata):
    c = wdata["counts"]
    assert c["answerable"] == 450 and c["usable"] == 448 == len(wdata["rows"])
    assert c["excluded"] == 2 and all(e["why"] == "no usable P_ans" for e in wdata["excluded"])
    assert {e["id"] for e in wdata["excluded"]}.isdisjoint({x["id"] for x in wdata["rows"]})
    pops = T.populations(wdata["rows"])
    assert set(pops) == {"DE", "RC", "TU", "all", "FA_instruct"}
    assert (len(pops["DE"]), len(pops["RC"]), len(pops["TU"]), len(pops["all"])) == (148, 150, 150, 448)
    assert set(pops["FA_instruct"]) <= set(pops["all"]) and len(pops["FA_instruct"]) == c["FA_instruct"] > 0
    assert c["by_task"] == {"DE": 148, "RC": 150, "TU": 150}


def test_ids_identical_across_models(tiny, wdata, itok, tmp_path):
    nets, _ = tiny
    rows = wdata["rows"][:2]
    T.stage_base(nets, itok, rows, tmp_path / "base.jsonl")
    recs = [json.loads(l) for l in (tmp_path / "base.jsonl").read_text().splitlines()]
    assert len(recs) == 2 * 2 * 2                                   # rows x models x renderings
    for x in rows:
        for m in T.MODES:
            got = {r["ids_sha"] for r in recs if r["id"] == x["id"] and r["mode"] == m}
            assert got == {x[f"sha_{m}"]}
    assert T.check_ids(recs, rows)["ok"]
    bad = [dict(recs[0], ids_sha="0" * 64)] + recs[1:]
    assert not T.check_ids(bad, rows)["ok"]
    T.stage_base(nets, itok, rows, tmp_path / "base.jsonl")              # resumable: nothing redone
    assert len((tmp_path / "base.jsonl").read_text().splitlines()) == 8
    assert all("abst" in r and len(r["gen_ids"]) <= T.MAX_NEW for r in recs)


def test_device_check_a7():
    a7 = {"I": {"r1": {"D": 1.0, "L33h10": 10.0, "gold_id": 5}, "r2": {"D": -2.0, "L33h10": 9.0, "gold_id": 6}},
          "B": {"r1": {"D": 0.5, "L33h10": 5.0, "gold_id": 5}, "r2": {"D": -3.0, "L33h10": 4.0, "gold_id": 6}}}
    ours = {"I": {"r1": {"D": 1.004, "dla_L33h10": 10.009, "gold_id": 5, "top_token": 7},
                  "r2": {"D": -2.0, "dla_L33h10": 9.0, "gold_id": 6, "top_token": 8}},
            "B": {"r1": {"D": 0.5, "dla_L33h10": 5.5, "gold_id": 5, "top_token": 7},
                  "r2": {"D": -3.009, "dla_L33h10": 4.0, "gold_id": 6, "top_token": 9}}}
    r = T.device_compare(ours, a7)
    assert r["pass"] and r["n_rows"] == 2 and r["top_token"]["n_compared"] == 0
    assert "A7 stores no top token" in r["top_token"]["note"]
    assert r["beside"]["B_dla_L33h10_max_abs"] == pytest.approx(0.5)     # base DLA is recorded, not gated
    ours["I"]["r2"]["D"] = -2.011
    assert not T.device_compare(ours, a7)["pass"]
    ours["I"]["r2"]["D"] = -2.0
    ref = {"I": {"r1": {"top_token": 7}, "r2": {"top_token": 8}}, "B": {"r1": {"top_token": 7}, "r2": {"top_token": 1}}}
    r = T.device_compare(ours, a7, ref)
    assert not r["pass"] and r["top_token"]["n_compared"] == 4 and r["top_token"]["n_same"] == 3
    ref["B"]["r2"]["top_token"] = 9
    assert T.device_compare(ours, a7, ref)["pass"]
    ours["B"]["r1"]["gold_id"] = 99
    with pytest.raises(SystemExit):
        T.device_compare(ours, a7)


def test_a7_records_have_no_top_token():
    """Why the device check's top-token part uses a reference run: A7 saved D, gold id and head DLA only."""
    a7 = T.a7_saved()
    assert len(a7["I"]) == len(a7["B"]) == 99
    x = next(iter(a7["I"].values()))
    assert "top_token" not in x and {"D", "L33h10", "gold_id"} <= set(x)


@pytest.mark.model
@TWO
def test_device_check_real(real):
    ctx, data = real
    rows = [x for x in data["rows"] if x["id"] in T.a7_saved()["I"]][:5]
    ours = T.device_values(ctx.nets, rows)
    a7 = T.a7_saved()
    sub = {k: {i: a7[k][i] for i in ours[k]} for k in a7}
    assert T.device_compare(ours, sub)["pass"]
