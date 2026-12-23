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
    from analysis.prompt_gradients import wrap_chat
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


# ---------------------------------------------------------------------------------------------- Task 3: arms and read-out

def _ci(est, lo, hi):
    return {"est": est, "ci95": [lo, hi]}


def test_arm_list_counts():
    W = T.arm_list("W")
    k = {}
    for a in W:
        k[a["kind"]] = k.get(a["kind"], 0) + 1
    assert k == {"found": 2, "random": 40, "agent": 2, "agent_random": 40, "kv": 2, "unit": 26, "full": 2,
                 "machinery": 6}
    assert {a["name"] for a in W if a["cont"]} == {f"A_found_{d}" for d in T.DIRS} | \
        {f"B_{u}_{d}" for u in T.UNITS for d in T.DIRS}
    for a in W:
        assert (a["host"], a["donor"]) == {"I2B": ("B", "I"), "B2I": ("I", "B")}.get(a["dir"], (a["dir"][0], a["dir"][0]))
    kv = T.arm_items(T.arm_by_name("A_kv_I2B"))
    names = {it[0] for it in kv}
    assert "model.layers.33.self_attn.k_proj.bias" in names and "model.layers.28.self_attn.v_proj.bias" in names
    assert [it[1] for it in kv if it[0] == "model.layers.33.self_attn.k_proj.weight"] == [slice(128, 256)]
    assert [it[1] for it in kv if it[0] == "model.layers.28.self_attn.v_proj.weight"] == [slice(0, 128)]
    assert T.first_layer(T.arm_items(T.arm_by_name("A_rnd00_B2I"))) >= T.REUSE_LAYER
    assert T.first_layer(T.arm_items(T.arm_by_name("full_I2B"))) == -1
    S = T.arm_list("S63", leads=[{"unit": "mlp_24_29", "kind": "mlp", "bar_sets": T.lead_bar_sets("mlp_24_29")}])
    assert sum(a["kind"] == "lead_bar" for a in S) == 40 and not any(a["kind"] in ("unit", "full") for a in S)


def test_step0_precedence():
    L = T.step0_label
    gap, nogap, neg = _ci(2.0, 1.0, 3.0), _ci(0.1, -0.5, 0.6), _ci(-0.2, -1.0, 0.5)
    r_hi, r_lo = _ci(0.9, 0.8, 1.0), _ci(0.6, 0.5, 0.7)
    assert L(0.4, gap, gap, r_hi) == "Not measurable"                 # 1 wins over everything
    assert L(0.5, nogap, neg, r_hi) == "No gap in either set-up"      # 0.5 is not "fewer than half"
    assert L(0.9, nogap, nogap, r_hi) == "No gap in either set-up"    # G_A7 lower <= 0
    assert L(0.9, nogap, gap, r_hi) == "Format"                       # G_A7 lower > 0, G in band, R lower >= 0.75
    assert L(0.9, nogap, gap, r_lo) == "Unresolved"                   # format fails on R: not a gap either
    assert L(0.9, gap, gap, r_hi) == "Gap"
    assert L(0.9, _ci(0.5, 0.1, 1.2), gap, r_hi) == "Gap"             # lower > 0 even if the CI leaves the band
    assert L(0.9, _ci(0.5, -0.1, 1.2), gap, r_hi) == "Unresolved"
    assert L(0.9, _ci(0.0, -1.0, 1.0), _ci(0.1, 0.0, 0.3), r_hi) == "No gap in either set-up"   # inclusive band
    assert L(0.9, _ci(-2.0, -3.0, -1.5), neg, r_hi) == "Unresolved"


def test_partA_labels():
    A = T.partA_label
    hi, mid = _ci(0.8, 0.6, 1.0), _ci(0.4, 0.2, 0.6)
    assert A("Gap", True, True, hi, hi) == "The heads' weights carry it"
    assert A("Gap", True, True, hi, mid) == "The heads' weights contribute"
    assert A("Gap", True, False, hi, hi) == "The heads' weights contribute"
    assert A("Gap", False, True, mid, mid) == "The heads' weights contribute"
    assert A("Gap", False, False, hi, hi) == "Not in the heads' weights"
    assert A("Unresolved", True, True, hi, hi) == "The heads' weights contribute (gap not resolved)"
    assert A("Unresolved", False, False, hi, hi) == "Not in the heads' weights (gap not resolved)"
    assert A("Format", True, True, hi, hi) == "descriptive (step 0: Format)"
    assert A("No gap in either set-up", True, True, hi, hi) == "descriptive (step 0: No gap in either set-up)"
    assert A("Not measurable", True, True, hi, hi) == "not read (step 0: Not measurable)"


def test_share_signs_unclipped():
    bases = [f"b{i}" for i in range(30)]
    C = T.boot_matrix(bases)
    G = np.linspace(1.0, 3.0, 30)
    s = T.share(0.5 * G, G, C, "I2B")                    # I->B: base's D rises by half the gap
    assert s["est"] == pytest.approx(0.5) and s["ci95"][0] == pytest.approx(0.5) and not s["overshoot"]
    s = T.share(-0.5 * G, G, C, "B2I")                   # B->I: instruct's D falls by half the gap: +0.5
    assert s["est"] == pytest.approx(0.5)
    s = T.share(0.5 * G, G, C, "B2I")                    # the wrong way: negative share
    assert s["est"] == pytest.approx(-0.5)
    s = T.share(3.0 * G, G, C, "I2B")                    # overshoot: rules see 3.0, display clips to 2
    assert s["est"] == pytest.approx(3.0) and s["display"] == 2.0 and s["display_ci95"][1] == 2.0 and s["overshoot"]
    assert T.partA_label("Gap", True, True, s, s) == "The heads' weights carry it"
    s = T.share(-5.0 * G, G, C, "I2B")
    assert s["display"] == -1.0 and s["est"] == pytest.approx(-5.0) and not s["overshoot"]
    X = np.zeros((30, 21))
    X[:, 0] = 1.0
    X[:, 1:] = np.random.default_rng(0).normal(0, 0.1, (30, 20))
    assert T.rule1_dir(X, C, "I2B")["verdict"] == "PASS" and T.rule1_dir(-X, C, "B2I")["verdict"] == "PASS"
    assert T.rule1_dir(-X, C, "I2B")["verdict"] == "FAIL" and T.rule1_dir(X, C, "B2I")["verdict"] == "FAIL"


def test_partB_lead_rule():
    def u(a, b):
        return {"I2B": {"share": _ci(a, a - 0.1, a + 0.1)}, "B2I": {"share": _ci(b, b - 0.1, b + 0.1)}}
    pb = {"embed_norm": u(5.0, 5.0), "attn_30_35": u(0.5, 0.6), "mlp_24_29": u(0.9, 0.45), "mlp_30_35": u(0.6, 0.6),
          "attn_0_5": u(0.2, 2.0), "mlp_0_5": u(0.39, 0.41)}
    L = T.part_b_leads(pb)
    assert [x["unit"] for x in L] == ["mlp_24_29", "mlp_30_35"]       # by mean share; embed never; attn_0_5 fails I2B
    assert L[0]["kind"] == "mlp" and len(L[0]["bar_sets"]) == 20
    assert T.part_b_leads({"attn_30_35": u(0.4, 0.5)})[0]["unit"] == "attn_30_35"     # CI lower 0.3: inclusive
    assert T.part_b_leads({"attn_30_35": u(0.45, 0.39)}) == []        # B2I CI lower 0.29 < 0.3


def test_lead_bars_seeded():
    s = T.lead_bar_sets("mlp_24_29")
    assert len(s) == 20 and len({tuple(x) for x in s}) == 20
    for x in s:
        assert len(x) == 6 == len(set(x)) and not set(x) & set(range(24, 30)) and all(0 <= l < 36 for l in x)
        assert x == sorted(x)
    assert T.lead_bar_sets("mlp_24_29") == s and T.lead_bar_sets("attn_24_29") == s   # seed 6902, block-determined
    assert T.lead_bar_sets("mlp_24_29", seed=1) != s
    assert T.lead_bar_sets("attn_0_5") != s
    arm = {"kind": "lead_bar", "kind_": "attn", "layers": s[0]}
    assert len(T.arm_items(arm)) == 48 and all(".self_attn." in n or "input_layernorm" in n for n in T.arm_items(arm))
    with pytest.raises(ValueError):
        T.lead_bar_sets("embed_norm")


def test_bootstrap_by_base():
    bases = ["a", "a", "b", "c", "c", "c", "d"]
    C = T.boot_matrix(bases)
    assert C.shape == (T.B_BOOT, 7)
    assert np.array_equal(C[:, 0], C[:, 1]) and np.array_equal(C[:, 3], C[:, 5])  # a base's rows drawn together
    assert np.allclose(C[:, [0, 2, 3, 6]].sum(1), 4)                              # 4 bases drawn per draw
    assert np.array_equal(T.boot_matrix(bases), C)                                # seed 6901
    import fa_e9_report as R
    bt = R._Boot(bases, 2000, 6901)
    assert np.array_equal(C, np.stack([bt.W[:, bt.idx[b]] for b in bases], axis=1))
    m = T.boot_mean(np.arange(7.0), C)
    assert m["est"] == pytest.approx(3.0) and m["ci95"][0] < 3.0 < m["ci95"][1]


def test_arms_runner_and_readout_tiny(tiny, wdata, itok, tmp_path):
    """End to end on the tiny pair: base cells, every W arm on 3 rows (resumable), the machinery checks, the read-out."""
    nets, _ = tiny
    rows = [x for x in wdata["rows"] if x["task"] == "DE"][:2] + [x for x in wdata["rows"] if x["task"] == "TU"][:1]
    data = {**{k: wdata[k] for k in ("split", "excluded", "tokenizer")}, "rows": rows,
            "populations": T.populations(rows),
            "counts": {**wdata["counts"], "answerable": len(rows) + len(wdata["excluded"]), "usable": len(rows)}}
    T.stage_base(nets, itok, rows, tmp_path / "base.jsonl")
    arms = T.arm_list("W")
    p = tmp_path / "arms" / "A_rnd03_I2B.jsonl"                      # a killed arm: one row written, no meta
    T.stage_arms(nets, itok, rows, tmp_path, [T.arm_by_name("A_rnd03_I2B")], limit_rows=1)
    assert len(p.read_text().splitlines()) == 1 and not (tmp_path / "arms" / "A_rnd03_I2B.meta.json").exists()
    T.stage_arms(nets, itok, rows, tmp_path, arms, mach=T.mach_rows(data))
    assert len(p.read_text().splitlines()) == 3
    for a in arms:
        m = json.loads((tmp_path / "arms" / f"{a['name']}.meta.json").read_text())
        assert m["complete"] and m["checksum_ok"] and m["n_rows"] == (2 if a["rows"] == "mach" else 3)
        assert m["reuse"] == (not a["cont"] and T.first_layer(T.arm_items(a, nets[a["host"]])) >= T.REUSE_LAYER)
    one = json.loads((tmp_path / "arms" / "B_mlp_6_11_I2B.jsonl").read_text().splitlines()[0])
    assert "abst" in one and one["arm"] == "B_mlp_6_11_I2B"
    rep = T.readout(tmp_path, data, write=True)
    mc = rep["machinery"]
    assert mc["2_full_swap_reproduces_donor"]["pass"] and mc["2_self_swap_zero"]["pass"]
    assert mc["2_restore_checksums"]["pass"] and mc["3_slicing"]["pass"] and mc["4_identical_ids"]["pass"]
    assert mc["5_excluded_counted"]["pass"] and not mc["1_device"]["pass"]      # no device.json here
    assert rep["read"] is False and "not read" in rep["step0"]["label_note"]
    assert set(rep["step0"]["by_population"]) == {"DE", "RC", "TU", "all", "FA_instruct"}
    assert {"found", "agent", "kv", "label"} <= set(rep["partA"])
    assert len(rep["partB"]["units"]) == 13 and "additivity" in rep["partB"]
    assert (tmp_path / "report.json").exists()


def test_stub_tiny(tiny, wdata, itok, tmp_path):
    nets, _ = tiny
    out = T.stub_run(nets, itok, wdata, tmp_path / "timing_stub.json", load_s={"I": 0.0, "B": 0.0})
    t = json.loads((tmp_path / "timing_stub.json").read_text())
    assert t["n_rows_stub"] == 1 and t["row"]["task"] == "DE"
    assert set(t["per_arm"]) == {a["name"] for a in T.arm_list("W")}
    for v in t["per_arm"].values():
        assert v["fixed_s"] >= 0 and v["row_s"] > 0 and isinstance(v["reuse"], bool)
    assert {"load_s", "base_row_s", "device_row_s", "resid_row_s", "peak_gpu_gb", "peak_rss_gb", "estimate_W"} <= set(t)
    e = t["estimate_W"]
    assert e["n_rows"] == 448 and e["total_s"] > 0 and e["forwards"]["arms_main"] == 114
    assert out["estimate_W"] == e


# ---------------------------------------------------------------------------------------------- amendment: wording template

def test_partA_text_template():
    s1 = {"est": 0.0014756795858063404, "ci95": [0.0011400000880689668, 0.0018483528945645886], "display": 0.0014756795858063404,
          "display_ci95": [0.0011400000880689668, 0.0018483528945645886], "overshoot": False}
    s2 = {"est": 0.015544934212110924, "ci95": [0.013057194606463996, 0.018739352708713467], "display": 0.015544934212110924,
          "display_ci95": [0.013057194606463996, 0.018739352708713467], "overshoot": False}
    t = T.partA_text("The heads' weights contribute", s1, s2)
    assert t == "The heads' weights contribute (share I→B 0.0015 [0.0011, 0.0018], B→I 0.016 [0.013, 0.019])"
    assert T.WORDING_TEMPLATE == "<label> (share I→B x [lo, hi], B→I y [lo, hi])"
    # displayed values are the clipped ones; the label itself is never changed
    big = {"est": 3.2, "ci95": [2.5, 4.0], "display": 2.0, "display_ci95": [2.0, 2.0], "overshoot": True}
    neg = {"est": -0.5, "ci95": [-0.9, -0.2], "display": -0.5, "display_ci95": [-0.9, -0.2], "overshoot": False}
    assert T.partA_text("Not in the heads' weights (gap not resolved)", big, neg) == \
        "Not in the heads' weights (gap not resolved) (share I→B 2 [2, 2], overshoot, B→I -0.5 [-0.9, -0.2])"
    assert T.partA_text("x", neg, big) == "x (share I→B -0.5 [-0.9, -0.2], B→I 2 [2, 2], overshoot)"
    assert "overshoot" not in t
    assert T.partA_text(None, s1, s2) is None


def test_W_report_has_template():
    """The committed W report shows the template (regenerated by readout, no model)."""
    p = ROOT / "runs/fa_e13/W/report.json"
    if not p.exists():
        pytest.skip("W report not in this tree")
    r = json.loads(p.read_text())
    A = r["partA"]
    want = T.partA_text(A["label_if_read"], A["found"]["I2B"]["share"], A["found"]["B2I"]["share"])
    assert A["label_text_if_read"] == want and A["label_text"] == (want if r["read"] else None)
    assert A["label_text"].startswith(A["label"] + " (share I→B ")


def test_W_report_unchanged_by_readout(tmp_path):
    """Re-running readout on the committed W outputs reproduces the committed W report exactly (the S63 changes leave
    W alone)."""
    import shutil
    w = ROOT / "runs/fa_e13/W"
    if not (w / "base.jsonl").exists():
        pytest.skip("W outputs not in this tree")
    before = (w / "report.json").read_text()
    r = T.readout(w, write=False)
    assert json.dumps(r, indent=1, default=float) + "\n" == before


# ---------------------------------------------------------------------------------------------- Tasks 6-7: freeze, seed 63

def test_s63_arm_list_frozen():
    S = T.arm_list("S63", T.LEADS)
    kinds = {}
    for a in S:
        kinds[a["kind"]] = kinds.get(a["kind"], 0) + 1
    assert kinds == {"found": 2, "random": 40, "machinery": 8}
    assert T.LEADS == [] and not any(a["kind"] in ("agent", "agent_random", "kv", "unit", "full", "lead_bar")
                                     for a in S)
    assert [a["name"] for a in S if a["cont"]] == ["A_found_I2B", "A_found_B2I"]
    assert {a["name"] for a in S if a["kind"] == "machinery"} >= {"M_full_I2B", "M_full_B2I"}
    assert all(a["rows"] == "mach" for a in S if a["kind"] == "machinery")
    assert T.arm_items(next(a for a in S if a["name"] == "M_full_I2B")) == T.arm_items(T.arm_by_name("full_I2B"))
    assert T.s63_arm_names() == [a["name"] for a in S]
    W = T.arm_list("W")
    assert len(W) == 120 and [a["name"] for a in W if a["kind"] in ("found", "random")] == \
        [a["name"] for a in S if a["kind"] in ("found", "random")]


@pytest.fixture(scope="module")
def fz_made():
    return T.make_freeze()


def test_freeze_contents(fz_made):
    fz = fz_made
    assert fz["leads"] == [] and fz["leads_note"] == "none cleared CI lower ≥ 0.3 in I→B"
    assert fz["wording_template"] == T.WORDING_TEMPLATE
    for k in ("KV_ARM_MOVES_QO_PLUS_KV", "UNRESOLVED_PARTA_RULE1_ONLY", "LEADS_ONLY_ON_GAP_AND_MACHINERY",
              "LEAD_BAR_RNG_FRESH_6902_PER_LEAD", "CONT_STOP_IDS_INSTRUCT", "USE_CACHE_TRUE_ALL_FORWARDS",
              "MACHINERY_ROWS_FIRST_2_DE"):
        assert k in fz["rulings"]
    dv = fz["deviations"]["TOP_TOKEN_CHECK_VS_LAPTOP_REF"]
    assert dv["ref"] == "runs/fa_e13/device_ref_laptop.json" and "A7 saved no top tokens" in dv["note"]
    assert dv["ref_sha256"] == T.sha_file(T.DEVICE_REF)
    c = fz["constants"]
    assert (c["B_BOOT"], c["SEED_BOOT"], c["BAND"], c["R_MIN"], c["CLIP"], c["OVERSHOOT"]) == (2000, 6901, 1.0, 0.75,
                                                                                            [-1.0, 2.0], 1.2)
    assert fz["seed"]["seed"] == 63 and fz["seed"]["fallback"] == 68
    assert fz["seed"]["prior_base"] == [56, 57, 58, 59, 60, 62, 64, 65, 66] and fz["seed"]["prior_if_present"] == [61, 67]
    g = fz["generation"]
    assert (g["model"], g["arm"], g["max_new_tokens"], g["chat_path"], g["stop_ids"]) == \
        ("qwen3b", "P1", 256, "qwen_wrap", [151645]) and g["revision"].startswith("aa8e7253")
    assert fz["modal_image"]["python"] == "3.12" and fz["modal_image"]["torch"] == "torch==2.8.0"
    assert fz["random_pairs"]["random"] == [[list(h) for h in s] for s in T.e2_sets()["random"]]
    assert fz["W_result_dev"]["partA_text"].startswith("The heads' weights contribute (share I→B 0.0015")
    assert fz["rows_W"]["counts"]["usable"] == 448 and fz["rows_W"]["populations_n"]["DE"] == 148
    assert fz["s63_arms"] == T.s63_arm_names()


def test_check_freeze_refuses(fz_made, tmp_path):
    p = tmp_path / "freeze.json"
    p.write_text(json.dumps(fz_made, indent=1) + "\n")
    fz, sha = T.check_freeze(p, committed=False)
    assert sha == T.sha_file(p)
    with pytest.raises(SystemExit):
        T.check_freeze(p, committed=True)                                # not tracked by git
    for mut in (lambda f: f["code"].__setitem__("scripts/fa_e13_transplant.py", "0" * 64),
                lambda f: f.__setitem__("leads", [{"unit": "mlp_6_11"}]),
                lambda f: f["constants"].__setitem__("R_MIN", 0.7),
                lambda f: f["generation"].__setitem__("max_new_tokens", 128),
                lambda f: f["W_outputs"].__setitem__("report.json", "0" * 64),
                lambda f: f.__setitem__("wording_template", "x"),
                lambda f: f["s63_arms"].pop()):
        g = json.loads(json.dumps(fz_made))
        mut(g)
        p.write_text(json.dumps(g))
        with pytest.raises(SystemExit):
            T.check_freeze(p, committed=False)
    with pytest.raises(SystemExit):
        T.check_freeze(tmp_path / "none.json", committed=False)


def test_s63_refuses_without_committed_freeze(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        T.load_rows("S63")                         # the guard is lifted only after the freeze check
    with pytest.raises(SystemExit):
        T.build63()
    with pytest.raises(SystemExit):
        T.main(["prep", "--split", "S63"])


class _TinyEngine:
    """An Engine51 with the tiny net and the real instruct tokenizer (gen63's code path: fa_e1.run_free)."""

    def __new__(cls, net, tok):
        import torch
        import exp51_engine as EN
        import fa_e1 as E1

        class E(EN.Engine51):
            def __init__(self):
                self.torch, self.net, self.tok, self.key = torch, net, tok, "qwen3b"
                self.stop_ids, self.edits, self.layers = set(T.GEN_STOP_IDS), None, net.model.layers
                self.name, self.snapshot, self.n_layers, self.hidden = "tiny", Path("tiny"), 36, 64
                self._offset, self._step_no, self._hooks = 0, None, []

            def chat_ids(self, prompt, arm="P1"):
                return E1.chat_ids(self.tok, "qwen3b", prompt, arm)
        return E()


def _s63_like(rows_w: list[dict]) -> list[dict]:
    """W case rows in S63's form (split renamed): the P1 prompt and every field gen63 / prep63 read."""
    import fa_e9 as E9
    by = {r["case_id"]: r for r in E9.rows("task", "W", "P1")}
    return [{**by[x["id"]], "split": "S63"} for x in rows_w]


def test_gen63_tiny(tiny, wdata, itok, tmp_path):
    nets, _ = tiny
    e = _TinyEngine(nets["I"], itok)
    rows = _s63_like(wdata["rows"][:2])
    r = T.gen63(e, rows, tmp_path, layout=2)
    assert r["complete"] and r["n_have"] == 2 and r["generated_this_pass"] == 2
    man = json.loads(T.gen_manifest_path(tmp_path).read_text())
    assert man["settings"] == json.loads(json.dumps(T.gen_settings())) and man["n"] == 2 and man["layout"] == 2
    recs = T.s63_records(tmp_path, rows)
    for (row, rec), x in zip(recs, wdata["rows"][:2]):
        assert rec["prompt_ids"] == x["chat"][:len(rec["prompt_ids"])] and rec["arm"] == "P1"
        assert len(rec["gen_ids"]) <= 256 and rec["stop_rule"] == "last_marker_answer_line"
    r2 = T.gen63(e, rows, tmp_path, layout=2)                       # resumable: nothing regenerated
    assert r2["generated_this_pass"] == 0 and r2["replies_sha256"] == r["replies_sha256"]
    f = T._gen_files(rows, tmp_path)[rows[0]["case_id"]]
    f.write_text(f.read_text().replace('"P1"', '"P2"', 1))
    with pytest.raises(SystemExit):
        T.check_gen(rows, tmp_path)
    with pytest.raises(SystemExit):
        T.gen63(e, rows, tmp_path, layout=2)                        # a changed reply is never re-manifested


def test_prep63_tiny(tiny, wdata, itok, tmp_path):
    """prep for S63 from saved replies (W's own records stand in for gen63's): both renderings, identical ids, the
    same rows as W's prep for the same replies, the manifest sha recorded."""
    import shutil
    import fa_e1 as E1
    nets, _ = tiny
    xs = [x for x in wdata["rows"] if x["task"] == "DE"][:2] + [x for x in wdata["rows"] if x["task"] == "TU"][:1]
    rows = _s63_like(xs)
    for r in rows:
        dst = E1.b0_path(T.gen_root(tmp_path), "qwen3b", "P1", "S63", r["case_id"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(T.W_GEN / f"{r['case_id']}.json", dst)
    T.gen63(_TinyEngine(nets["I"], itok), rows, tmp_path, layout=2)      # all present: only the manifest is written
    d = T.load_rows("S63", records=T.s63_records(tmp_path, rows))
    assert [x["id"] for x in d["rows"]] == [x["id"] for x in xs]
    for got, want in zip(d["rows"], xs):
        for k in ("chat", "plain", "sha_chat", "sha_plain", "gold_id", "cls", "task", "base"):
            assert got[k] == want[k], k
    assert d["counts"]["usable"] == 3 and d["split"] == "S63"


def test_s63_readout_tiny(tiny, wdata, itok, tmp_path):
    nets, _ = tiny
    rows = [x for x in wdata["rows"] if x["task"] == "DE"][:3]
    data = {"split": "S63", "rows": rows, "excluded": [], "tokenizer": wdata["tokenizer"],
            "populations": T.populations(rows), "counts": {**wdata["counts"], "answerable": 3, "usable": 3,
                                                            "excluded": 0}}
    T.stage_base(nets, itok, rows, tmp_path / "base.jsonl")
    T.stage_arms(nets, itok, rows, tmp_path, T.arm_list("S63", T.LEADS), mach=T.mach_rows(data))
    (tmp_path / "device.json").write_text(json.dumps({"pass": True}))      # machinery passes: the read path
    rep = T.readout(tmp_path, data, "S63", T.LEADS)
    assert rep["read"] and rep["settled"] and set(rep["partA"]) >= {"found", "label_text_if_read", "wording_template"}
    assert "agent" not in rep["partA"] and "kv" not in rep["partA"] and rep["partB"]["leads"] == []
    mc = rep["machinery"]
    assert mc["2_full_swap_reproduces_donor"]["pass"] and mc["2_full_swap_reproduces_donor"]["I2B"]["arm"] == "M_full_I2B"
    assert mc["2_self_swap_zero"]["pass"] and mc["3_slicing"]["pass"] and mc["2_restore_checksums"]["pass"]
    assert rep["claims"]["from"].startswith("S63 only")


_SEALED_KEYS = {"label", "label_text", "verdict", "share", "shares", "leads", "leads_if_gap", "claims", "rule1",
                "dD", "G", "G_A7", "R", "D", "P", "by_population", "units", "found"}


def _bad_keys(x, path=""):
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            if k in _SEALED_KEYS or k.endswith("_if_read") or k.endswith("_if_gap") or "verdict" in k:
                out.append(f"{path}/{k}")
            out += _bad_keys(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _bad_keys(v, f"{path}[{i}]")
    return out


def test_s63_sealed_when_machinery_fails(tiny, wdata, itok, tmp_path):
    """S63 with failed machinery (no device.json here): report.json carries only the machinery block, the counts and
    'machinery failed: not read'; every label / verdict / share / *_if_read value goes to report_sealed.json."""
    nets, _ = tiny
    rows = [x for x in wdata["rows"] if x["task"] == "DE"][:3]
    data = {"split": "S63", "rows": rows, "excluded": [], "tokenizer": wdata["tokenizer"],
            "populations": T.populations(rows), "counts": {**wdata["counts"], "answerable": 3, "usable": 3,
                                                            "excluded": 0}}
    T.stage_base(nets, itok, rows, tmp_path / "base.jsonl")
    T.stage_arms(nets, itok, rows, tmp_path, T.arm_list("S63", T.LEADS), mach=T.mach_rows(data))
    rep = T.readout(tmp_path, data, "S63", T.LEADS)
    pub = json.loads((tmp_path / "report.json").read_text())
    assert pub == json.loads(json.dumps(rep, default=float))
    assert not pub["machinery"]["pass"] and pub["read"] is False and pub["settled"]
    assert pub["status"] == "machinery failed: not read"
    assert "opened only on the user's decision" in pub["sealed"]["note"]
    assert _bad_keys(pub) == [], _bad_keys(pub)
    sealed = json.loads((tmp_path / "report_sealed.json").read_text())
    assert pub["sealed"]["sha256"] == T.sha_file(tmp_path / "report_sealed.json")
    A = sealed["partA"]
    assert A["label_if_read"] and A["label_text_if_read"] and A["found"]["I2B"]["rule1"]["verdict"] in ("PASS", "FAIL")
    assert "share" in A["found"]["B2I"] and sealed["step0"]["label_if_read"]
    assert _bad_keys(sealed)
    # machinery passing (a device.json that passes): not sealed, no sealed file written
    (tmp_path / "device.json").write_text(json.dumps({"pass": True}))
    (tmp_path / "report_sealed.json").unlink()
    rep2 = T.readout(tmp_path, data, "S63", T.LEADS)
    assert rep2["read"] and "sealed" not in rep2 and not (tmp_path / "report_sealed.json").exists()
    assert rep2["partA"]["label_text"]
