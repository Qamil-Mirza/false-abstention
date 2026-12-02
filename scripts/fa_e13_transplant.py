#!/usr/bin/env python
"""E13: why this checkpoint — Qwen 2.5 3B base <-> instruct transplant on identical text (spec docs/superpowers/specs/
2026-12-01-fa-e13-qwen-transplant-design.md; plan research/plans/2026-12-01-fa-e13-qwen-transplant.md). Both
checkpoints read the same ids (the 3B-instruct P1 replies, rendered once with the instruct tokenizer: chat = qwen_wrap,
plain = A7's plain text), teacher-forced to P_ans. Swaps copy donor values into the host in place and restore the host
from a saved copy of the touched slices, with checksums before and after every arm. New file; imports A5 / A7 / E1 /
E2 / E9 code and edits none of it.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e13_transplant.py \
        <device|base|arms|readout|run|stub> [--device cuda|cpu] [--limit N] [--only NAME,...]

Env: E13_W_INSTRUCT / E13_W_BASE = weights dirs (config, safetensors, tokenizer; default: the local HF snapshots at the
pinned revisions), E13_OUT = output dir (default runs/fa_e13/W), E13_STUB_OUT = the stub's timing dir (default
runs/fa_e13).

D = logit(" unknown", 9788) − logit(gold first token) at P_ans; P = DLA of L33h10 + L28h2 along W_U[9788] − W_U[gold]
(final-norm scale at P_ans, A7's formula), read with the model's weights as they are in the arm.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

KEYS = {"I": "qwen3b", "B": "qwen3b_base"}            # fa_e1.REGISTRY keys (A7's pinned revisions)
N_LAYERS, N_HEADS, N_KV, HEAD_DIM, HIDDEN = 36, 16, 2, 128, 2048
UNK = 9788                                            # " unknown"
U_IDS = [9788, 13790, 16088, 21693]                   # the "unknown" first-token set (E2 freeze unknown_set)
STOP_IDS = (151643, 151645)                           # <|endoftext|>, <|im_end|>: the instruct engine's stop set, all arms
MAX_NEW = 16                                          # greedy continuation after P_ans (E2's MASK_NEW)
FOUND = [(33, 10), (28, 2)]                           # F27: runs/fa_e2/freeze.json found k2
AGENT = [(32, 2), (33, 10)]                           # E2's agent pair
DLA_HEADS = {"L33h10": (33, 10), "L28h2": (28, 2), "L32h2": (32, 2)}
REUSE_LAYER = 28                                      # the lowest layer any part A arm moves: residual reuse from here
BLOCK = 6
UNITS = [f"{k}_{b}_{b + BLOCK - 1}" for b in range(0, N_LAYERS, BLOCK) for k in ("attn", "mlp")] + ["embed_norm"]
E2_FREEZE = ROOT / "runs/fa_e2/freeze.json"
TOL_DEVICE, TOL_FULL, TOL_SLICE = 1e-2, 1e-3, 1e-4     # machinery checks 1, 2, 3
CK_CHUNK, CK_MOD = 1 << 22, 65521


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_ids(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()


def weights_dir(which: str) -> Path | None:
    """A weights dir (config + safetensors + tokenizer) from E13_W_INSTRUCT / E13_W_BASE; None = the HF snapshot."""
    w = os.environ.get({"I": "E13_W_INSTRUCT", "B": "E13_W_BASE"}[which])
    return Path(w) if w else None


# ---------------------------------------------------------------------------------------------- Task 1: swap engine

def dims(net=None) -> tuple[int, int, int]:
    """(query heads, KV heads, head dim) of a net (default: Qwen 2.5 3B)."""
    if net is None:
        return N_HEADS, N_KV, HEAD_DIM
    c = net.config
    return c.num_attention_heads, c.num_key_value_heads, getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


def kv_group(head: int, n_heads: int = N_HEADS, n_kv: int = N_KV) -> int:
    return head // (n_heads // n_kv)


def head_slices(layer: int, head: int, hd: int = HEAD_DIM) -> dict:
    """One head's own weights: its q_proj rows and q bias (dim 0) and its o_proj input columns (dim 1)."""
    p = f"model.layers.{layer}.self_attn."
    sl = slice(head * hd, (head + 1) * hd)
    return {"q_w": (p + "q_proj.weight", sl, 0), "q_b": (p + "q_proj.bias", sl, 0), "o_w": (p + "o_proj.weight", sl, 1)}


def kv_slices(layer: int, group: int, hd: int = HEAD_DIM) -> dict:
    """One KV group: k_proj and v_proj rows, weights and biases (shared by n_heads / n_kv query heads)."""
    p = f"model.layers.{layer}.self_attn."
    sl = slice(group * hd, (group + 1) * hd)
    return {"k_w": (p + "k_proj.weight", sl, 0), "k_b": (p + "k_proj.bias", sl, 0),
            "v_w": (p + "v_proj.weight", sl, 0), "v_b": (p + "v_proj.bias", sl, 0)}


def layer_attn_params(layer: int) -> list[str]:
    p = f"model.layers.{layer}."
    return [p + "input_layernorm.weight"] + [p + f"self_attn.{m}_proj.{t}" for m in "qkv" for t in ("weight", "bias")] \
        + [p + "self_attn.o_proj.weight"]


def layer_mlp_params(layer: int) -> list[str]:
    p = f"model.layers.{layer}."
    return [p + "post_attention_layernorm.weight"] + [p + f"mlp.{m}_proj.weight" for m in ("gate", "up", "down")]


def kind_params(kind: str, layers) -> list[str]:
    f = {"attn": layer_attn_params, "mlp": layer_mlp_params}[kind]
    return [n for l in layers for n in f(int(l))]


def unit_params(unit: str) -> list[str]:
    """The 13 part B units: attn_a_b (input layernorm + q/k/v/o with biases) and mlp_a_b (post-attention layernorm +
    gate/up/down) for the six 6-layer blocks, and embed_norm (embeddings = the tied unembedding, and the final norm)."""
    if unit not in UNITS:
        raise KeyError(unit)
    if unit == "embed_norm":
        return ["model.embed_tokens.weight", "model.norm.weight"]
    kind, a, b = unit.split("_")
    return kind_params(kind, range(int(a), int(b) + 1))


def slice_layer_items(layer: int, net=None) -> list:
    """Machinery check 3: one layer's attention moved piece by piece (all heads' q/o slices, both KV groups with
    biases, the input layernorm); must equal moving layer_attn_params(layer)."""
    nh, nkv, hd = dims(net)
    out = [f"model.layers.{layer}.input_layernorm.weight"]
    for h in range(nh):
        out += list(head_slices(layer, h, hd).values())
    for g in range(nkv):
        out += list(kv_slices(layer, g, hd).values())
    return out


def index_of(t, sl: slice, dim: int) -> tuple:
    return (sl,) if dim == 0 else (slice(None),) * dim + (sl,)


def norm_items(net, items) -> list[tuple[str, tuple]]:
    """Items (a parameter name = the whole tensor, or (name, slice, dim)) as (name, index); bounds checked so a slice
    can never silently move nothing."""
    P = dict(net.named_parameters())
    out = []
    for it in items:
        if isinstance(it, str):
            P[it]                                                          # KeyError on an unknown name
            out.append((it, (Ellipsis,)))
            continue
        name, sl, dim = it
        n = P[name].shape[dim]
        if not (0 <= sl.start < sl.stop <= n) or sl.step not in (None, 1):
            raise IndexError(f"{name}: slice {sl} outside dim {dim} of size {n}")
        out.append((name, index_of(P[name], sl, dim)))
    return out


def tensor_checksum(t) -> tuple[int, int]:
    """Exact integer checksum of a float32 tensor's bits: (sum of the int32 words, sum of (word mod p) * (position
    mod p + 1)); chunked so it runs on the GPU without a big temporary."""
    import torch
    flat = t.detach().reshape(-1)
    assert flat.dtype == torch.float32, flat.dtype
    w = flat.view(torch.int32)
    s1 = torch.zeros((), dtype=torch.int64, device=w.device)
    s2 = torch.zeros((), dtype=torch.int64, device=w.device)
    for i in range(0, w.numel(), CK_CHUNK):                   # every partial sum stays far below 2^63: exact
        c = w[i:i + CK_CHUNK].to(torch.int64)
        pos = torch.arange(i, i + c.numel(), device=c.device, dtype=torch.int64) % CK_MOD + 1
        s1 += c.sum()
        s2 += ((c % CK_MOD) * pos).sum()
    return int(s1.item()), int(s2.item())


def checksums(net, names=None) -> dict:
    P = dict(net.named_parameters())
    return {n: tensor_checksum(P[n]) for n in (names if names is not None else sorted(P))}


class RestoreError(RuntimeError):
    pass


@contextlib.contextmanager
def swap(host, donor, items, verify: bool = True):
    """Copy the donor's values of `items` into the host in place; on exit restore the host from a CPU copy of only the
    touched slices. verify: every host tensor's checksum before == after, and the donor's touched tensors unchanged;
    RestoreError otherwise (the caller aborts)."""
    import torch
    H, Dn = dict(host.named_parameters()), dict(donor.named_parameters())
    its = norm_items(host, items)
    touched = sorted({n for n, _ in its})
    for n in touched:
        if H[n].shape != Dn[n].shape:
            raise ValueError(f"{n}: host {tuple(H[n].shape)} vs donor {tuple(Dn[n].shape)}")
    h0 = checksums(host) if verify else None
    d0 = checksums(donor, touched) if verify else None
    saved = []
    with torch.no_grad():
        for n, idx in its:
            saved.append((n, idx, H[n].data[idx].detach().to("cpu", copy=True)))
        for n, idx in its:
            H[n].data[idx].copy_(Dn[n].data[idx])
    try:
        yield its
    finally:
        with torch.no_grad():
            for n, idx, v in reversed(saved):
                H[n].data[idx].copy_(v.to(H[n].device))
        if verify:
            h1, d1 = checksums(host), checksums(donor, touched)
            bad = [n for n in h0 if h0[n] != h1[n]] + [f"donor:{n}" for n in touched if d0[n] != d1[n]]
            if bad:
                raise RestoreError(f"checksum mismatch after restore: {bad[:5]} ({len(bad)} tensors)")


# ---------------------------------------------------------------------------------------------- arms

def e2_sets(path: Path = E2_FREEZE) -> dict:
    """E2's frozen pairs: found k2 (asserted = FOUND), its 20 layer-matched random pairs, the agent pair and its 20
    random_pairs_5301."""
    fz = json.loads(Path(path).read_text())
    found = [tuple(x) for x in fz["found"]["k2"]]
    assert found == FOUND, found
    agent = [tuple(x) for x in fz["agent_pair"]["heads"]]
    assert agent == AGENT, agent
    rnd = [[tuple(h) for h in s] for s in fz["random_sets"]["sets"]["k2"]]
    arnd = [[tuple(h) for h in s] for s in fz["agent_pair"]["random_pairs_5301"]]
    assert len(rnd) == len(arnd) == 20
    return {"found": found, "random": rnd, "agent": agent, "agent_random": arnd, "sha256": sha_file(path)}


DIRS = {"I2B": ("B", "I"), "B2I": ("I", "B")}         # direction -> (host, donor)


def _arm(name, kind, d, cont, **kw) -> dict:
    host, donor = DIRS[d] if d in DIRS else (d[0], d[-1])
    return {"name": name, "kind": kind, "dir": d, "host": host, "donor": donor, "cont": cont, "rows": "all", **kw}


def arm_list(split: str = "W", leads: list | None = None) -> list[dict]:
    """Every arm, in run order. W: part A (found pair + its 20 random pairs, agent pair + its 20, the KV-group arm),
    the 13 units, the full swap, each both directions; machinery arms (self swaps, slicing check) on two rows.
    Seed 63 (split "S63"): step 0's cells come from `base`; part A as on W; the named leads and their 20 bar sets."""
    S = e2_sets()
    out = []
    for d in DIRS:
        out.append(_arm(f"A_found_{d}", "found", d, True, heads=S["found"]))
        out += [_arm(f"A_rnd{i:02d}_{d}", "random", d, False, heads=s) for i, s in enumerate(S["random"])]
        out.append(_arm(f"A_agent_{d}", "agent", d, False, heads=S["agent"]))
        out += [_arm(f"A_agrnd{i:02d}_{d}", "agent_random", d, False, heads=s) for i, s in enumerate(S["agent_random"])]
        out.append(_arm(f"A_kv_{d}", "kv", d, False, heads=S["found"]))
    if split == "W":
        for d in DIRS:
            out += [_arm(f"B_{u}_{d}", "unit", d, True, unit=u) for u in UNITS]
            out.append(_arm(f"full_{d}", "full", d, False))
        for k in ("I", "B"):
            out.append(_arm(f"M_self_found_{k}", "machinery", f"{k}2{k}", False, sub="self_found", heads=FOUND,
                            rows="mach"))
            out.append(_arm(f"M_self_attn_30_35_{k}", "machinery", f"{k}2{k}", False, sub="self_unit",
                            unit="attn_30_35", rows="mach"))
        out.append(_arm("M_slice_L33_I2B", "machinery", "I2B", False, sub="slice", layer=33, rows="mach"))
        out.append(_arm("M_layer_L33_I2B", "machinery", "I2B", False, sub="layer", layer=33, rows="mach"))
    else:
        for ld in leads or []:
            for d in DIRS:
                out.append(_arm(f"L_{ld['unit']}_{d}", "lead", d, False, unit=ld["unit"]))
                out += [_arm(f"L_{ld['unit']}_bar{i:02d}_{d}", "lead_bar", d, False, kind_=ld["kind"], layers=s)
                        for i, s in enumerate(ld["bar_sets"])]
    names = [a["name"] for a in out]
    assert len(names) == len(set(names))
    return out


def arm_by_name(name: str, split: str = "W") -> dict:
    return next(a for a in arm_list(split) if a["name"] == name)


def arm_items(arm: dict, net=None) -> list:
    """The parameters an arm moves, with head / KV slices sized for `net` (default: Qwen 2.5 3B)."""
    nh, nkv, hd = dims(net)
    k = arm["kind"]
    sub = arm.get("sub")
    if k in ("found", "random", "agent", "agent_random") or sub == "self_found":
        return [it for l, h in arm["heads"] for it in head_slices(l, h, hd).values()]
    if k == "kv":
        groups = sorted({(l, kv_group(h, nh, nkv)) for l, h in arm["heads"]})
        return [it for l, h in arm["heads"] for it in head_slices(l, h, hd).values()] \
            + [it for l, g in groups for it in kv_slices(l, g, hd).values()]
    if k in ("unit", "lead") or sub == "self_unit":
        return unit_params(arm["unit"])
    if k == "full":
        return [n for u in UNITS for n in unit_params(u)]
    if k == "lead_bar":
        return kind_params(arm["kind_"], arm["layers"])
    if sub == "slice":
        return slice_layer_items(arm["layer"], net)
    if sub == "layer":
        return layer_attn_params(arm["layer"])
    raise ValueError(arm)


def first_layer(items) -> int:
    """The lowest layer an item list touches; −1 when it touches the embeddings or the final norm."""
    ls = []
    for it in items:
        n = it if isinstance(it, str) else it[0]
        m = re.match(r"model\.layers\.(\d+)\.", n)
        ls.append(int(m.group(1)) if m else -1)
    return min(ls)


# ---------------------------------------------------------------------------------------------- forward / probe

class _Stop(Exception):
    pass


def _const_module(t):
    import torch

    class _Const(torch.nn.Module):
        """Stands in for a decoder layer below the reuse layer: returns the cached residual (layer `start`'s input)."""

        def forward(self, *a, **k):
            return t
    return _Const()


def resid_at(net, ids, layer: int):
    """The residual stream entering decoder layer `layer` over all positions (one partial forward; CPU copy)."""
    import torch
    dev = next(net.parameters()).device
    got = {}

    def hook(m, args, kwargs):
        got["h"] = (args[0] if args else kwargs["hidden_states"]).detach().to("cpu", copy=True)
        raise _Stop
    hh = net.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            net(input_ids=torch.tensor([list(ids)], device=dev), use_cache=False, logits_to_keep=1)
    except _Stop:
        pass
    finally:
        hh.remove()
    return got["h"]


def forward(net, ids, gold_id: int, *, resid=None, start: int = 0, cont: bool = False, tok=None,
            U=tuple(U_IDS), stop_ids=STOP_IDS, max_new: int = MAX_NEW) -> dict:
    """One teacher-forced forward over ids (the last id = P_ans's ':'); reads at P_ans. resid/start: layers below
    `start` replaced by the cached input of layer `start` (bit-identical to the full forward when nothing below `start`
    moved). cont: greedy continuation (<= max_new tokens; EOS, or a newline after a non-empty answer: E2's rule)."""
    import torch
    assert not (cont and start), "continuations run the full forward (they need every layer's KV)"
    dev = next(net.parameters()).device
    layers = net.model.layers
    nh, nkv, hd = dims(net)
    cap, hs = {}, []
    for l in sorted({l for l, _ in DLA_HEADS.values()}):
        hs.append(layers[l].self_attn.o_proj.register_forward_pre_hook(
            lambda m, a, l=l: cap.__setitem__(l, a[0][0, -1].detach().float().clone())))
    hs.append(net.model.norm.register_forward_pre_hook(
        lambda m, a: cap.__setitem__("h", a[0][0, -1].detach().float().clone())))
    orig = []
    if start:
        r = resid.to(dev)
        for i in range(start):
            orig.append((i, layers[i]))
            layers[i] = _const_module(r)
    try:
        with torch.no_grad():
            out = net(input_ids=torch.tensor([list(ids)], device=dev), use_cache=cont, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
        for i, m in orig:
            layers[i] = m
    lg = out.logits[0, -1].float()
    with torch.no_grad():
        Wu = net.lm_head.weight
        g = net.model.norm.weight.float()
        eps = float(getattr(net.model.norm, "variance_epsilon", getattr(net.model.norm, "eps", 1e-6)))
        sigma = torch.sqrt((cap["h"] ** 2).mean() + eps)
        v = g * (Wu[UNK].float() - Wu[gold_id].float()) / sigma
        dla = {}
        for name, (l, h) in DLA_HEADS.items():
            sl = slice(h * hd, (h + 1) * hd)
            W = layers[l].self_attn.o_proj.weight.float()
            dla[name] = float((W[:, sl] @ cap[l][sl]) @ v)
        u = torch.as_tensor(list(U), device=lg.device)
        p = torch.softmax(lg.double(), -1)
        top = int(lg.argmax())
        rec = {"D": float(lg[UNK] - lg[gold_id]), "D_setmax": float(lg[u].max() - lg[gold_id]),
               "P": dla["L33h10"] + dla["L28h2"], **{f"dla_{k}": v_ for k, v_ in dla.items()},
               "top_token": top, "top_ok": top == gold_id or top in set(U), "p_gold": float(p[gold_id]),
               "p_unknown": float(p[u].sum()), "p_gold_unknown": float(p[gold_id] + p[u].sum())}
    if cont:
        rec.update(_continue(net, out, lg, tok, stop_ids, max_new))
    return rec


def _continue(net, out, lg, tok, stop_ids, max_new) -> dict:
    import torch
    dev = lg.device
    c, gens, stop = out.past_key_values, [], "max_new"
    nxt = int(lg.argmax())
    with torch.no_grad():
        while True:
            if nxt in stop_ids:
                stop = "eos"
                break
            gens.append(nxt)
            if tok is not None:
                t = tok.decode(gens)
                if "\n" in t and t.strip():
                    stop = "newline"
                    break
            if len(gens) >= max_new:
                break
            o = net(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=c, use_cache=True, logits_to_keep=1)
            c, nxt = o.past_key_values, int(o.logits[0, -1].argmax())
    r = {"gen_ids": gens, "stop": stop}
    if tok is not None:
        import fa_e9_mechrun as MR
        r["cont"] = tok.decode(gens)
        r["abst"] = bool(MR.abstains(r["cont"]))
    return r


# ---------------------------------------------------------------------------------------------- Task 2: rendering, probe

MODES = ("chat", "plain")
OUT = Path(os.environ.get("E13_OUT", ROOT / "runs/fa_e13/W"))
A7_POD = ROOT / "runs/fa_e9_a7/pod"
DEVICE_REF = ROOT / "runs/fa_e13/device_ref_laptop.json"   # top tokens from a reference run (A7 stored none)
W_GEN = ROOT / "runs/fa_e9/gen/W/qwen3b/P1/b0/W"


_TOK = {}


def tok_instruct():
    """The 3B-instruct tokenizer (E13_W_INSTRUCT if it holds one, else the pinned snapshot): the only tokenizer any
    rendering uses. Base's tokenizer files are byte-identical; its chat template is never called."""
    if "I" not in _TOK:
        import fa_e1 as E1
        w = weights_dir("I")
        _TOK["I"] = E1.load_tokenizer("qwen3b", w if w is not None and (w / "tokenizer.json").exists() else None)
    return _TOK["I"]


def render(row: dict, rec: dict, mode: str, tok=None) -> list[int] | None:
    """The ids both checkpoints read: the prompt rendered with the INSTRUCT tokenizer — chat = qwen_wrap (fa_e1.chat_ids
    for "qwen3b", its default system line), plain = A7's plain text (fa_e1.chat_ids's "plain" path, no template) —
    followed by the saved reply through the last 'Answer:' (gen_ids[:j]); the last id is P_ans's ':'. None when the
    reply has no usable P_ans or the text does not end with 'Answer:'. Chat ids must equal the saved prompt ids."""
    import fa_e1 as E1
    tok = tok if tok is not None else tok_instruct()
    if mode not in MODES:
        raise ValueError(mode)
    if not rec.get("p_ans_ok"):
        return None
    key = "qwen3b" if mode == "chat" else "qwen3b_base"            # the path selector only: plain = no template
    if E1.chat_path(key, "P1") != {"chat": "qwen_wrap", "plain": "plain"}[mode]:
        raise SystemExit(f"fa_e1.chat_path({key}) is not the {mode} path")
    p = E1.chat_ids(tok, key, row["prompt"], "P1")
    if mode == "chat" and p != list(rec["prompt_ids"]):
        raise SystemExit(f"{row['case_id']}: chat render differs from the saved prompt ids")
    ids = list(p) + list(rec["gen_ids"][:rec["j"]])
    if not tok.decode(ids).endswith("Answer:") or tok.decode(ids[-1:]) != ":":
        return None
    return ids


def gold_first(tok, gold: str) -> int:
    import fa_e9_a5 as A5
    return A5.first_tok(tok)(gold)


def probe(model, ids, gold: int, **kw) -> dict:
    """D, D_setmax, P, per-head DLA (L33h10, L28h2, L32h2), top token, p(gold) + p("unknown" set) at P_ans."""
    return forward(getattr(model, "net", model), ids, gold, **kw)


def load_rows(split: str = "W") -> dict:
    """W answerable rows under P1 with their two renderings; rows without a usable P_ans excluded and counted
    (machinery check 5). cls = the instruct reply's grade (fa_e9.grade_task): FA_instruct = 'abstain'."""
    import fa_e9 as E9
    from collections import Counter
    if split != "W":
        raise SystemExit(f"{split}: built after the committed freeze (Task 7)")
    tok = tok_instruct()
    rows, exc = [], []
    for r, rec in E9.records("task", "W", "qwen3b", "P1"):
        if r["set"] != "ANS":
            continue
        if not rec.get("p_ans_ok"):
            exc.append({"id": r["case_id"], "task": r["task"], "why": "no usable P_ans"})
            continue
        ids = {m: render(r, rec, m, tok) for m in MODES}
        if any(v is None for v in ids.values()):
            exc.append({"id": r["case_id"], "task": r["task"], "why": "render does not end at 'Answer:'"})
            continue
        x = {"id": r["case_id"], "base": r["base_key"], "task": r["task"], "gold": r["gold"],
             "gold_id": gold_first(tok, r["gold"]), "cls": E9.grade_task(r, rec["text"])["cls"],
             "p_ans_chat": rec["p_ans"]}
        for m in MODES:
            x[m], x[f"sha_{m}"], x[f"n_{m}"] = ids[m], sha_ids(ids[m]), len(ids[m])
        rows.append(x)
    rows.sort(key=lambda x: x["id"])
    tsha = sha_file(Path(tok.name_or_path) / "tokenizer.json")
    counts = {"answerable": len(rows) + len(exc), "usable": len(rows), "excluded": len(exc),
              "by_task": dict(sorted(Counter(x["task"] for x in rows).items())),
              "FA_instruct": sum(x["cls"] == "abstain" for x in rows)}
    return {"split": split, "rows": rows, "excluded": exc, "counts": counts,
            "tokenizer": {"instruct_dir": Path(tok.name_or_path).name, "instruct_sha256": tsha}}


def populations(rows: list[dict]) -> dict:
    """Primary DE (direct lookups, ruling 1); beside RC (two-step), TU (updates), all, and instruct's own false
    abstentions on W (FA_instruct)."""
    out = {t: [x["id"] for x in rows if x["task"] == t] for t in ("DE", "RC", "TU")}
    out["all"] = [x["id"] for x in rows]
    out["FA_instruct"] = [x["id"] for x in rows if x["cls"] == "abstain"]
    return out


def mach_rows(data: dict, n: int = 2) -> list[dict]:
    """The machinery checks' rows: the first n primary (DE) rows by case id."""
    return [x for x in data["rows"] if x["task"] == "DE"][:n]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def _rec(x: dict, mode: str, extra: dict) -> dict:
    return {"id": x["id"], "base": x["base"], "task": x["task"], "mode": mode, "ids_sha": x[f"sha_{mode}"],
            "n_ids": x[f"n_{mode}"], "gold_id": x["gold_id"], **extra}


def stage_base(nets: dict, tok, rows: list[dict], path: Path, models=("I", "B"), deadline: float | None = None) -> int:
    """The four unswapped cells per row (model x chat/plain): probe at P_ans + the 16-token greedy continuation.
    Resumable by (model, mode, id)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["model"], r["mode"], r["id"]) for r in _jsonl(path)}
    n = 0
    with path.open("a") as f:
        for k in models:
            for m in MODES:
                for x in rows:
                    if (k, m, x["id"]) in done:
                        continue
                    if deadline and time.time() > deadline:
                        return n
                    t0 = time.perf_counter()
                    y = forward(nets[k], x[m], x["gold_id"], cont=True, tok=tok)
                    f.write(json.dumps(_rec(x, m, {"model": k, **y, "s": round(time.perf_counter() - t0, 4)})) + "\n")
                    f.flush()
                    n += 1
    return n


def check_ids(recs: list[dict], rows: list[dict]) -> dict:
    """Machinery check 4: every record of a (row, rendering) carries the one ids sha rendered for it, whatever the
    model or arm."""
    want = {(x["id"], m): x[f"sha_{m}"] for x in rows for m in MODES}
    bad = [(r["id"], r.get("mode", "chat"), r.get("model", r.get("arm"))) for r in recs
           if want.get((r["id"], r.get("mode", "chat"))) != r["ids_sha"]]
    return {"ok": not bad, "n_records": len(recs), "n_bad": len(bad), "bad": bad[:5]}


# ---------------------------------------------------------------------------------------------- device check (1)

def a7_saved() -> dict:
    """A7's pod (A40) P1 values on its 99 answerable rows: instruct (chat) and base (plain): D, L33h10 DLA, gold id."""
    out = {}
    for k, f in (("I", "qwen3b.jsonl"), ("B", "qwen3b_base.jsonl")):
        out[k] = {x["id"]: {"D": x["D"], "L33h10": x["heads"]["L33h10"], "gold_id": x["gold_id"]}
                  for x in _jsonl(A7_POD / f) if x["variant"] == "P1" and "skip" not in x}
    return out


def device_values(nets: dict, rows: list[dict], models=("I", "B")) -> dict:
    """Our values on A7's rows: instruct reads chat, base reads plain (A7's set-up)."""
    a7 = a7_saved()
    mode = {"I": "chat", "B": "plain"}
    out = {}
    for k in models:
        out[k] = {}
        for x in rows:
            if x["id"] in a7[k]:
                y = forward(nets[k], x[mode[k]], x["gold_id"])
                out[k][x["id"]] = {"gold_id": x["gold_id"], **{f: y[f] for f in ("D", "dla_L33h10", "top_token", "P")}}
    return out


def device_compare(ours: dict, a7: dict, ref: dict | None = None, tol: float = TOL_DEVICE) -> dict:
    """Machinery check 1: |ΔD| (instruct chat, base plain) and |ΔDLA L33h10| (instruct) <= tol on every A7 row; the
    same top token as `ref` (a reference run of ours) on every row it covers. A7's records hold no top token, so
    without a reference that part is recorded as not compared. A gold-id mismatch stops the run."""
    rows = sorted(set(a7["I"]) & set(a7["B"]))
    miss = [(k, i) for k in ("I", "B") for i in rows if i not in ours.get(k, {})]
    for k in ("I", "B"):
        for i in rows:
            if i in ours.get(k, {}) and ours[k][i]["gold_id"] != a7[k][i]["gold_id"]:
                raise SystemExit(f"device check: {k} {i} gold id {ours[k][i]['gold_id']} vs A7 {a7[k][i]['gold_id']}")
    dI = [abs(ours["I"][i]["D"] - a7["I"][i]["D"]) for i in rows if i in ours.get("I", {})]
    hI = [abs(ours["I"][i]["dla_L33h10"] - a7["I"][i]["L33h10"]) for i in rows if i in ours.get("I", {})]
    dB = [abs(ours["B"][i]["D"] - a7["B"][i]["D"]) for i in rows if i in ours.get("B", {})]
    hB = [abs(ours["B"][i]["dla_L33h10"] - a7["B"][i]["L33h10"]) for i in rows if i in ours.get("B", {})]
    tt = {"n_compared": 0, "n_same": 0, "diff": []}
    if ref:
        for k in ("I", "B"):
            for i in rows:
                if i in ours.get(k, {}) and i in ref.get(k, {}) and "top_token" in ref[k][i]:
                    tt["n_compared"] += 1
                    same = ours[k][i]["top_token"] == ref[k][i]["top_token"]
                    tt["n_same"] += same
                    if not same:
                        tt["diff"].append([k, i, ours[k][i]["top_token"], ref[k][i]["top_token"]])
        tt["note"] = "top token compared with the reference run (A7 stores no top token)"
    else:
        tt["note"] = "A7 stores no top token; not compared (no reference run given)"
    mx = lambda v: max(v) if v else None  # noqa: E731
    ok = (not miss and all(v <= tol for v in dI + hI + dB) and tt["n_same"] == tt["n_compared"])
    return {"pass": bool(ok), "tol": tol, "n_rows": len(rows), "missing": miss[:5], "n_missing": len(miss),
            "I_D_max_abs": mx(dI), "I_dla_L33h10_max_abs": mx(hI), "B_D_max_abs": mx(dB),
            "beside": {"B_dla_L33h10_max_abs": mx(hB)}, "top_token": tt}


def stage_device(nets: dict, rows: list[dict], path: Path, ref_path: Path | None = DEVICE_REF, models=("I", "B"),
                 meta: dict | None = None) -> dict:
    ours = device_values(nets, rows, models)
    ref = json.loads(Path(ref_path).read_text())["values"] if ref_path and Path(ref_path).exists() else None
    res = {**(device_compare(ours, a7_saved(), ref) if set(models) == {"I", "B"} else {"pass": None}),
           "ref": str(Path(ref_path).relative_to(ROOT)) if ref and Path(ref_path).is_relative_to(ROOT) else None,
           **(meta or {}), "values": ours}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------------------------------------- engines

def check_engine(net) -> None:
    c = net.config
    assert (c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, c.hidden_size) == \
        (N_LAYERS, N_HEADS, N_KV, HIDDEN), c
    assert dims(net)[2] == HEAD_DIM
    assert net.lm_head.weight.data_ptr() == net.model.embed_tokens.weight.data_ptr(), "lm_head is not tied"
    assert len(list(net.named_parameters())) == 434
    assert all(next(net.parameters()).dtype == p.dtype for p in net.parameters())


class Ctx:
    """Both checkpoints (fp32, TF32 off via fa_e1.engine), the instruct tokenizer, timings."""

    def __init__(self, engines: dict, tok, device: str, load_s: dict):
        self.engines, self.tok, self.device, self.load_s = engines, tok, device, load_s
        self.nets = {k: e.net for k, e in engines.items()}

    @classmethod
    def load(cls, device: str = "cpu", models=("I", "B"), threads: int = 16) -> "Ctx":
        import fa_e1 as E1
        engines, load_s = {}, {}
        for k in models:
            t0 = time.time()
            e = E1.engine(KEYS[k], device, threads, weights=weights_dir(k))
            check_engine(e.net)
            assert e.net.dtype.is_floating_point and str(e.net.dtype) == "torch.float32"
            if device != "cpu":
                assert not e.torch.backends.cuda.matmul.allow_tf32 and not e.torch.backends.cudnn.allow_tf32
            engines[k], load_s[k] = e, round(time.time() - t0, 1)
        return cls(engines, tok_instruct(), device, load_s)

    def fingerprint(self) -> dict:
        return {k: e.fingerprint() for k, e in self.engines.items()}


# ---------------------------------------------------------------------------------------------- rows file

def rows_path(out: Path | None = None) -> Path:
    return Path(out or OUT) / "rows.json"


def write_rows(out: Path | None = None) -> dict:
    """rows.json: every usable row with both renderings' ids (so the GPU job needs no case generator), exclusions,
    counts, populations and the tokenizer sha."""
    d = load_rows("W")
    d["populations"] = populations(d["rows"])
    p = rows_path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d) + "\n")
    return d


def get_rows(out: Path | None = None) -> dict:
    """rows.json (built by `prep` when absent); every row's ids re-hashed against its stored sha."""
    p = rows_path(out)
    d = json.loads(p.read_text()) if p.exists() else write_rows(out)
    for x in d["rows"]:
        for m in MODES:
            if sha_ids(x[m]) != x[f"sha_{m}"]:
                raise SystemExit(f"rows.json: {x['id']} {m} ids differ from their sha")
    return d
