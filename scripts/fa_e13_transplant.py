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
STOP_IDS = (151643, 151645)                           # <|endoftext|>, <|im_end|>: continuations, every model and arm
GEN_STOP_IDS = (151645,)                              # the instruct engine's stop set (fa_e1.engine: <|im_end|> = eos)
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
    Seed 63 (split "S63", the frozen list): step 0's cells come from `base`; part A = the found pair and its 20 random
    pairs, both directions (no agent pair, no KV arm, no units); the frozen leads and their 20 bar sets (none: the
    freeze's LEADS = []); machinery arms on two rows, the full swap among them (check 2 on those rows)."""
    S = e2_sets()
    out = []
    for d in DIRS:
        out.append(_arm(f"A_found_{d}", "found", d, True, heads=S["found"]))
        out += [_arm(f"A_rnd{i:02d}_{d}", "random", d, False, heads=s) for i, s in enumerate(S["random"])]
        if split == "W":
            out.append(_arm(f"A_agent_{d}", "agent", d, False, heads=S["agent"]))
            out += [_arm(f"A_agrnd{i:02d}_{d}", "agent_random", d, False, heads=s)
                    for i, s in enumerate(S["agent_random"])]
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
        for k in ("I", "B"):
            out.append(_arm(f"M_self_found_{k}", "machinery", f"{k}2{k}", False, sub="self_found", heads=FOUND,
                            rows="mach"))
            out.append(_arm(f"M_self_attn_30_35_{k}", "machinery", f"{k}2{k}", False, sub="self_unit",
                            unit="attn_30_35", rows="mach"))
        out.append(_arm("M_slice_L33_I2B", "machinery", "I2B", False, sub="slice", layer=33, rows="mach"))
        out.append(_arm("M_layer_L33_I2B", "machinery", "I2B", False, sub="layer", layer=33, rows="mach"))
        for d in DIRS:
            out.append(_arm(f"M_full_{d}", "machinery", d, False, sub="full", rows="mach"))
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
    if k == "full" or sub == "full":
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
            net(input_ids=torch.tensor([list(ids)], device=dev), use_cache=True, logits_to_keep=1)
    except _Stop:
        pass
    finally:
        hh.remove()
    return got["h"]


def forward(net, ids, gold_id: int, *, resid=None, start: int = 0, cont: bool = False, tok=None,
            U=tuple(U_IDS), stop_ids=STOP_IDS, max_new: int = MAX_NEW) -> dict:
    """One teacher-forced forward over ids (the last id = P_ans's ':'); reads at P_ans. resid/start: layers below
    `start` replaced by the cached input of layer `start` (bit-identical to the full forward when nothing below `start`
    moved). cont: greedy continuation (<= max_new tokens; EOS, or a newline after a non-empty answer: E2's rule).
    Every forward here (and resid_at) runs with use_cache=True, so the base pass, the reuse path and the residual
    capture share one mask / attention path (the self-swap check asks for ΔD = 0 exactly)."""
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
            out = net(input_ids=torch.tensor([list(ids)], device=dev), use_cache=True, logits_to_keep=1)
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


def load_rows(split: str = "W", records: list | None = None) -> dict:
    """Answerable rows under P1 with their two renderings; rows without a usable P_ans excluded and counted
    (machinery check 5). cls = the instruct reply's grade (fa_e9.grade_task): FA_instruct = 'abstain'. W: E9's saved
    replies. S63: only after the freeze check (s63_records: the frozen split's rows and the gen63 replies, manifest
    checked); `records` = (row, rec) pairs given directly (tests)."""
    import fa_e9 as E9
    from collections import Counter
    if records is None:
        if split == "W":
            records = E9.records("task", "W", "qwen3b", "P1")
        elif split == S63:
            check_freeze()
            records = s63_records()
        else:
            raise SystemExit(f"{split}: unknown split")
    tok = tok_instruct()
    rows, exc = [], []
    for r, rec in records:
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


def write_rows(out: Path | None = None, split: str = "W") -> dict:
    """rows.json: every usable row with both renderings' ids (so the GPU job needs no case generator), exclusions,
    counts, populations and the tokenizer sha. S63: from the gen63 replies (manifest checked), after the freeze check;
    also records the gen manifest's sha."""
    d = load_rows(split)
    if split == S63:
        d["gen_manifest_sha256"] = sha_file(gen_manifest_path(out))
    d["populations"] = populations(d["rows"])
    p = rows_path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d) + "\n")
    return d


def get_rows(out: Path | None = None, split: str = "W") -> dict:
    """rows.json (built by `prep` when absent); every row's ids re-hashed against its stored sha. S63: the gen
    manifest must still match the sha rows.json was built from."""
    p = rows_path(out)
    d = json.loads(p.read_text()) if p.exists() else write_rows(out, split)
    if d.get("split", "W") != split:
        raise SystemExit(f"{p}: rows of split {d.get('split')}, not {split}")
    if split == S63 and sha_file(gen_manifest_path(out)) != d.get("gen_manifest_sha256"):
        raise SystemExit("S63 rows.json was not built from the current gen63 manifest")
    for x in d["rows"]:
        for m in MODES:
            if sha_ids(x[m]) != x[f"sha_{m}"]:
                raise SystemExit(f"rows.json: {x['id']} {m} ids differ from their sha")
    return d


# ---------------------------------------------------------------------------------------------- Task 3: arms

def stage_arms(nets: dict, tok, rows: list[dict], out: Path, arms: list[dict], mach: list[dict] | None = None,
               deadline: float | None = None, limit_rows: int | None = None, log=None) -> dict:
    """Arms OUTER, rows INNER: per arm one swap, every row teacher-forced on its chat ids (plus the continuation on
    cont arms), one restore with checksums (RestoreError aborts the run). Arms that move nothing below REUSE_LAYER and
    need no continuation start at layer 28 from the host's cached residual (bit-identical; built from the unswapped
    host, one host's cache held at a time). Resumable: arms/<name>.jsonl per row, arms/<name>.meta.json when done."""
    out = Path(out) / "arms"
    out.mkdir(parents=True, exist_ok=True)
    mach = mach if mach is not None else [x for x in rows if x["task"] == "DE"][:2]
    cache: dict = {}
    res = {}
    for arm in arms:
        name = arm["name"]
        meta_p = out / f"{name}.meta.json"
        if meta_p.exists() and json.loads(meta_p.read_text()).get("complete"):
            continue
        if deadline and time.time() > deadline:
            break
        rs = mach if arm["rows"] == "mach" else rows
        path = out / f"{name}.jsonl"
        done = {r["id"] for r in _jsonl(path)}
        todo = [x for x in rs if x["id"] not in done]
        if limit_rows is not None:
            todo = todo[:limit_rows]
        host, donor = nets[arm["host"]], nets[arm["donor"]]
        items = arm_items(arm, host)
        fl = first_layer(items)
        reuse = (not arm["cont"]) and fl >= REUSE_LAYER
        if reuse and todo:                                    # built from the UNSWAPPED host, before the swap
            if cache.get("host") != arm["host"]:
                cache = {"host": arm["host"], "h": {}}
            need = [x for x in todo if x["id"] not in cache["h"]]
            t0 = time.perf_counter()
            for x in need:
                cache["h"][x["id"]] = resid_at(host, x["chat"], REUSE_LAYER)
            if log and need:
                log(f"residual cache for {arm['host']}: {len(need)} rows, {time.perf_counter() - t0:.1f} s")
        t0 = time.perf_counter()
        ok, n = True, 0
        try:
            with swap(host, donor, items):
                t1 = time.perf_counter()
                with path.open("a") as f:
                    for x in todo:
                        if deadline and time.time() > deadline:
                            break
                        s0 = time.perf_counter()
                        kw = {"resid": cache["h"][x["id"]], "start": REUSE_LAYER} if reuse else \
                            {"cont": arm["cont"], "tok": tok}
                        y = forward(host, x["chat"], x["gold_id"], **kw)
                        f.write(json.dumps(_rec(x, "chat", {"arm": name, **y,
                                                            "s": round(time.perf_counter() - s0, 4)})) + "\n")
                        f.flush()
                        n += 1
                t2 = time.perf_counter()
        except RestoreError as ex:
            ok = False
            meta_p.write_text(json.dumps({"arm": name, "complete": False, "checksum_ok": False, "error": str(ex)}) + "\n")
            raise SystemExit(f"{name}: {ex}; run aborted") from None
        t3 = time.perf_counter()
        n_have = len({r["id"] for r in _jsonl(path)})
        meta = {"arm": name, "kind": arm["kind"], "dir": arm["dir"], "host": arm["host"], "donor": arm["donor"],
                "complete": n_have == len(rs), "checksum_ok": ok, "n_rows": n_have, "n_this_pass": n,
                "n_items": len(items), "first_layer": fl, "reuse": reuse, "cont": arm["cont"],
                "s_fixed": round((t1 - t0) + (t3 - t2), 3), "s_rows": round(t2 - t1, 3)}
        if meta["complete"]:
            meta_p.write_text(json.dumps(meta) + "\n")
        res[name] = meta
        if log:
            log(f"{name}: {n} rows, fixed {meta['s_fixed']} s, rows {meta['s_rows']} s, reuse {reuse}")
    return res


# ---------------------------------------------------------------------------------------------- Task 3: read-out

B_BOOT, SEED_BOOT, SEED_LEAD = 2000, 6901, 6902
BAND, R_MIN, MEASURABLE = 1.0, 0.75, 0.5              # ruling 2: no gap = CI inside [−1, +1]; R lower >= 0.75
SHARE_CARRY, SHARE_LEAD, OVERSHOOT, CLIP = 0.5, 0.3, 1.2, (-1.0, 2.0)
N_BAR, N_LEADS = 20, 2
PRIMARY = "DE"


def boot_matrix(bases: list[str], B: int = B_BOOT, seed: int = SEED_BOOT) -> np.ndarray:
    """[B, n] draw counts: base keys resampled with replacement (fa_e9_report._Boot, A5 / A7's plan); every row of a
    drawn base counts as often as its base was drawn. One matrix is shared by every quantity of a population."""
    import fa_e9_report as R
    bt = R._Boot(list(bases), B, seed)
    return np.stack([bt.W[:, bt.idx[b]] for b in bases], axis=1)


def _ci(d: np.ndarray) -> list:
    import fa_e9_report as R
    return R._ci(np.asarray(d, float))


def boot_mean(v, C: np.ndarray) -> dict:
    v = np.asarray(v, float)
    if not len(v):
        return {"est": None, "ci95": [None, None], "n": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (C @ v) / C.sum(1)
    return {"est": float(v.mean()), "ci95": _ci(d), "n": int(len(v))}


def boot_ratio(num, den, C: np.ndarray) -> dict:
    a, b = np.asarray(num, float), np.asarray(den, float)
    if not len(a):
        return {"est": None, "ci95": [None, None], "n": 0}
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (C @ a) / (C @ b)
    return {"est": float(a.mean() / b.mean()), "ci95": _ci(d), "n": int(len(a))}


def _clip(v):
    return None if v is None else float(min(max(v, CLIP[0]), CLIP[1]))


def share(dD, G, C: np.ndarray, direction: str) -> dict:
    """s(I→B) = mean ΔD / mean G, s(B→I) = −mean ΔD / mean G, per draw on the same draws. est / ci95 are UNCLIPPED
    (the rules read them); display values are clipped to [−1, 2]; overshoot = CI lower > 1.2."""
    sg = 1.0 if direction == "I2B" else -1.0
    r = boot_ratio(sg * np.asarray(dD, float), G, C)
    lo = r["ci95"][0]
    return {**r, "display": _clip(r["est"]), "display_ci95": [_clip(x) for x in r["ci95"]],
            "overshoot": bool(lo is not None and lo > OVERSHOOT)}


def rule1_dir(X: np.ndarray, C: np.ndarray, direction: str) -> dict:
    """E2's rule1 (fa_e2_heads.rule1) on per-row ΔD [n, 21] (col 0 the swapped set, 1..20 its random sets), in the
    expected direction: I→B ΔD > 0, B→I ΔD < 0 (−ΔD)."""
    import fa_e2_heads as H
    X = np.asarray(X, float) * (1.0 if direction == "I2B" else -1.0)
    return {**H.rule1(X, np.ones(X.shape[0], bool), C), "direction": direction,
            "effect": "ΔD" if direction == "I2B" else "−ΔD"}


def _lo(x):
    return (x or {}).get("ci95", [None, None])[0]


def _hi(x):
    return (x or {}).get("ci95", [None, None])[1]


def step0_label(top_share: float | None, G: dict, GA7: dict, R: dict) -> str:
    """Spec step 0, first match wins: 1 Not measurable, 2 No gap in either set-up, 3 Format, 4 Gap, 5 Unresolved."""
    in_band = lambda x: _lo(x) is not None and _lo(x) >= -BAND and _hi(x) <= BAND  # noqa: E731
    if top_share is None or top_share < MEASURABLE:
        return "Not measurable"
    if _lo(GA7) is not None and _lo(GA7) <= 0 and in_band(G):
        return "No gap in either set-up"
    if _lo(GA7) is not None and _lo(GA7) > 0 and in_band(G) and _lo(R) is not None and _lo(R) >= R_MIN:
        return "Format"
    if _lo(G) is not None and _lo(G) > 0:
        return "Gap"
    return "Unresolved"


def partA_label(step0: str, pass_i2b: bool, pass_b2i: bool, s_i2b: dict, s_b2i: dict) -> str:
    """Spec part A table. Under Unresolved the label comes from rule1 alone (shares not read), so "carry it" cannot be
    reached; other step 0 labels leave part A descriptive (Not measurable: not read)."""
    if step0 == "Gap":
        if pass_i2b and pass_b2i and (_lo(s_i2b) or -1e9) >= SHARE_CARRY and (_lo(s_b2i) or -1e9) >= SHARE_CARRY:
            return "The heads' weights carry it"
        return "The heads' weights contribute" if (pass_i2b or pass_b2i) else "Not in the heads' weights"
    if step0 == "Unresolved":
        return ("The heads' weights contribute" if (pass_i2b or pass_b2i) else "Not in the heads' weights") \
            + " (gap not resolved)"
    if step0 == "Not measurable":
        return f"not read (step 0: {step0})"
    return f"descriptive (step 0: {step0})"


WORDING_TEMPLATE = "<label> (share I→B x [lo, hi], B→I y [lo, hi])"   # Advisor's wording amendment (dev, pre-freeze)


def _fmt(v) -> str:
    return "n/a" if v is None else f"{v:.2g}"


def partA_text(label: str | None, s_i2b: dict, s_b2i: dict) -> str | None:
    """The part A label as printed: the spec's label unchanged, then both shares (displayed = clipped values, two
    significant figures) with their 95% intervals, in WORDING_TEMPLATE's fixed form; a share whose overshoot flag is
    set (CI lower > 1.2) is followed by ", overshoot" (GATE fix 2)."""
    if label is None:
        return None
    f = lambda s: (f"{_fmt(s.get('display'))} [{_fmt(s['display_ci95'][0])}, {_fmt(s['display_ci95'][1])}]"  # noqa: E731
                   + (", overshoot" if s.get("overshoot") else ""))
    return f"{label} (share I→B {f(s_i2b)}, B→I {f(s_b2i)})"


def lead_bar_sets(unit: str, n: int = N_BAR, seed: int = SEED_LEAD) -> list[list[int]]:
    """A lead's bar: n distinct sets of six layers drawn without replacement from the 30 layers outside its block,
    each by a fresh numpy default_rng(seed) stream (the same draws for an attention or an MLP lead of one block)."""
    if unit not in UNITS or unit == "embed_norm":
        raise ValueError(unit)
    _, a, b = unit.split("_")
    pool = [l for l in range(N_LAYERS) if not int(a) <= l <= int(b)]
    rng = np.random.default_rng(seed)
    out: list[list[int]] = []
    while len(out) < n:
        s = sorted(int(x) for x in rng.choice(pool, BLOCK, replace=False))
        if s not in out:
            out.append(s)
    return out


def part_b_leads(units: dict) -> list[dict]:
    """A lead: a unit other than embed_norm whose share CI lower >= 0.3 in both directions; at most two, by the
    larger mean of its two shares (ties: unit order)."""
    c = []
    for u, v in units.items():
        if u == "embed_norm":
            continue
        a, b = v["I2B"]["share"], v["B2I"]["share"]
        if (_lo(a) is not None and _lo(a) >= SHARE_LEAD) and (_lo(b) is not None and _lo(b) >= SHARE_LEAD):
            c.append(((a["est"] + b["est"]) / 2, UNITS.index(u), u))
    c.sort(key=lambda t: (-t[0], t[1]))
    return [{"unit": u, "kind": u.split("_")[0], "mean_share": m, "bar_sets": lead_bar_sets(u)} for m, _, u in c[:N_LEADS]]


def confirm_lead(s_i2b: dict, s_b2i: dict, r_i2b: dict, r_b2i: dict) -> bool:
    """Seed 63: share CI lower >= 0.3 both directions and rule1 against the 20 bar sets PASS both directions."""
    return bool((_lo(s_i2b) or -1e9) >= SHARE_LEAD and (_lo(s_b2i) or -1e9) >= SHARE_LEAD
                and r_i2b["verdict"] == "PASS" and r_b2i["verdict"] == "PASS")


def _load_arms(out: Path) -> tuple[dict, dict]:
    recs, metas = {}, {}
    d = Path(out) / "arms"
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        recs[p.stem] = {r["id"]: r for r in _jsonl(p)}
    for p in sorted(d.glob("*.meta.json")) if d.exists() else []:
        metas[p.name[:-len(".meta.json")]] = json.loads(p.read_text())
    return recs, metas


def machinery(out: Path, data: dict, cells: dict, arms: dict, metas: dict, arm_names: list[str]) -> dict:
    """Machinery checks 1–5 (spec): nothing is read unless every one passes."""
    rows = data["rows"]
    ids = [x["id"] for x in rows]
    mids = [x["id"] for x in mach_rows(data)]
    m = {}
    dev = Path(out) / "device.json"
    dv = json.loads(dev.read_text()) if dev.exists() else None
    m["1_device"] = {"pass": bool(dv and dv.get("pass")),
                     **({k: dv.get(k) for k in ("I_D_max_abs", "I_dla_L33h10_max_abs", "B_D_max_abs", "beside",
                                                 "top_token", "n_rows", "tol")} if dv else {"note": "no device.json"})}
    full, ok = {}, True
    for d, (h, dn) in DIRS.items():
        w_list = f"full_{d}" in arm_names
        nm, want = (f"full_{d}", ids) if w_list else (f"M_full_{d}", mids)     # S63: the 2 machinery rows
        a = arms.get(nm, {})
        diffs = [abs(a[i]["D"] - cells[(dn, "chat")][i]["D"]) for i in want if i in a and i in cells[(dn, "chat")]]
        full[d] = {"n": len(diffs), "max_abs": max(diffs) if diffs else None, **({} if w_list else {"arm": nm})}
        ok = ok and len(diffs) == len(want) and bool(diffs) and max(diffs) <= TOL_FULL
    m["2_full_swap_reproduces_donor"] = {"tol": TOL_FULL, **full, "pass": ok}
    selfz = {}
    for nm in [n for n in arm_names if n.startswith("M_self_")]:
        k = nm[-1]
        a = arms.get(nm, {})
        diffs = [a[i]["D"] - cells[(k, "chat")][i]["D"] for i in mids if i in a]
        selfz[nm] = {"n": len(diffs), "max_abs": max(map(abs, diffs)) if diffs else None}
    m["2_self_swap_zero"] = {**selfz, "pass": bool(selfz) and all(v["n"] == len(mids) and v["max_abs"] == 0.0
                                                                  for v in selfz.values())}
    bad = [n for n in arm_names if not (metas.get(n, {}).get("complete") and metas[n].get("checksum_ok"))]
    m["2_restore_checksums"] = {"n_arms": len(arm_names), "n_bad_or_missing": len(bad), "bad": bad[:5], "pass": not bad}
    a, b = arms.get("M_slice_L33_I2B", {}), arms.get("M_layer_L33_I2B", {})
    sd = [abs(a[i]["D"] - b[i]["D"]) for i in mids if i in a and i in b]
    m["3_slicing"] = {"tol": TOL_SLICE, "n": len(sd), "max_abs": max(sd) if sd else None,
                      "pass": len(sd) == len(mids) and bool(sd) and max(sd) <= TOL_SLICE}
    allrecs = [r for c in cells.values() for r in c.values()] + [r for v in arms.values() for r in v.values()]
    m["4_identical_ids"] = {**check_ids(allrecs, rows), "pass": check_ids(allrecs, rows)["ok"] and bool(allrecs)}
    c = data["counts"]
    m["5_excluded_counted"] = {"answerable": c["answerable"], "usable": c["usable"], "excluded": c["excluded"],
                               "reasons": sorted({e["why"] for e in data["excluded"]}),
                               "pass": c["answerable"] == c["usable"] + c["excluded"] == len(rows) + len(data["excluded"])}
    m["pass"] = all(v["pass"] for k, v in m.items() if k != "pass")
    return m


def _col(rec: dict, ids: list[str], f: str = "D") -> np.ndarray:
    return np.array([rec[i][f] for i in ids], float)


def _step0_block(cells: dict, ids: list[str], bases: list[str]) -> dict:
    C = boot_matrix(bases)
    DI, DB, DBp = _col(cells[("I", "chat")], ids), _col(cells[("B", "chat")], ids), _col(cells[("B", "plain")], ids)
    G, GA7 = DI - DB, DI - DBp
    R = boot_ratio(_col(cells[("B", "chat")], ids, "P"), _col(cells[("I", "chat")], ids, "P"), C)
    san = {f"{k}_{m}": {"top_gold_or_unknown": float(np.mean([cells[(k, m)][i]["top_ok"] for i in ids])),
                        "p_gold_plus_unknown": float(np.mean([cells[(k, m)][i]["p_gold_unknown"] for i in ids])),
                        "abstain_cont": float(np.mean([cells[(k, m)][i]["abst"] for i in ids])) if all(
                            "abst" in cells[(k, m)][i] for i in ids) else None}
           for k in ("I", "B") for m in MODES}
    out = {"n": len(ids), "n_bases": len(set(bases)), "G": boot_mean(G, C), "G_A7": boot_mean(GA7, C), "R": R,
           "D": {f"{k}_{m}": boot_mean(_col(cells[(k, m)], ids), C) for k in ("I", "B") for m in MODES},
           "P": {f"{k}_{m}": boot_mean(_col(cells[(k, m)], ids, "P"), C) for k in ("I", "B") for m in MODES},
           "base_sanity": san}
    out["label"] = step0_label(san["B_chat"]["top_gold_or_unknown"], out["G"], out["G_A7"], R)
    return out


def _dD(arms: dict, cells: dict, name: str, host: str, ids: list[str]) -> np.ndarray:
    a = arms[name]
    return np.array([a[i]["D"] - cells[(host, "chat")][i]["D"] for i in ids], float)


def _set_block(arms, cells, ids, C, G, tag: str, rnd_tag: str | None, extra: bool = True) -> dict:
    out = {}
    for d, (h, _) in DIRS.items():
        dd = _dD(arms, cells, f"A_{tag}_{d}", h, ids)
        b = {"dD": boot_mean(dd, C), "share": share(dd, G, C, d)}
        if rnd_tag:
            X = np.column_stack([dd] + [_dD(arms, cells, f"A_{rnd_tag}{j:02d}_{d}", h, ids) for j in range(N_BAR)])
            b["rule1"] = rule1_dir(X, C, d)
        if extra:
            a = arms[f"A_{tag}_{d}"]
            b["dla_in_host"] = {hn: {"arm": float(np.mean([a[i][f"dla_{hn}"] for i in ids])),
                                     "host_unswapped": float(np.mean([cells[(h, "chat")][i][f"dla_{hn}"] for i in ids])),
                                     "donor_unswapped": float(np.mean([cells[(DIRS[d][1], "chat")][i][f"dla_{hn}"]
                                                                       for i in ids]))}
                                for hn in ("L33h10", "L28h2", "L32h2")}
            if all("abst" in a[i] for i in ids):
                b["abstain_cont"] = float(np.mean([a[i]["abst"] for i in ids]))
        out[d] = b
    return out


SEALED = "report_sealed.json"


def _seal(out: Path, rep: dict, write: bool) -> dict:
    """S63 with failed machinery: every verdict-bearing field (labels, label texts, verdicts, shares, *_if_read,
    *_if_gap, part A / B blocks, step 0 numbers, claims) goes to report_sealed.json; report.json keeps the machinery
    block, the counts and 'machinery failed: not read' (Advisor's GATE fix 1)."""
    keep = ("split", "machinery", "settled", "missing", "read", "counts", "populations_n")
    pub = {k: rep[k] for k in keep if k in rep}
    pub["status"] = "machinery failed: not read"
    pub["step0"] = {"status": "machinery failed: not read"}
    blob = json.dumps(rep, indent=1, default=float) + "\n"
    pub["sealed"] = {"file": SEALED, "sha256": hashlib.sha256(blob.encode()).hexdigest(),
                     "note": "verdicts sealed because the machinery checks failed; the file is opened only on the "
                             "user's decision"}
    if write:
        (Path(out) / SEALED).write_text(blob)
        (Path(out) / "report.json").write_text(json.dumps(pub, indent=1, default=float) + "\n")
    return pub


def readout(out: Path | None = None, data: dict | None = None, split: str = "W", leads: list | None = None,
            write: bool = True) -> dict:
    """Machinery 1–5, step 0 (primary DE; every population beside), part A (found pair vs its 20 random pairs, both
    directions; agent pair and KV arm beside), part B (13 units: ΔD, shares, additivity, leads on W; on seed 63 the
    named leads against their bars). Cluster bootstrap by base key, B 2000, seed 6901, per population."""
    out = Path(out or OUT)
    data = data or get_rows(out)
    rows = data["rows"]
    pops = data.get("populations") or populations(rows)
    cells: dict = {(k, m): {} for k in ("I", "B") for m in MODES}
    for r in _jsonl(out / "base.jsonl"):
        cells[(r["model"], r["mode"])][r["id"]] = r
    arms, metas = _load_arms(out)
    names = [a["name"] for a in arm_list(split, leads)]
    mc = machinery(out, data, cells, arms, metas, names)
    base_bad = [i for i in (x["id"] for x in rows) if any(i not in cells[c] for c in cells)]
    main = [n for n in names if not n.startswith("M_")]
    arm_bad = [n for n in main if len(arms.get(n, {})) != len(rows)]
    settled = not base_bad and not arm_bad
    rep = {"split": split, "machinery": mc, "settled": settled, "missing": {"base_rows": base_bad[:5],
           "n_base_rows": len(base_bad), "arms": arm_bad[:5], "n_arms": len(arm_bad)}, "read": False,
           "counts": data["counts"], "populations_n": {k: len(v) for k, v in pops.items()}}
    if not settled:
        rep["step0"] = {"label_note": "NOT SETTLED: missing base cells or arm rows; not read"}
        if write:
            (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        return rep
    by = {x["id"]: x for x in rows}
    s0 = {p: _step0_block(cells, ids, [by[i]["base"] for i in ids]) if ids else {"n": 0} for p, ids in pops.items()}
    label = s0[PRIMARY]["label"]
    rep["read"] = bool(mc["pass"])
    rep["step0"] = {"primary": PRIMARY, "label": label if rep["read"] else None, "label_if_read": label,
                    "label_note": "read" if rep["read"] else "machinery failed: not read", "by_population": s0}
    ids = pops[PRIMARY]
    C = boot_matrix([by[i]["base"] for i in ids])
    G = _col(cells[("I", "chat")], ids) - _col(cells[("B", "chat")], ids)
    A = {"found": _set_block(arms, cells, ids, C, G, "found", "rnd")}
    if split == "W":
        A["agent"] = _set_block(arms, cells, ids, C, G, "agent", "agrnd")
        A["kv"] = {**_set_block(arms, cells, ids, C, G, "kv", None), "label": "descriptive (moves 16 heads' K/V)"}
    f = A["found"]
    A["label_if_read"] = partA_label(label, f["I2B"]["rule1"]["verdict"] == "PASS", f["B2I"]["rule1"]["verdict"] == "PASS",
                                     f["I2B"]["share"], f["B2I"]["share"])
    A["label"] = A["label_if_read"] if rep["read"] else None
    A["label_text_if_read"] = partA_text(A["label_if_read"], f["I2B"]["share"], f["B2I"]["share"])
    A["label_text"] = A["label_text_if_read"] if rep["read"] else None
    A["wording_template"] = WORDING_TEMPLATE
    A["beside_populations"] = {p: {d: boot_mean(_dD(arms, cells, f"A_found_{d}", DIRS[d][0], q),
                                                boot_matrix([by[i]["base"] for i in q])) for d in DIRS}
                               for p, q in pops.items() if q and p != PRIMARY}
    rep["partA"] = A
    if split == "W":
        units = {}
        for u in UNITS:
            units[u] = {}
            for d, (h, _) in DIRS.items():
                dd = _dD(arms, cells, f"B_{u}_{d}", h, ids)
                a = arms[f"B_{u}_{d}"]
                units[u][d] = {"dD": boot_mean(dd, C), "share": share(dd, G, C, d),
                               "abstain_cont": float(np.mean([a[i]["abst"] for i in ids]))
                               if all("abst" in a[i] for i in ids) else None}
        add = {}
        for d, (h, _) in DIRS.items():
            s = float(sum(units[u][d]["dD"]["est"] for u in UNITS))
            fu = float(_dD(arms, cells, f"full_{d}", h, ids).mean())
            add[d] = {"sum_unit_dD": s, "full_dD": fu, "ratio": s / fu if fu else None}
        rd = rep["read"] and label == "Gap"
        rep["partB"] = {"units": units, "additivity": {**add, "label": "descriptive (not a decomposition)"},
                        "leads": part_b_leads(units) if rd else [],
                        "leads_if_gap": part_b_leads(units),
                        "leads_note": "named in the freeze (W, descriptive)" if rd else
                        f"not read (step 0: {label}, machinery pass {mc['pass']})"}
    else:
        conf = []
        for ld in leads or []:
            u = ld["unit"]
            b = {}
            for d, (h, _) in DIRS.items():
                dd = _dD(arms, cells, f"L_{u}_{d}", h, ids)
                X = np.column_stack([dd] + [_dD(arms, cells, f"L_{u}_bar{j:02d}_{d}", h, ids) for j in range(N_BAR)])
                b[d] = {"dD": boot_mean(dd, C), "share": share(dd, G, C, d), "rule1": rule1_dir(X, C, d)}
            ok = confirm_lead(b["I2B"]["share"], b["B2I"]["share"], b["I2B"]["rule1"], b["B2I"]["rule1"])
            conf.append({"unit": u, **b, "confirmed": bool(ok and rep["read"] and label == "Gap")})
        rep["partB"] = {"leads": conf, "note": "the freeze's LEADS" + ("" if conf else " = []: no part B arm run")}
        rep["claims"] = {"from": f"{split} only (W labels are dev)", "step0": rep["step0"]["label"],
                         "partA": A["label_text"], "leads_confirmed": [c["unit"] for c in conf if c["confirmed"]]}
    if split == S63 and not mc["pass"]:
        return _seal(out, rep, write)
    if write:
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    return rep


# ---------------------------------------------------------------------------------------------- Task 6: the freeze

S63 = "S63"                                           # the stage name (outputs runs/fa_e13/S63 even on fallback 68)
FREEZE = ROOT / "runs/fa_e13/freeze.json"
HELDOUT = ROOT / "runs/fa_e13/heldout63.json"         # split metadata written by build63 (committed; the rows are not)
SPEC = ROOT / "docs/superpowers/specs/2026-12-01-fa-e13-qwen-transplant-design.md"
PLAN = ROOT / "research/plans/2026-12-01-fa-e13-qwen-transplant.md"
W_DIR = ROOT / "runs/fa_e13/W"
STUB_TIMING = ROOT / "runs/fa_e13/stub_L40S/timing_stub.json"
WEIGHTS_MANIFEST = ROOT / "runs/fa_e13/weights_manifest.json"
MODAL_RUNNER = ROOT / "scripts/fa_e13_modal.py"
CASE_DIR = ROOT / "runs/fa_e1"                        # fa_e1_cases.OUT: rows<seed>.jsonl + rows<seed>.sha256.json
SEEDS_HO = (63, 68)                                   # 63 (FA-Q1's seed since E11); guard failure -> 68, once
PRIOR_BASE, PRIOR_IF_PRESENT = (56, 57, 58, 59, 60, 62, 64, 65, 66), (61, 67)   # E12's rule, 66 added
LEADS: list = []                                      # W: no part B lead
LEADS_NOTE = "none cleared CI lower ≥ 0.3 in I→B"
CODE_FILES = ("scripts/fa_e13_transplant.py", "scripts/fa_e13_modal.py", "tests/test_fa_e13_transplant.py",
              "scripts/fa_e1.py", "scripts/fa_e1_cases.py", "scripts/fa_e2_heads.py", "scripts/fa_e9.py",
              "scripts/fa_e9_a5.py", "scripts/fa_e9_report.py", "scripts/fa_e9_mechrun.py", "scripts/fa_e9_prompts.py",
              "scripts/exp51_common.py", "scripts/exp51_engine.py", "scripts/exp53_cases.py", "scripts/fa_screen.py",
              "memctl/analysis/grade51.py", "memctl/analysis/jacobian.py", "memctl/analysis/families.py",
              "tests/conftest.py", "pyproject.toml")
W_FILES = ("rows.json", "base.jsonl", "device.json", "report.json", "status.json", "bundle.json", "model_tests.out",
           "run.out", "env.txt", "gpu.txt")

RULINGS = {
    "KV_ARM_MOVES_QO_PLUS_KV": "the KV arm moves the found pair's q/o slices plus their two KV groups (k_proj, v_proj "
                               "weights and biases), both directions, no continuation (W only; descriptive)",
    "UNRESOLVED_PARTA_RULE1_ONLY": "under step 0 = Unresolved, part A's label comes from rule1 alone: 'The heads' "
                                   "weights contribute (gap not resolved)' if PASS in >= 1 direction, else 'Not in the "
                                   "heads' weights (gap not resolved)'; 'carry it' needs the shares and is not reached",
    "LEADS_ONLY_ON_GAP_AND_MACHINERY": "part B leads are named only when step 0 = Gap and machinery 1-5 pass "
                                       "(leads_if_gap always reported beside)",
    "LEAD_BAR_RNG_FRESH_6902_PER_LEAD": "each lead's 20 bar sets come from a fresh numpy default_rng(6902): distinct "
                                        "sorted six-layer sets from the 30 layers outside the lead's block",
    "CONT_STOP_IDS_INSTRUCT": "every 16-token continuation (both checkpoints, every arm) stops on {151643 "
                              "<|endoftext|>, 151645 <|im_end|>} (both Qwen end tokens; a superset of the instruct "
                              "engine's {151645}) or E2's newline rule; seed 63's generation uses the engine's own "
                              "set (GEN_STOP_IDS)",
    "USE_CACHE_TRUE_ALL_FORWARDS": "every forward and the residual capture run with use_cache=True: one mask / "
                                   "attention path, so self-swaps give ΔD = 0 exactly",
    "MACHINERY_ROWS_FIRST_2_DE": "machinery checks 2 (self swap; on S63 also the full swap) and 3 run on the first two "
                                 "DE rows by case id",
    "S63_FULL_SWAP_ON_MACHINERY_ROWS": "S63 runs the full swap (check 2) on the two machinery rows only (M_full_*), "
                                       "since the units are not run on S63",
    "PARTA_TEXT_DISPLAY_2SIG": "the wording template prints the displayed (clipped to [-1, 2]) shares and CIs at two "
                               "significant figures; the label is the spec's, unchanged; a share with the overshoot "
                               "flag is followed by ', overshoot' (Advisor's GATE fix 2)",
    "S63_SEALED_ON_MACHINERY_FAIL": "S63: when machinery 1-5 do not all pass, report.json carries only the machinery "
                                    "block, the counts and 'machinery failed: not read'; every label, verdict, share "
                                    "and *_if_read / *_if_gap value goes to report_sealed.json, opened only on the "
                                    "user's decision (Advisor's GATE fix 1)",
    "S63_FALLBACK_STAGE_NAME": "on the fallback seed 68 the outputs still live under runs/fa_e13/S63; heldout63.json "
                               "names the seed",
}


def _deviations() -> dict:
    return {"TOP_TOKEN_CHECK_VS_LAPTOP_REF": {
        "note": "A7 saved no top tokens; machinery check 1 compares D and L33h10 DLA with A7 (tol 1e-2) and the top "
                "token with our laptop CPU reference run on the same 99 rows",
        "ref": str(DEVICE_REF.relative_to(ROOT)), "ref_sha256": sha_file(DEVICE_REF)}}


def constants() -> dict:
    return {"KEYS": KEYS, "N_LAYERS": N_LAYERS, "N_HEADS": N_HEADS, "N_KV": N_KV, "HEAD_DIM": HEAD_DIM,
            "UNK": UNK, "U_IDS": U_IDS, "STOP_IDS": list(STOP_IDS), "GEN_STOP_IDS": list(GEN_STOP_IDS), "MAX_NEW": MAX_NEW,
            "FOUND": [list(h) for h in FOUND], "AGENT": [list(h) for h in AGENT],
            "DLA_HEADS": {k: list(v) for k, v in DLA_HEADS.items()}, "REUSE_LAYER": REUSE_LAYER, "BLOCK": BLOCK,
            "UNITS": UNITS, "TOL_DEVICE": TOL_DEVICE, "TOL_FULL": TOL_FULL, "TOL_SLICE": TOL_SLICE,
            "B_BOOT": B_BOOT, "SEED_BOOT": SEED_BOOT, "SEED_LEAD": SEED_LEAD, "BAND": BAND, "R_MIN": R_MIN,
            "MEASURABLE": MEASURABLE, "SHARE_CARRY": SHARE_CARRY, "SHARE_LEAD": SHARE_LEAD, "OVERSHOOT": OVERSHOOT,
            "CLIP": list(CLIP), "N_BAR": N_BAR, "N_LEADS": N_LEADS, "PRIMARY": PRIMARY, "MODES": list(MODES),
            "SEEDS_HO": list(SEEDS_HO), "PRIOR_BASE": list(PRIOR_BASE), "PRIOR_IF_PRESENT": list(PRIOR_IF_PRESENT)}


RULES = {
    "outcome": "D = logit(9788) − logit(gold first token) at P_ans (chat ids, instruct tokenizer, identical for both "
               "checkpoints); P = DLA of L33h10 + L28h2 along W_U[9788] − W_U[gold] (final-norm scale at P_ans)",
    "gaps": "G = D(instruct, chat) − D(base, chat); G_A7 = D(instruct, chat) − D(base, plain); R = mean P(base, chat) "
            "/ mean P(instruct, chat)",
    "bootstrap": "cluster bootstrap by base key, B 2000, seed 6901 (fa_e9_report._Boot); one draw matrix per "
                 "population; 95% CI = 2.5 / 97.5 quantiles",
    "step0": "first match wins on the primary DE rows: 1 Not measurable (base chat top token gold or in the unknown "
             "set on < 50% of rows); 2 No gap in either set-up (G_A7 CI lower <= 0 and G CI inside [-1, +1]); "
             "3 Format (G_A7 CI lower > 0, G CI inside [-1, +1], R CI lower >= 0.75); 4 Gap (G CI lower > 0); "
             "5 Unresolved",
    "rule1": "fa_e2_heads.rule1 on per-row ΔD (I→B) or −ΔD (B→I), the found pair vs its 20 frozen random pairs: mean "
             "beats all 20 and their per-draw 95th percentile in >= 95% of draws",
    "shares": "s(I→B) = mean ΔD / mean G, s(B→I) = −mean ΔD / mean G per draw; rules on unclipped draws; displayed "
              "clipped to [-1, 2]; overshoot = CI lower > 1.2",
    "partA": "Gap: carry it = rule1 PASS both and both share CI lowers >= 0.5; contribute = PASS in >= 1 direction; "
             "Not in the heads' weights = FAIL both. Unresolved: rule1 alone + '(gap not resolved)'. Not measurable: "
             "not read; other step 0 labels: descriptive",
    "leads": "W: a unit other than embed_norm with share CI lower >= 0.3 both directions, at most two by mean share. "
             "Seed 63: confirmed if share CI lower >= 0.3 both directions and rule1 PASS both directions against its "
             "20 bar sets (fresh rng 6902)",
    "machinery": "1 device (A7 rows, tol 1e-2, top token vs the laptop reference); 2 full swap reproduces the donor "
                 "(<= 1e-3), self swaps ΔD = 0 exactly, every arm restores the host (checksums); 3 slicing = layer "
                 "attention (<= 1e-4); 4 identical ids; 5 excluded rows counted. Nothing is read unless all pass",
    "claims": "claims come from seed 63 only; W labels are dev",
}


def gen_settings() -> dict:
    """Seed 63's generation = E9's P1 generation (fa_e9.run -> fa_e1.run_free, tc None), pinned."""
    import fa_e1 as E1
    reg = E1.REGISTRY["qwen3b"]
    return {"source": "fa_e9.run: fa_e1.run_free(e, 'qwen3b', 'P1', rows, root, layout, None)",
            "model": "qwen3b", "model_id": reg["cfg"].model_id, "revision": reg["revision"], "arm": "P1",
            "rows": "the split's answerable rows (set == 'ANS'), sorted by case id",
            "prompt": "fa_e9_prompts.prompt(case_row, 'task', 'P1') (as fa_e9.rows)",
            "render": "fa_e1.chat_ids(tok, 'qwen3b', prompt, 'P1') = qwen_wrap (instruct chat template, pinned clock)",
            "chat_path": E1.chat_path("qwen3b", "P1"), "max_new_tokens": E1.MAXNEW,
            "decoding": "greedy (argmax; Engine51.generate_batched mode 'total')", "temperature": None,
            "stop_rule": "last_marker_answer_line (exp51_engine._answer_line_done) or a stop id",
            "stop_ids": list(GEN_STOP_IDS), "dtype": "float32, TF32 off (fa_e1.engine)",
            "batching": "consecutive chunks of `layout` rows, left padding + attention mask + explicit position ids; "
                        "layout = fa_e1.layout_from_len('qwen3b', longest chat prompt of the split) (A40 budget "
                        "40e9 B), computed by build63 and stored in heldout63.json; E1's OOM rule halves it",
            "p_ans": "exp51_common.designated: the last 'Answer:' marker's ':' (as W)",
            "W_reference": "runs/fa_e9/gen/W/qwen3b/P1 (layout 64, A40, the same code path)"}


def modal_pins(path: Path = MODAL_RUNNER) -> dict:
    """The image pins, read from the runner's source (not imported: it needs modal)."""
    import ast
    src = Path(path).read_text()
    pip = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(src))
               if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "PIP" for t in n.targets))
    py = re.search(r'debian_slim\(python_version="([^"]+)"\)', src).group(1)
    tm = re.search(r'pip_install\("(torch==[^"]+)", index_url="([^"]+)"\)', src)
    gpu = re.search(r'gpu="([^"]+)"', src).group(1)
    return {"python": py, "torch": tm.group(1), "torch_index": tm.group(2), "pip": pip, "default_gpu": gpu,
            "runner_sha256": sha_file(path)}


def _manifest(d: Path, pattern: str = "*") -> dict:
    files = {p.name: sha_file(p) for p in sorted(Path(d).glob(pattern)) if p.is_file()}
    return {"n": len(files), "sha256": hashlib.sha256("".join(f"{h}  {n}\n" for n, h in files.items()).encode())
            .hexdigest()}


def w_outputs() -> dict:
    out = {f: sha_file(W_DIR / f) for f in W_FILES if (W_DIR / f).exists()}
    out["arms/"] = _manifest(W_DIR / "arms")
    return out


def _rel(p: Path) -> str:
    return str(Path(p).relative_to(ROOT))


def s63_arm_names() -> list[str]:
    return [a["name"] for a in arm_list(S63, LEADS)]


def make_freeze() -> dict:
    """runs/fa_e13/freeze.json: everything seed 63 runs and reads under, fixed after W and before any seed-63 output."""
    import fa_e1 as E1
    import memctl.analysis.families as F
    rep = json.loads((W_DIR / "report.json").read_text())
    if not (rep["read"] and rep["settled"]):
        raise SystemExit("W report is not read / settled")
    if rep["partB"]["leads"] != LEADS:
        raise SystemExit(f"W leads {rep['partB']['leads']} differ from LEADS {LEADS}")
    lo_i2b = max(v["I2B"]["share"]["ci95"][0] for u, v in rep["partB"]["units"].items() if u != "embed_norm")
    assert lo_i2b < SHARE_LEAD, lo_i2b                                         # LEADS_NOTE holds
    sid = sorted(F.stop_ids(tok_instruct(), E1.REGISTRY["qwen3b"]["cfg"]))
    assert sid == sorted(GEN_STOP_IDS), sid                                    # the instruct engine's stop set
    data = get_rows(W_DIR)
    S = e2_sets()
    tim = json.loads(STUB_TIMING.read_text())
    return {
        "experiment": "E13: Qwen 2.5 3B base <-> instruct transplant on identical text; freeze for seed 63",
        "spec": {"path": _rel(SPEC), "sha256": sha_file(SPEC)}, "plan": {"path": _rel(PLAN), "sha256": sha_file(PLAN)},
        "code": {f: sha_file(ROOT / f) for f in CODE_FILES},
        "rows_W": {"path": "runs/fa_e13/W/rows.json", "sha256": sha_file(W_DIR / "rows.json"),
                   "counts": data["counts"], "excluded": data["excluded"],
                   "populations_n": {k: len(v) for k, v in data["populations"].items()},
                   "populations_sha256": hashlib.sha256(json.dumps(data["populations"], sort_keys=True).encode())
                   .hexdigest(), "tokenizer": data["tokenizer"]},
        "W_outputs": w_outputs(),
        "W_result_dev": {"step0": rep["step0"]["label"], "partA": rep["partA"]["label"],
                         "partA_text": rep["partA"]["label_text"], "leads": rep["partB"]["leads"]},
        "constants": constants(), "rules": RULES, "wording_template": WORDING_TEMPLATE,
        "random_pairs": {"e2_freeze": _rel(E2_FREEZE), "sha256": S["sha256"], "found": [list(h) for h in S["found"]],
                         "random": [[list(h) for h in s] for s in S["random"]]},
        "rulings": RULINGS, "deviations": _deviations(),
        "leads": LEADS, "leads_note": LEADS_NOTE,
        "s63_arms": s63_arm_names(),
        "s63_arms_note": "step 0 cells (base: 4 per row) + part A found pair and its 20 random pairs, both directions; "
                         "no lead bars; agent pair, KV arm and units not run; machinery arms on 2 rows",
        "generation": gen_settings(),
        "seed": {"seed": SEEDS_HO[0], "fallback": SEEDS_HO[1], "fallback_rule": "fa_e1_cases guard failure -> 68 once; "
                 "failure on 68 stops", "prior_base": list(PRIOR_BASE), "prior_if_present": list(PRIOR_IF_PRESENT),
                 "prior_now": prior_seeds()},
        "timing": {"stub_L40S": {"path": _rel(STUB_TIMING), "sha256": sha_file(STUB_TIMING),
                                 "estimate_W_total_s": tim["estimate_W"]["total_s"]},
                   "W_status": json.loads((W_DIR / "status.json").read_text())},
        "modal_image": modal_pins(),
        "weights_manifest": {"path": _rel(WEIGHTS_MANIFEST), "sha256": sha_file(WEIGHTS_MANIFEST)},
        "revisions": {k: E1.REGISTRY[v]["revision"] for k, v in KEYS.items()},
    }


def require_committed(path: Path) -> None:
    import subprocess
    try:
        rel = _rel(Path(path).resolve())
    except ValueError:
        raise SystemExit(f"{path} is not committed (outside the repository)") from None
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"{rel} is not committed (it is committed only after the Advisor's GATE)")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
        raise SystemExit(f"{rel} differs from its committed version")


def in_git() -> bool:
    return (ROOT / ".git").exists()


def check_freeze(path: Path = FREEZE, committed: bool | None = None) -> tuple[dict, str]:
    """Refuse unless the freeze binds the current state: present; committed and clean (in a git checkout; in the
    Modal bundle, which is `git archive HEAD`, the runner has already refused an uncommitted freeze); code, spec, plan,
    W rows and outputs, E2 pairs, constants, rules, rulings, deviations, leads, the S63 arm list, the generation
    settings, the image pins and the weight manifest all as frozen."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"no {path}: the freeze comes first")
    if committed if committed is not None else in_git():
        require_committed(path)
    fz = json.loads(path.read_text())
    bad = []
    now = {f: sha_file(ROOT / f) for f in CODE_FILES}
    bad += [f"code {f}" for f in CODE_FILES if fz["code"].get(f) != now[f]]
    for k, p in (("spec", SPEC), ("plan", PLAN)):
        bad += [k] if fz[k]["sha256"] != sha_file(p) else []
    bad += ["rows_W"] if fz["rows_W"]["sha256"] != sha_file(W_DIR / "rows.json") else []
    wo = w_outputs()
    bad += [f"W {k}" for k in fz["W_outputs"] if fz["W_outputs"][k] != wo.get(k)]
    bad += ["random_pairs"] if fz["random_pairs"]["sha256"] != sha_file(E2_FREEZE) else []
    for k, v in (("constants", constants()), ("rules", RULES), ("rulings", RULINGS), ("deviations", _deviations()),
                 ("leads", LEADS), ("wording_template", WORDING_TEMPLATE), ("s63_arms", s63_arm_names()),
                 ("generation", gen_settings()), ("modal_image", modal_pins())):
        if json.loads(json.dumps(v)) != fz.get(k):
            bad.append(k)
    bad += ["weights_manifest"] if fz["weights_manifest"]["sha256"] != sha_file(WEIGHTS_MANIFEST) else []
    if bad:
        raise SystemExit(f"state differs from the E13 freeze: {bad[:8]}")
    return fz, sha_file(path)


# ---------------------------------------------------------------------------------------------- Task 7: seed 63

def prior_seeds() -> list[int]:
    return sorted(set(PRIOR_BASE) | {s for s in PRIOR_IF_PRESENT if (CASE_DIR / f"rows{s}.jsonl").exists()})


def build63(committed: bool = True) -> dict:
    """Seed 63, only under the committed freeze: fa_e1_cases.build_heldout(63) against the prior held-out sets (E12's
    rule; 61 / 67 only if present); guard failure -> 68 once, failure on 68 stops. Never rebuilt. Writes
    runs/fa_e1/rows<seed>.jsonl (+ .sha256.json; not committed) and runs/fa_e13/heldout63.json (split metadata:
    counts, shas, disjointness from W, the generation layout)."""
    import fa_e1 as E1
    import fa_e1_cases as EC
    import fa_e9 as E9
    import fa_e9_prompts as PR
    from collections import Counter
    _, fsha = check_freeze(committed=committed)
    if HELDOUT.exists():
        raise SystemExit(f"{_rel(HELDOUT)} exists; seed 63 is built once")
    for s in SEEDS_HO:
        if (CASE_DIR / f"rows{s}.jsonl").exists():
            raise SystemExit(f"rows{s}.jsonl exists; never rebuilt")
    for s in prior_seeds():
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
    prior = [EC.read_split(s) for s in prior_seeds()]
    note = None
    for seed in SEEDS_HO:
        EC.SPLIT_NAME.setdefault(seed, f"S{seed}")
        info: dict = {}
        try:
            cs, dropped = EC.build_heldout(seed, prior, info)
        except RuntimeError as ex:
            if seed == SEEDS_HO[-1]:
                raise SystemExit(f"seed {seed} guard failed too ({ex}); stop and tell the Advisor") from None
            note = f"seed {seed} guard failed ({ex}); seed {SEEDS_HO[-1]} built instead, once"
            continue
        rsha = EC.write_split(seed, cs, dropped, info, tuple(f"rows{x}" for x in prior_seeds()))
        break
    w_case = {r["prompt_sha256"] for r in E9.task_rows("W")}
    w_p1 = {r["prompt"] for r in E9.rows("task", "W", "P1")}
    rows = [{**r, "prompt": PR.prompt(r, "task", "P1")} for r in cs if r["set"] == "ANS"]
    dis = {"shared_W_cases": sum(c["prompt_sha256"] in w_case for c in cs),
           "shared_W_P1_prompts": sum(r["prompt"] in w_p1 for r in rows)}
    if any(dis.values()):
        raise SystemExit(f"seed {seed} shares prompts with W: {dis}")
    tok = tok_instruct()
    mx = max(len(E1.chat_ids(tok, "qwen3b", r["prompt"], "P1")) for r in rows)
    res = {"seed": seed, "split": EC.SPLIT_NAME[seed], "rows_file": f"runs/fa_e1/rows{seed}.jsonl",
           "rows_sha256": rsha, "freeze_sha256": fsha, "n": len(cs), "n_answerable": len(rows),
           "counts_by_set": dict(Counter(c["set"] for c in cs)),
           "counts_task_set": dict(sorted(Counter(f"{c['task']}|{c['set']}" for c in cs).items())),
           "prior_seeds": prior_seeds(), "fallback_note": note, "disjoint": dis,
           "layout": E1.layout_from_len("qwen3b", mx), "max_chat_len": mx}
    HELDOUT.parent.mkdir(parents=True, exist_ok=True)
    HELDOUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


def heldout() -> dict:
    """heldout63.json, bound to the current freeze, with its rows file's sha checked (no fa_e1_cases import: the GPU
    bundle carries the rows file as data)."""
    if not HELDOUT.exists():
        raise SystemExit(f"no {_rel(HELDOUT)}: build63 (under the committed freeze) comes first")
    if in_git():
        require_committed(HELDOUT)
    ho = json.loads(HELDOUT.read_text())
    if ho["freeze_sha256"] != sha_file(FREEZE):
        raise SystemExit("heldout63.json was built under another freeze")
    if sha_file(ROOT / ho["rows_file"]) != ho["rows_sha256"]:
        raise SystemExit(f"{ho['rows_file']} differs from heldout63.json")
    return ho


def s63_rows(ho: dict | None = None) -> list[dict]:
    """The split's answerable rows with the P1 prompt (fa_e9.rows' form), sorted by case id."""
    import fa_e9_prompts as PR
    ho = ho or heldout()
    cs = _jsonl(ROOT / ho["rows_file"])
    out = [{**r, "src_prompt": r["prompt"], "prompt": PR.prompt(r, "task", "P1"), "variant": "P1"}
           for r in cs if r["set"] == "ANS"]
    assert len(out) == ho["n_answerable"], (len(out), ho["n_answerable"])
    return sorted(out, key=lambda r: r["case_id"])


def gen_root(out: Path | None = None) -> Path:
    return Path(out or ROOT / "runs/fa_e13" / S63) / "gen"


def gen_manifest_path(out: Path | None = None) -> Path:
    return Path(out or ROOT / "runs/fa_e13" / S63) / "gen63.sha256.json"


def _gen_files(rows: list[dict], out: Path | None) -> dict:
    import fa_e1 as E1
    return {r["case_id"]: E1.b0_path(gen_root(out), "qwen3b", "P1", r["split"], r["case_id"]) for r in rows}


def gen63(e, rows: list[dict], out: Path | None, layout: int, deadline: float | None = None) -> dict:
    """The instruct model's P1 replies on the split's answerable rows with the pinned settings (fa_e1.run_free, as
    E9). Resumable. When every row has a reply, writes gen63.sha256.json (per-file shas, their combined sha, the
    settings); an existing manifest is never rewritten with other content."""
    import fa_e1 as E1
    if e.key != "qwen3b":
        raise SystemExit("gen63 runs the instruct model only")
    try:
        n = E1.run_free(e, "qwen3b", "P1", rows, gen_root(out), layout, None, deadline=deadline)
    except E1.Deadline:
        n = None
    files = _gen_files(rows, out)
    have = {c: p for c, p in files.items() if p.exists()}
    res = {"generated_this_pass": n, "n_rows": len(rows), "n_have": len(have)}
    if len(have) < len(rows):
        return {**res, "complete": False}
    shas = {c: sha_file(p) for c, p in sorted(files.items())}
    man = {"settings": gen_settings(), "layout": layout, "n": len(shas), "files": shas,
           "replies_sha256": hashlib.sha256("".join(f"{h}  {c}\n" for c, h in shas.items()).encode()).hexdigest(),
           "engine": e.fingerprint()}
    mp = gen_manifest_path(out)
    if mp.exists():
        old = json.loads(mp.read_text())
        if old["replies_sha256"] != man["replies_sha256"]:
            raise SystemExit("gen63 replies differ from the written manifest; refusing")
    else:
        mp.write_text(json.dumps(man, indent=1) + "\n")
    return {**res, "complete": True, "replies_sha256": man["replies_sha256"]}


def check_gen(rows: list[dict], out: Path | None = None) -> dict:
    mp = gen_manifest_path(out)
    if not mp.exists():
        raise SystemExit("no gen63.sha256.json: gen63 has not finished")
    man = json.loads(mp.read_text())
    files = _gen_files(rows, out)
    if set(man["files"]) != set(files):
        raise SystemExit("gen63 manifest rows differ from the split's answerable rows")
    bad = [c for c, p in files.items() if not p.exists() or sha_file(p) != man["files"][c]]
    if bad:
        raise SystemExit(f"{len(bad)} gen63 replies differ from their manifest, e.g. {bad[:3]}")
    if man["settings"] != json.loads(json.dumps(gen_settings())):
        raise SystemExit("gen63 manifest settings differ from the frozen generation settings")
    return man


def s63_records(out: Path | None = None, rows: list[dict] | None = None) -> list[tuple[dict, dict]]:
    rows = rows if rows is not None else s63_rows()
    check_gen(rows, out)
    files = _gen_files(rows, out)
    return [(r, json.loads(files[r["case_id"]].read_text())) for r in rows]


def run_meta(out: Path, fsha: str, record: bool = True) -> dict:
    """out/run_meta.json: the freeze sha the stage ran under; outputs of another freeze are refused (no resume
    across a changed freeze)."""
    p = Path(out) / "run_meta.json"
    m = json.loads(p.read_text()) if p.exists() else {}
    if m.get("freeze_sha256") not in (None, fsha):
        raise SystemExit(f"refusing: {p} was run under another freeze")
    if record:
        m["freeze_sha256"] = fsha
        m.setdefault("invocations", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(m, indent=1) + "\n")
    return m


# ---------------------------------------------------------------------------------------------- stub (the quote)

def _peak_gpu_gb(torch) -> float | None:
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None


def stub_run(nets: dict, tok, data: dict, path: Path, load_s: dict | None = None) -> dict:
    """ONE W row (the DE row whose chat length is nearest the mean; ties: smallest id) x every W arm with both models
    resident: per-arm fixed seconds (swap + checksums + restore) and per-row seconds, model load seconds, the base
    cells' and the device check's per-row seconds, the residual cache's per-row seconds, peak GPU memory; plus the W
    estimate (n_rows x per-row + fixed) the paid quote is computed from. Scratch outputs go to a temp dir."""
    import tempfile
    import torch
    import fa_screen as FS
    rows = data["rows"]
    mean_n = float(np.mean([x["n_chat"] for x in rows]))
    row = min((x for x in rows if x["task"] == "DE"), key=lambda x: (abs(x["n_chat"] - mean_n), x["id"]))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for k in nets:                                                     # warm-up (kernels, allocator)
        forward(nets[k], row["chat"], row["gold_id"])
    t = {"row": {"id": row["id"], "task": row["task"], "n_chat": row["n_chat"], "n_plain": row["n_plain"]},
         "mean_n_chat_W": mean_n, "n_rows_stub": 1, "load_s": load_s or {}}
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        stage_base(nets, tok, [row], Path(td) / "base.jsonl")
        t["base_row_s"] = round(time.perf_counter() - t0, 4)            # four cells, with continuations
        t0 = time.perf_counter()
        for k, m in (("I", "chat"), ("B", "plain")):
            forward(nets[k], row[m], row["gold_id"])
        t["device_row_s"] = round(time.perf_counter() - t0, 4)          # one A7 row, both models
        t0 = time.perf_counter()
        resid_at(nets["B"], row["chat"], REUSE_LAYER)
        t["resid_row_s"] = round(time.perf_counter() - t0, 4)           # one host
        arms = arm_list("W")
        meta = stage_arms(nets, tok, [row], Path(td), arms, mach=[row])
    t["per_arm"] = {n: {"fixed_s": v["s_fixed"], "row_s": max(v["s_rows"], 1e-6), "reuse": v["reuse"],
                        "cont": v["cont"], "kind": v["kind"]} for n, v in meta.items()}
    t["peak_gpu_gb"] = _peak_gpu_gb(torch)
    t["peak_rss_gb"] = FS.peak_rss_gb()
    t["estimate_W"] = estimate(t, n_rows=len(rows), n_a7=len(a7_saved()["I"]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(t, indent=1) + "\n")
    return t


def estimate(t: dict, n_rows: int, n_a7: int = 99, n_mach: int = 2) -> dict:
    """Wall seconds for the W run from the stub (the stub row has the mean chat length)."""
    pa = t["per_arm"]
    main = {n: v for n, v in pa.items() if v["kind"] != "machinery"}
    mach = {n: v for n, v in pa.items() if v["kind"] == "machinery"}
    s_arms = sum(v["fixed_s"] + n_rows * v["row_s"] for v in main.values())
    s_mach = sum(v["fixed_s"] + n_mach * v["row_s"] for v in mach.values())
    hosts_reuse = len({n.split("_")[-1] for n, v in main.items() if v["reuse"]})
    s_res = hosts_reuse * n_rows * t["resid_row_s"]
    s_base = n_rows * t["base_row_s"]
    s_dev = n_a7 * t["device_row_s"]
    load = sum((t.get("load_s") or {}).values())
    total = load + s_dev + s_base + s_res + s_arms + s_mach
    return {"n_rows": n_rows, "load_s": load, "device_s": s_dev, "base_s": s_base, "resid_cache_s": s_res,
            "arms_s": s_arms, "machinery_s": s_mach, "total_s": total, "total_h": total / 3600,
            "forwards": {"base_cells_per_row": 4, "arms_main": len(main), "arms_reuse": sum(v["reuse"] for v in main.values()),
                         "arms_cont": sum(v["cont"] for v in main.values()), "machinery_arms": len(mach),
                         "device_rows": n_a7}}


# ---------------------------------------------------------------------------------------------- CLI

def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _split_default() -> str:
    return S63 if os.environ.get("E13_STAGE") == S63 else "W"


def gentime(device: str = "cpu", threads: int = 16) -> dict:
    """One real P1 generation with the pinned settings (instruct only; batch 1) on a W row of mean chat length:
    wall seconds, prompt and reply tokens, and whether the reply equals W's saved (batched) one. Scratch output."""
    import tempfile
    import fa_e1 as E1
    import fa_e9 as E9
    t0 = time.time()
    e = E1.engine("qwen3b", device, threads, weights=weights_dir("I"))
    load = time.time() - t0
    recs = [(r, rec) for r, rec in E9.records("task", "W", "qwen3b", "P1") if r["set"] == "ANS"]
    mean_n = float(np.mean([len(rec["prompt_ids"]) for _, rec in recs]))
    r, rec = min(recs, key=lambda t: (abs(len(t[1]["prompt_ids"]) - mean_n), t[0]["case_id"]))
    with tempfile.TemporaryDirectory() as td:
        t1 = time.time()
        E1.run_free(e, "qwen3b", "P1", [r], Path(td), 1, None)
        wall = time.time() - t1
        g = json.loads(E1.b0_path(Path(td), "qwen3b", "P1", r["split"], r["case_id"]).read_text())
    return {"device": device, "threads": threads, "load_s": round(load, 1), "row": r["case_id"],
            "n_prompt": g["n_prompt"], "n_reply_tokens": len(g["gen_ids"]), "wall_s": round(wall, 2),
            "s_per_reply_token": round(wall / max(len(g["gen_ids"]), 1), 3), "stop": g["stop"],
            "same_as_W_saved": g["gen_ids"] == rec["gen_ids"], "W_saved_reply_tokens": len(rec["gen_ids"]),
            "mean_W_prompt_tokens": round(mean_n, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "device", "base", "arms", "readout", "run", "stub", "freeze", "check",
                                    "build63", "gen63", "gentime"))
    ap.add_argument("--split", default=_split_default(), choices=("W", S63),
                    help="default: S63 when E13_STAGE=S63, else W")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--models", default="I,B", help="device / base: which checkpoints (I, B)")
    ap.add_argument("--ref-out", help="device: write a reference run (values incl. top token) here instead")
    ap.add_argument("--only", help="arms: comma-separated arm names")
    ap.add_argument("--limit", type=int, help="first N rows only (smoke runs; use a scratch E13_OUT)")
    ap.add_argument("--deadline-s", type=float)
    a = ap.parse_args(argv)
    split = a.split
    out = Path(os.environ["E13_OUT"]) if os.environ.get("E13_OUT") else ROOT / "runs/fa_e13" / split
    dl = time.time() + a.deadline_s if a.deadline_s else None
    if a.cmd == "freeze":
        if FREEZE.exists() and in_git() and not __import__("subprocess").run(
                ["git", "ls-files", "--error-unmatch", _rel(FREEZE)], cwd=ROOT, capture_output=True).returncode:
            raise SystemExit("the freeze is committed; it is not rewritten")
        FREEZE.write_text(json.dumps(make_freeze(), indent=1) + "\n")
        print(json.dumps({"freeze": _rel(FREEZE), "sha256": sha_file(FREEZE)}))
        return 0
    if a.cmd == "check":
        fz, sha = check_freeze()
        print(json.dumps({"freeze_ok": True, "sha256": sha}))
        return 0
    if a.cmd == "build63":
        print(json.dumps(build63(), indent=1))
        return 0
    if a.cmd == "gentime":
        print(json.dumps(gentime(a.device, a.threads)))
        return 0
    fsha = None
    if split == S63:
        _, fsha = check_freeze()
        run_meta(out, fsha)
    if a.cmd == "gen63":
        if split != S63:
            raise SystemExit("gen63 is the seed-63 stage (E13_STAGE=S63 or --split S63)")
        ho = heldout()
        ctx = Ctx.load(a.device, ("I",), a.threads)
        _log(f"loaded instruct on {a.device}: {ctx.load_s}; layout {ho['layout']}")
        r = gen63(ctx.engines["I"], s63_rows(ho), out, ho["layout"], dl)
        print(json.dumps(r))
        return 0 if r["complete"] else 3
    if a.cmd == "prep":
        d = write_rows(out, split)
        print(json.dumps({"rows": str(rows_path(out)), "sha256": sha_file(rows_path(out)), **d["counts"]}))
        return 0
    data = get_rows(out, split)
    rows = data["rows"][:a.limit] if a.limit else data["rows"]
    leads = LEADS if split == S63 else None
    if a.cmd == "readout":
        r = readout(out, data, split, leads)
        print(json.dumps({"read": r["read"], "settled": r["settled"], "step0": r["step0"].get("label_if_read"),
                          "partA": (r.get("partA") or {}).get("label_text_if_read"),
                          "machinery": r["machinery"]["pass"]}))
        return 0
    models = tuple(a.models.split(",")) if a.cmd in ("device", "base") else ("I", "B")
    ctx = Ctx.load(a.device, models, a.threads)
    _log(f"loaded {models} on {a.device}: {ctx.load_s}")
    w_rows = get_rows(W_DIR)["rows"]                       # the device check reads A7's rows from W
    if a.cmd == "device" and a.ref_out:
        p = Path(a.ref_out)
        ref = json.loads(p.read_text()) if p.exists() else {"values": {}, "engine": {}}
        vals = device_values(ctx.nets, w_rows, models)
        ref["values"].update(vals)
        ref["engine"].update(ctx.fingerprint())
        a7 = a7_saved()
        ref["vs_A7"] = {k: {"n": len(v), "D_max_abs": max(abs(v[i]["D"] - a7[k][i]["D"]) for i in v),
                            "dla_L33h10_max_abs": max(abs(v[i]["dla_L33h10"] - a7[k][i]["L33h10"]) for i in v)}
                        for k, v in ref["values"].items()}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(ref, indent=1) + "\n")
        print(json.dumps(ref["vs_A7"]))
        return 0
    if a.cmd in ("device", "run"):
        r = stage_device(ctx.nets, w_rows, out / "device.json", models=models, meta={"engine": ctx.fingerprint()})
        print(json.dumps({k: r.get(k) for k in ("pass", "I_D_max_abs", "I_dla_L33h10_max_abs", "B_D_max_abs")}))
        if a.cmd == "device":
            return 0 if r["pass"] in (True, None) else 1
        if not r["pass"]:
            _log("device check FAILED: nothing else is run (spec machinery check 1)")
            return 1
    if a.cmd in ("base", "run"):
        _log(f"base: {stage_base(ctx.nets, ctx.tok, rows, out / 'base.jsonl', models, dl)} cells written")
    if a.cmd in ("arms", "run"):
        arms = arm_list(split, leads)
        if a.only:
            want = set(a.only.split(","))
            arms = [x for x in arms if x["name"] in want]
        stage_arms(ctx.nets, ctx.tok, rows, out, arms, mach=mach_rows(data), deadline=dl, log=_log)
    if a.cmd == "run":
        r = readout(out, data, split, leads)
        print(json.dumps({"read": r["read"], "settled": r["settled"], "step0": r["step0"].get("label_if_read"),
                          "partA": (r.get("partA") or {}).get("label_text_if_read")}))
    if a.cmd == "stub":
        p = Path(os.environ.get("E13_STUB_OUT", ROOT / "runs/fa_e13")) / "timing_stub.json"
        t = stub_run(ctx.nets, ctx.tok, data, p, ctx.load_s)
        print(json.dumps({"path": str(p), **t["estimate_W"], "peak_gpu_gb": t["peak_gpu_gb"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
