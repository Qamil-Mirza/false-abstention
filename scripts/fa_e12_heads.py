#!/usr/bin/env python
"""E12: E2 in Llama — which heads at Llama 3.2 3B's answer position push P1-NOTE's false abstentions to "unknown"
(spec docs/superpowers/specs/2026-12-01-fa-e12-llama-heads-design.md; plan research/plans/2026-12-01-fa-e12-llama-
heads.md; the user's rulings 2026-12-01: all refusals, laptop). A port of fa_e2_heads (Qwen) to Llama: the constants
are Llama's and live here; fa_e2_heads' functions are reused only where they take the engine as a parameter and hold
no Qwen constant (head_dim, _head_hooks via install_heads, head_dla, run_arms, run_arms_chunked, margins,
o_proj_inputs, map_cls, outcome's rule). New file; edits no frozen file.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e12_heads.py <counts|means|find|dla|rank>

Margin at P_ans: m = max logit over the "unknown" first-token set U − max logit over every other token. Head edits
act on the head's 128 o_proj input columns at P_ans only: zero, scale, mean (a frozen per-head vector), or donor (a
given per-head vector, e.g. the same case's P1 run at its P_ans: rule 3).
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e2_heads as Q  # noqa: E402   (engine-generic functions only; its constants are Qwen's)

KEY = "llama3b"
N_LAYERS, N_HEADS, HEAD_DIM = 28, 24, 128
LATE_MIN_LAYER = 23                                # ceil(0.80 * 28); Qwen's 29 = ceil(0.80 * 36)
K_SETS = (2, 4)                                    # k = 2 primary, k = 4 secondary
N_RANDOM, SEED_SETS = 20, 1201
B_BOOT, SEED_BOOT = 2000, 1202
UNKNOWN_IDS = [9987, 14109, 16476, 22435]          # fa_e1.unknown_set(llama tokenizer)["ids"], pinned
CITY_SHA = "0c25e685370bc2c332b2b00b0850d906caae6bf472eb1fca7f5606bfa356ca71"   # sha256(json.dumps(t_cities()))
TASKS = ("DE", "TU")                               # the user's E11 ruling: DE + TU only
MASK_NEW = Q.MASK_NEW                              # 16 greedy tokens after a non-"unknown" first step


def sha_json(x) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- pinned inputs

def cities() -> list[str]:
    """E10's grader city list (exp51_common.t_cities), asserted equal to the pinned sha."""
    tc = CM.t_cities()
    if sha_json(tc) != CITY_SHA:
        raise SystemExit("exp51_common.t_cities() differs from E12's pinned city list")
    return tc


def unknown_ids(tok) -> list[int]:
    import fa_e1 as E1
    u = E1.unknown_set(tok)
    if u.get("status") != "ok" or u["ids"] != UNKNOWN_IDS:
        raise SystemExit(f"unknown set {u.get('ids')} differs from the pinned {UNKNOWN_IDS}")
    return list(UNKNOWN_IDS)


def grade_cls(row: dict, text: str) -> str:
    """E10's grader (exp51_common.grade with the pinned city list); a degenerate continuation or no answer line is
    graded "other" (fa_e2_heads.map_cls)."""
    return Q.map_cls(CM.grade(row, text, cities())["cls"])


def outcome(e, x: dict, arm_out: dict) -> str:
    """'abstention' if the P_ans step's top token is in U, else the grade of the note head + the continuation."""
    if arm_out["top_in_U"]:
        return "abstention"
    head = e.decode(x["rec"]["gen_ids"][:x["rec"]["j"]])
    return grade_cls(x["row"], head + arm_out["text"])


# ---------------------------------------------------------------------------------------------- engine

def engine(device: str = "cpu", threads: int = 16):
    import fa_e1 as E1
    e = E1.engine(KEY, device, threads)
    check_engine(e)
    return e


def check_engine(e) -> None:
    c = e.net.config
    got = (e.n_layers, c.num_attention_heads, Q.head_dim(e))
    assert got == (N_LAYERS, N_HEADS, HEAD_DIM), got
    for l in range(e.n_layers):
        op = e.layers[l].self_attn.o_proj
        assert op.bias is None and op.weight.shape[1] == N_HEADS * HEAD_DIM


# ---------------------------------------------------------------------------------------------- head edits

def norm_arm(a: dict) -> dict:
    """A "donor" arm (a["donor"]: {(layer, head): 128-vector}) as fa_e2_heads' "mean" arm with those vectors: the
    head's o_proj input slice at P_ans is set to the given vector. Other arms unchanged. KeyError if a head lacks a
    donor vector."""
    if a.get("mode") != "donor":
        return a
    d = a["donor"]
    for hd in a.get("heads") or []:
        if tuple(hd) not in d:
            raise KeyError(f"no donor vector for {hd}")
    return {**a, "mode": "mean", "means": d}


def install_heads(e, p_ans: int, heads: list[tuple[int, int]], mode: str, scale: float = 0.0,
                  means: dict | None = None, donor: dict | None = None, state: dict | None = None) -> list:
    """Batch-1 head edit at absolute position p_ans only: mode "zero" | "scale" | "mean" (means) | "donor" (donor).
    `state["lo"]` = the absolute position of the forward's first input token (default: the engine's e._offset)."""
    a = norm_arm({"heads": heads, "mode": mode, "scale": scale, "means": means, "donor": donor})
    return Q.install_heads(e, p_ans, heads, a["mode"], a.get("scale", 0.0), a.get("means"), state)


def run_arms(e, rec: dict, arms: list[dict], U: list[int], cache=None, max_new: int = MASK_NEW) -> list[dict]:
    """fa_e2_heads.run_arms (prefix mode: one prefill through P_ans − 1, the arms batched at P_ans, then <= 16 greedy
    tokens) with donor arms normalised."""
    return Q.run_arms(e, rec, [norm_arm(a) for a in arms], U, cache=cache, max_new=max_new)


def run_arms_chunked(e, rec: dict, arms: list[dict], U: list[int], chunk: int = 40) -> list[dict]:
    return Q.run_arms_chunked(e, rec, [norm_arm(a) for a in arms], U, chunk=chunk)


def margins(e, rec: dict, arms: list[dict], U: list[int], cache=None) -> np.ndarray:
    """The P_ans step only: m per arm (fa_e2_heads.margins), donor arms normalised."""
    return Q.margins(e, rec, [norm_arm(a) for a in arms], U, cache)


def o_proj_inputs(e, rec: dict) -> np.ndarray:
    """o_proj inputs at P_ans (teacher-forced over prompt + note through the ':'): [28, 24, 128] float32."""
    return Q.o_proj_inputs(e, rec).reshape(N_LAYERS, N_HEADS, HEAD_DIM).astype(np.float32)


def donor_vectors(e, rec_p1: dict, heads: list[tuple[int, int]]) -> dict:
    """Rule 3's donor: the heads' o_proj input at the same case's p1 run's P_ans."""
    x = o_proj_inputs(e, rec_p1)
    return {tuple(hd): x[hd[0], hd[1]] for hd in heads}


def head_dla(e, rec: dict, U: list[int]):
    """fa_e2_heads.head_dla (direct-logit read per head at P_ans; Llama ties its embeddings, the read uses lm_head
    as loaded): (dla [28, 24], attn_dla [28], info). Descriptive."""
    dla, attn, info = Q.head_dla(e, rec, U)
    assert dla.shape == (N_LAYERS, N_HEADS)
    return dla, attn, info


# ---------------------------------------------------------------------------------------------- sets, ranking

def all_single_heads() -> list[dict]:
    return [{"name": f"L{l}h{h}", "heads": [(l, h)], "mode": "zero"} for l in range(N_LAYERS) for h in range(N_HEADS)]


def random_sets(found: list[tuple[int, int]], n: int = N_RANDOM, seed: int = SEED_SETS) -> list[list[tuple[int, int]]]:
    """Layer-matched random sets (fa_e2_heads' rule, Llama's 24 heads): for each layer with c found heads, c distinct
    heads of that layer that are not found heads. All such sets are enumerated (layers ascending, combinations in
    lexicographic order) and n distinct ones drawn without replacement with numpy default_rng(seed). k = 2: 23 * 23 =
    529 sets in two layers, C(22, 2) = 231 in one."""
    by: dict[int, list[int]] = {}
    for l, h in found:
        by.setdefault(int(l), []).append(int(h))
    per_layer = []
    for l in sorted(by):
        pool = [h for h in range(N_HEADS) if h not in by[l]]
        per_layer.append([[(l, h) for h in c] for c in itertools.combinations(pool, len(by[l]))])
    space = [sum(p, []) for p in itertools.product(*per_layer)]
    assert len(space) >= n, (len(space), n)
    pick = np.random.default_rng(seed).choice(len(space), size=n, replace=False)
    return [space[i] for i in pick]


def rank_heads(deltas: np.ndarray) -> list[tuple[int, int]]:
    """deltas [28, 24] = mean Δm per head (arm minus base). Score s = −Δm; order (s desc, layer asc, head asc)."""
    s = -np.asarray(deltas, float)
    assert s.shape == (N_LAYERS, N_HEADS), s.shape
    return sorted(((l, h) for l in range(N_LAYERS) for h in range(N_HEADS)), key=lambda x: (-s[x], x[0], x[1]))
