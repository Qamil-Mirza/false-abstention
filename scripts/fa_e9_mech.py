#!/usr/bin/env python
"""E9 mechanism tools (plan Task 6; spec §5 stage 2): the two-string margin, trigger positions, attention blocking
(fa_a2.AttnEdit's -inf on keys at P_ans), head zeroing / scaling arms (fa_e2_heads.install_heads / run_arms modes
"zero" / "scale") against layer-matched random head pairs, and the trigger-head ranking (correlational, used only
to pick heads). Wraps A2 / E2 code; never edits it.
"""
from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ABSTAIN_STRINGS = ("unknown", "I don't know")
FOUND = [(33, 10), (28, 2)]                                      # E2's pair (fa_a2.FOUND)
SEED_BLOCK, SEED_OTHER, N_RANDOM = 6902, 6903, 20


# ---------------------------------------------------------------------------------------------- margin

def cont_logprob(e, prefix: list[int], s: str) -> float:
    """log p(s | prefix), s tokenised on its own (no special tokens), teacher-forced in one forward pass."""
    torch = e.torch
    cont = list(e.tok(s, add_special_tokens=False).input_ids)
    ids = torch.tensor([list(prefix) + cont])
    with torch.no_grad():
        lg = e.net(input_ids=ids).logits[0].float().log_softmax(-1)
    n = len(prefix)
    return float(sum(lg[n - 1 + i, t] for i, t in enumerate(cont)))


def margin2(e, rec: dict, gold: str) -> float:
    """m = log p(gold) − log(p("unknown") + p("I don't know")), each teacher-forced after the model's own text up to
    and including "Answer:" (prompt + gen[:j]). Each string is scored once, with one leading space as it follows
    "Answer:" (ruling: no case or spacing variants summed)."""
    prefix = list(rec["prompt_ids"]) + list(rec["gen_ids"][:rec["j"]])
    g = cont_logprob(e, prefix, " " + gold)
    a = [cont_logprob(e, prefix, " " + s) for s in ABSTAIN_STRINGS]
    return g - (max(a) + math.log(sum(math.exp(x - max(a)) for x in a)))


# ---------------------------------------------------------------------------------------------- positions, arms

def trigger_positions(tok, rec: dict, pieces, key: str = "qwen3b") -> list[int]:
    """Prompt token indices of the pieces' P1-form text in a P1-built prompt; "ALL" = every token of P1's instruction
    text outside the memory and the question (the whole-contrast trigger)."""
    import fa_e9_attr as AT
    import fa_e9_prompts as PR
    c = PR.parse_task(rec["src_prompt"]) if rec.get("src_prompt") else PR.parse_squad(rec)
    us = AT.units(tok, rec["prompt"], c, rec["prompt_ids"], key)
    keep = us if pieces == "ALL" else [u for u in us if u["piece"] in set(pieces)]
    return sorted({i for u in keep for i in u["tok_idx"]})


def block_arms(rec: dict, pos: list[int], n: int = N_RANDOM, seed: int = SEED_BLOCK) -> list[dict]:
    """base, the trigger tokens blocked, n matched random blocks (same count, prompt tokens outside the trigger;
    fa_a2.random_keys with seed 6902). Applied to the found heads through fa_a2.edits_for."""
    import fa_a2 as A2
    arms = [{"name": "base"}, {"name": "block_trigger", "ko": sorted(pos)}]
    rnd = A2.random_keys(rec["case_id"], sorted(pos), range(len(rec["prompt_ids"])), n, seed)
    return arms + [{"name": f"block_rnd{i:02d}", "ko": ks} for i, ks in enumerate(rnd)]


def random_pairs(found, n_heads: int, n: int = N_RANDOM, seed: int = SEED_OTHER) -> list[list[tuple[int, int]]]:
    """fa_e2_heads.random_sets's rule (layer-matched sets, enumerated, n drawn with default_rng(seed)) for a model with
    n_heads heads per layer (E2's function fixes Qwen's 16)."""
    by = {}
    for l, h in found:
        by.setdefault(int(l), []).append(int(h))
    per_layer = []
    for l in sorted(by):
        pool = [h for h in range(n_heads) if h not in by[l]]
        per_layer.append([[(l, h) for h in c] for c in itertools.combinations(pool, len(by[l]))])
    space = [sum(p, []) for p in itertools.product(*per_layer)]
    assert len(space) >= n, (len(space), n)
    pick = np.random.default_rng(seed).choice(len(space), size=n, replace=False)
    return [space[i] for i in pick]


def _arms(found, mode: str, scale: float, rnd) -> list[dict]:
    arms = [{"name": "base"}, {"name": "found", "heads": list(found), "mode": mode, "scale": scale}]
    return arms + [{"name": f"rnd{i:02d}", "heads": hs, "mode": mode, "scale": scale} for i, hs in enumerate(rnd)]


def zero_arms(found=FOUND) -> list[dict]:
    """Qwen: base, the found pair zeroed, E2's 20 random pairs (fa_e2_heads.random_sets, E2's seed) zeroed."""
    import fa_e2_heads as H
    return _arms(found, "zero", 0.0, H.random_sets(list(found)))


def scale_arms(found, alpha: float, seed: int, n_heads: int | None = None) -> list[dict]:
    """base, the found pair scaled by alpha, 20 layer-matched random pairs scaled by the same alpha (Qwen with E2's
    seed: fa_e2_heads.random_sets; other families: random_pairs with seed 6903)."""
    import fa_e2_heads as H
    rnd = H.random_sets(list(found)) if n_heads is None else random_pairs(found, n_heads, N_RANDOM, seed)
    return _arms(found, "scale", float(alpha), rnd)


# ---------------------------------------------------------------------------------------------- head ranking

def late_layers(n_layers: int, frac: float = 0.2) -> list[int]:
    return list(range(n_layers - int(n_layers * frac), n_layers))


def rank_from_shares(shares: dict, n_layers: int, frac: float = 0.2, k: int = 2) -> list[tuple[int, int]]:
    late = set(late_layers(n_layers, frac))
    cand = sorted(((v, l, h) for (l, h), v in shares.items() if l in late), key=lambda x: (-x[0], -x[1], -x[2]))
    return [(l, h) for _, l, h in cand[:k]]


def rank_trigger_heads(e, recs: list[dict], pos_of: dict, frac: float = 0.2, k: int = 2) -> list[tuple[int, int]]:
    """Mean attention share from P_ans to the trigger positions, per head of the last `frac` of layers, over dev rows
    (fa_a2.AttnEdit capture); top k. Correlational; used only to pick heads."""
    import fa_a2 as A2
    import exp51_common as CM
    ae = A2.AttnEdit(e)
    n_layers = len(e.layers)
    nh = A2.n_heads(e.net)
    want = {(l, h) for l in late_layers(n_layers, frac) for h in range(nh)}
    acc: dict = {w: [] for w in want}
    torch = e.torch
    for rec in recs:
        ids = CM.prefix_ids(rec)
        with ae.active(rec["p_ans"], want=want), torch.no_grad():
            e.net(input_ids=torch.tensor([ids[:rec["p_ans"] + 1]]))
        pos = pos_of[rec["case_id"]]
        for w, a in ae.cap.items():
            acc[w].append(float(a[pos].sum()))
    shares = {w: float(np.mean(v)) for w, v in acc.items() if v}
    return rank_from_shares(shares, n_layers, frac, k)
