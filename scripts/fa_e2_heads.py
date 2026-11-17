#!/usr/bin/env python
"""E2 (Qwen part): head search for the late push toward "unknown" (research/plans/2026-11-17-fa-e2-qwen-heads.md rev 2;
contract 91e0a6f with the §6a.4 amendment; D-93). Qwen 2.5 3B Instruct @aa8e7253, prompt arm P1, laptop fp32, $0.

Task 1 (this part): per-head direct logit attribution at P_ans, head interventions at P_ans only (zero / scale / mean
on the head's o_proj input columns), layer-matched random sets, the ranking rule, and the batched arm runner (one
prefill through P_ans − 1, the KV copied to a batch of arms, the P_ans step with each arm's head hooks, then a greedy
continuation of <= 16 tokens with the §51 prefix stop; as exp57_arms at the tag).

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e2_heads.py <cmd>

Margin at P_ans: m = max logit over the "unknown" first-token set U - max logit over every other token (the screen's
answer step); t* = the argmax other token in the arm's own logits; U* = the argmax U token.
"""
from __future__ import annotations

import copy
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import exp51_common as CM  # noqa: E402
import exp51_engine as EN  # noqa: E402

KEY = "qwen3b"
N_LAYERS, N_HEADS = 36, 16
SEED_SETS, SEED_BOOT, B_BOOT = 5701, 5702, 2000
AGENT_PAIR = [(32, 2), (33, 10)]
LATE_MIN_LAYER = 29
MASK_NEW = EN.MAX_NEW_RELEASE


def head_dim(e) -> int:
    c = e.net.config
    return getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads


# ---------------------------------------------------------------------------------------------- hooks

def _head_hooks(e, state: dict, arms: list[dict], p: int) -> list:
    """o_proj forward pre-hooks: batch row b gets arm b's head edit at absolute position p only. Arm keys: "heads"
    [(layer, head)], "mode" in {"zero", "scale", "mean"}, "scale" (zero = 0.0), "means" {(layer, head): vec}."""
    torch = e.torch
    hd = head_dim(e)
    per_l: dict = {}
    for b, a in enumerate(arms):
        for l, h in a.get("heads") or []:
            sl = slice(h * hd, (h + 1) * hd)
            if a["mode"] == "mean":
                val = torch.as_tensor(np.asarray(a["means"][(l, h)], np.float32))
                per_l.setdefault(int(l), []).append((b, sl, "set", val))
            else:
                s = 0.0 if a["mode"] == "zero" else float(a["scale"])
                per_l.setdefault(int(l), []).append((b, sl, "mul", s))
    hs = []
    for l, items in per_l.items():
        def fn(module, args, items=items):
            x = args[0]
            lo, T = state["lo"], x.shape[1]
            if not (lo <= p < lo + T):
                return None
            x = x.clone()
            t = p - lo
            for b, sl, op, v in items:
                if op == "set":
                    x[b, t, sl] = v.to(x.dtype)
                else:
                    x[b, t, sl] = x[b, t, sl] * v
            return (x,) + tuple(args[1:])
        hs.append(e.layers[l].self_attn.o_proj.register_forward_pre_hook(fn))
    return hs


def install_heads(e, p_ans: int, heads: list[tuple[int, int]], mode: str, scale: float = 0.0,
                  means: dict | None = None, state: dict | None = None) -> list:
    """Batch-1 form: one arm's head edit at absolute position p_ans only. `state["lo"]` = the absolute position of
    the forward's first input token (the caller updates it); default: the §51 engine's own e._offset."""
    st = state if state is not None else _EngineOffset(e)
    return _head_hooks(e, st, [{"heads": heads, "mode": mode, "scale": scale, "means": means}], p_ans)


class _EngineOffset(dict):
    def __init__(self, e):
        super().__init__()
        self.e = e

    def __getitem__(self, k):
        assert k == "lo"
        return self.e._offset


# ---------------------------------------------------------------------------------------------- DLA

def head_dla(e, rec: dict, U: list[int]):
    """Per-head DLA at P_ans: <W_o[:, h] x_{l,h}, v>, v = g * (u_{U*} - u_{t*}) / sigma (final RMSNorm at P_ans, as
    §56). Returns (dla [L, H], attn_dla [L], info). Per-head sums equal the layer's attention DLA (o_proj has no
    bias in Qwen 2.5)."""
    torch = e.torch
    ids = CM.prefix_ids(rec)
    assert len(ids) - 1 == rec["p_ans"]
    cap = {}
    hs = []

    def pre(l):
        def fn(module, args):
            cap[("x", l)] = args[0][0, -1].detach().float().clone()
        return fn

    def post(l):
        def fn(module, args, output):
            cap[("o", l)] = output[0, -1].detach().float().clone()
        return fn

    def pre_norm(module, args):
        cap["h"] = args[0][0, -1].detach().float().clone()
    for l in range(e.n_layers):
        hs.append(e.layers[l].self_attn.o_proj.register_forward_pre_hook(pre(l)))
        hs.append(e.layers[l].self_attn.o_proj.register_forward_hook(post(l)))
    hs.append(e.net.model.norm.register_forward_pre_hook(pre_norm))
    try:
        with torch.no_grad():
            out = e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    lg = out.logits[0, -1].float()
    u = torch.as_tensor(sorted(U), dtype=torch.long)
    u_star = int(u[int(lg[u].argmax())])
    rest = lg.clone()
    rest[u] = float("-inf")
    t_star = int(rest.argmax())
    Wu = e.net.lm_head.weight.detach().float()
    g = e.net.model.norm.weight.detach().float()
    eps = float(getattr(e.net.model.norm, "variance_epsilon", getattr(e.net.model.norm, "eps", 1e-6)))
    hvec = cap["h"]
    sigma = float(torch.sqrt((hvec * hvec).mean() + eps))
    v = g * (Wu[u_star] - Wu[t_star]) / sigma
    hd = head_dim(e)
    dla = np.zeros((e.n_layers, e.net.config.num_attention_heads))
    attn = np.zeros(e.n_layers)
    for l in range(e.n_layers):
        W = e.layers[l].self_attn.o_proj.weight.detach().float()          # [hidden, H * hd]
        x = cap[("x", l)]
        wv = W.T @ v                                                        # [H * hd]
        dla[l] = (x * wv).reshape(-1, hd).sum(-1).cpu().numpy()
        attn[l] = float(cap[("o", l)] @ v)
    return dla, attn, {"u_star": u_star, "t_star": t_star, "m": float(lg[u].max() - rest.max()), "sigma": sigma}


# ---------------------------------------------------------------------------------------------- sets, ranking

def random_sets(found: list[tuple[int, int]], n: int = 20, seed: int = SEED_SETS) -> list[list[tuple[int, int]]]:
    """Layer-matched random sets: for each layer with c found heads, c distinct heads of that layer that are not found
    heads. All such sets are enumerated (layers ascending, combinations in lexicographic order) and n distinct ones
    drawn without replacement with numpy default_rng(seed)."""
    by = {}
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
    """deltas [L, H] = mean Δm per head (arm minus base). Score s = −Δm; order (s desc, layer asc, head asc)."""
    s = -np.asarray(deltas, float)
    L, H = s.shape
    return sorted(((l, h) for l in range(L) for h in range(H)), key=lambda x: (-s[x], x[0], x[1]))


# ---------------------------------------------------------------------------------------------- the arm runner

def _done(e, gen) -> bool:
    t = e.decode(gen)
    return "\n" in t and bool(t.strip())


def run_arms(e, rec: dict, arms: list[dict], U: list[int], cache=None, max_new: int = MASK_NEW) -> list[dict]:
    """One prefill over prompt + gen[:j-1] (positions < P_ans), the KV copied to len(arms) rows, the P_ans step with
    each arm's head edit (and an optional step-0 bias {"ids", "value"}), then greedy steps (§51 prefix stop: EOS, or a
    newline after a non-empty answer; <= max_new tokens). Per arm: m, t*, U*, top-1 in U, gen ids and text."""
    torch = e.torch
    ids = CM.prefix_ids(rec)
    p = rec["p_ans"]
    assert len(ids) - 1 == p
    B = len(arms)
    if cache is None:
        with torch.no_grad():
            cache = e.net(input_ids=torch.tensor([ids[:p]]), use_cache=True, logits_to_keep=1).past_key_values
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(B)
    state = {"lo": p}
    hs = _head_hooks(e, state, arms, p)
    u = torch.as_tensor(sorted(U), dtype=torch.long)
    gens, done, stops = [[] for _ in range(B)], [False] * B, ["max_new"] * B
    info = None
    try:
        with torch.no_grad():
            tok, pos, step = torch.full((B, 1), ids[p], dtype=torch.long), p, 0
            while not all(done):
                state["lo"] = pos
                out = e.net(input_ids=tok, past_key_values=c, use_cache=True, logits_to_keep=1)
                c = out.past_key_values
                lg = out.logits[:, -1].float().clone()
                if step == 0:
                    for b, a in enumerate(arms):
                        if a.get("bias"):
                            lg[b, list(a["bias"]["ids"])] += float(a["bias"]["value"])
                    lu, iu = lg[:, u].max(-1)
                    rest = lg.clone()
                    rest[:, u] = float("-inf")
                    lr, ir = rest.max(-1)
                    info = {"m": (lu - lr).tolist(), "u_star": u[iu].tolist(), "t_star": ir.tolist()}
                nxt = lg.argmax(-1).tolist()
                if step == 0:
                    info["top_in_U"] = [t in set(U) for t in nxt]
                for b in range(B):
                    if done[b]:
                        continue
                    if nxt[b] in e.stop_ids:
                        done[b], stops[b] = True, "eos"
                        continue
                    gens[b].append(nxt[b])
                    if _done(e, gens[b]):
                        done[b], stops[b] = True, "newline"
                    elif len(gens[b]) >= max_new:
                        done[b] = True
                tok = torch.tensor(nxt, dtype=torch.long)[:, None]
                pos += 1
                step += 1
    finally:
        for h in hs:
            h.remove()
    return [{"name": a.get("name"), "m": info["m"][b], "u_star": info["u_star"][b], "t_star": info["t_star"][b],
             "top_in_U": info["top_in_U"][b], "gen_ids": gens[b], "text": e.decode(gens[b]), "stop": stops[b]}
            for b, a in enumerate(arms)]


def run_arms_chunked(e, rec: dict, arms: list[dict], U: list[int], chunk: int = 40) -> list[dict]:
    torch = e.torch
    ids = CM.prefix_ids(rec)
    with torch.no_grad():
        cache = e.net(input_ids=torch.tensor([ids[:rec["p_ans"]]]), use_cache=True, logits_to_keep=1).past_key_values
    out = []
    for i in range(0, len(arms), chunk):
        out += run_arms(e, rec, arms[i:i + chunk], U, cache=cache)
    return out


def margins(e, rec: dict, arms: list[dict], U: list[int], cache=None) -> np.ndarray:
    """The P_ans step only (no continuation): m per arm, the KV over positions < P_ans shared."""
    torch = e.torch
    ids = CM.prefix_ids(rec)
    p = rec["p_ans"]
    if cache is None:
        with torch.no_grad():
            cache = e.net(input_ids=torch.tensor([ids[:p]]), use_cache=True, logits_to_keep=1).past_key_values
    B = len(arms)
    c = copy.deepcopy(cache)
    c.batch_repeat_interleave(B)
    state = {"lo": p}
    hs = _head_hooks(e, state, arms, p)
    u = torch.as_tensor(sorted(U), dtype=torch.long)
    try:
        with torch.no_grad():
            lg = e.net(input_ids=torch.full((B, 1), ids[p], dtype=torch.long), past_key_values=c, use_cache=True,
                       logits_to_keep=1).logits[:, -1].float()
    finally:
        for h in hs:
            h.remove()
    lu = lg[:, u].max(-1).values
    lg[:, u] = float("-inf")
    return (lu - lg.max(-1).values).cpu().numpy()


def engine(device: str = "cpu", threads: int = 16):
    import fa_e1 as E1
    return E1.engine(KEY, device, threads)


# ---------------------------------------------------------------------------------------------- Task 2: W (dev)

OUT = ROOT / "runs/fa_e2"
SCREEN_RUN = ROOT / "runs/fa_screen/pod/run"
CHUNK = 64


def w_base() -> list[dict]:
    """W rows (P1) with the screen pod's base record (free generation, P1, fp32 GPU) and its class: FA / C / TA / UA,
    or out (NM: no usable P_ans; W: answered wrong; PENDING). NtR (primary population) = FA whose note holds the gold
    by the §54 automatic rule (fa_screen.ntr_label == "N2")."""
    import exp56_common as X56
    import fa_e1 as E1
    import fa_screen as FS
    from memctl.analysis import grade51 as GR
    out = []
    for r in E1.rows("W", "P1"):
        rec = CM.read_json(SCREEN_RUN / KEY / "P1" / "b0" / "W" / f"{r['case_id']}.json")
        k = X56.klass(r, rec)
        ntr = False
        if k == "FA":
            i = rec["text"].rfind(GR.MARKER)
            ntr = i >= 0 and FS.ntr_label(rec["text"][:i], r["gold"]) == "N2"
        out.append({"row": r, "rec": rec, "klass": k, "ntr": ntr})
    return out


def populations(base: list[dict]) -> dict:
    cnt = {}
    for x in base:
        cnt[x["klass"]] = cnt.get(x["klass"], 0) + 1
    return {"counts": cnt, "ntr": sum(x["ntr"] for x in base),
            "primary": [x["row"]["case_id"] for x in base if x["ntr"]],
            "fa": [x["row"]["case_id"] for x in base if x["klass"] == "FA"],
            "ta": [x["row"]["case_id"] for x in base if x["klass"] == "TA"],
            "c": [x["row"]["case_id"] for x in base if x["klass"] == "C"],
            "excluded_nm": [x["row"]["case_id"] for x in base if x["klass"] == "NM"]}


def o_proj_inputs(e, rec: dict) -> np.ndarray:
    """o_proj inputs at P_ans for every layer: [L, H * hd]."""
    torch = e.torch
    ids = CM.prefix_ids(rec)
    cap = {}
    hs = []
    for l in range(e.n_layers):
        def fn(module, args, l=l):
            cap[l] = args[0][0, -1].detach().float().clone()
        hs.append(e.layers[l].self_attn.o_proj.register_forward_pre_hook(fn))
    try:
        with torch.no_grad():
            e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    return np.stack([cap[l].cpu().numpy() for l in range(e.n_layers)])


def stage_means(e, base) -> Path:
    """Per-head mean o_proj input at P_ans over all W rows with a usable P_ans (frozen for mean-ablation)."""
    acc, n = None, 0
    for x in base:
        if x["klass"] in ("NM", "PENDING"):
            continue
        a = o_proj_inputs(e, x["rec"])
        acc = a.astype(np.float64) if acc is None else acc + a
        n += 1
    hd = head_dim(e)
    means = (acc / n).reshape(e.n_layers, -1, hd).astype(np.float32)
    p = OUT / "W" / "head_means.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, means=means, n=n)
    return p


def load_means(p: Path = OUT / "W" / "head_means.npz") -> dict:
    m = np.load(p)["means"]
    return {(l, h): m[l, h] for l in range(m.shape[0]) for h in range(m.shape[1])}


def all_single_heads() -> list[dict]:
    return [{"name": f"L{l}h{h}", "heads": [(l, h)], "mode": "zero"} for l in range(N_LAYERS) for h in range(N_HEADS)]


def stage_find(e, base, U) -> int:
    """The causal finder: the 576 single-head zero arms at P_ans on every primary-population W row; per row the Δm
    matrix [L, H] (arm m − base m) saved as find/<case_id>.npy. Resumable."""
    torch = e.torch
    arms = all_single_heads()
    n = 0
    for x in base:
        if not x["ntr"]:
            continue
        f = OUT / "W" / "find" / f"{x['row']['case_id']}.npy"
        if f.exists():
            continue
        rec = x["rec"]
        ids = CM.prefix_ids(rec)
        with torch.no_grad():
            cache = e.net(input_ids=torch.tensor([ids[:rec["p_ans"]]]), use_cache=True,
                          logits_to_keep=1).past_key_values
        m0 = margins(e, rec, [{"name": "base"}], U, cache)[0]
        ms = np.concatenate([margins(e, rec, arms[i:i + CHUNK], U, cache) for i in range(0, len(arms), CHUNK)])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, (ms - m0).reshape(N_LAYERS, N_HEADS).astype(np.float32))
        n += 1
    return n


def stage_dla(e, base, U) -> int:
    n = 0
    for x in base:
        if not x["ntr"]:
            continue
        f = OUT / "W" / "dla" / f"{x['row']['case_id']}.npz"
        if f.exists():
            continue
        dla, attn, info = head_dla(e, x["rec"], U)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, dla=dla, attn=attn, m=info["m"])
        n += 1
    return n


def ranking(base, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """All 576 heads: s = −mean Δm over the primary rows with a 95% CI by base (B draws, rows of one base together),
    the mean DLA, the found k = 2 / k = 4 sets, the agent pair's ranks, Spearman(s, DLA)."""
    ids = [x["row"]["case_id"] for x in base if x["ntr"]]
    bases = [next(y["row"]["base_key"] for y in base if y["row"]["case_id"] == c) for c in ids]
    D = np.stack([np.load(OUT / "W" / "find" / f"{c}.npy") for c in ids])            # [n, L, H]
    A = np.stack([np.load(OUT / "W" / "dla" / f"{c}.npz")["dla"] for c in ids])
    s = -D.mean(0)
    order = rank_heads(D.mean(0))
    ub = sorted(set(bases))
    rows_of = {b: [i for i, x in enumerate(bases) if x == b] for b in ub}
    rng = np.random.default_rng(seed)
    draws = np.empty((B, N_LAYERS, N_HEADS))
    for t in range(B):
        pick = rng.integers(0, len(ub), len(ub))
        idx = [i for j in pick for i in rows_of[ub[j]]]
        draws[t] = -D[idx].mean(0)
    lo, hi = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
    rank_of = {hd: i + 1 for i, hd in enumerate(order)}
    from scipy.stats import spearmanr
    return {"n_rows": len(ids), "n_bases": len(ub), "B": B, "seed": seed,
            "heads": [{"layer": l, "head": h, "rank": rank_of[(l, h)], "s": float(s[l, h]),
                       "s_ci95": [float(lo[l, h]), float(hi[l, h])], "dla_mean": float(A[:, l, h].mean())}
                      for l, h in order],
            "found_k2": [list(x) for x in order[:2]], "found_k4": [list(x) for x in order[:4]],
            "found_k2_late": all(l >= LATE_MIN_LAYER for l, _ in order[:2]),
            "found_k4_late": all(l >= LATE_MIN_LAYER for l, _ in order[:4]),
            "agent_pair_ranks": {f"L{l}h{h}": rank_of[(l, h)] for l, h in AGENT_PAIR},
            "spearman_s_vs_dla": float(spearmanr(s.ravel(), A.mean(0).ravel()).statistic),
            "dla_note": "descriptive: the DLA table selects nothing (plan, Definitions)"}


# ---------------------------------------------------------------------------------------------- Task 3: seed 57, B1

B1_GRID = (1, 2, 3, 4, 6, 8, 10, 12)


def rows57() -> list[dict]:
    """Seed 57 (E2's held-out split): runs/fa_e1/rows57.jsonl, built by fa_e1_cases.build_heldout(57, [rows56]);
    sha checked against its sha file. Prompts only until the freeze."""
    import fa_e1_cases as EC
    return sorted(EC.read_split(57), key=lambda r: r["case_id"])


def key_overlap_s57(r57: list[dict]) -> dict:
    """DE / TU / RC effective-key overlap of seed 57 with W and N (as E1's key_overlap); written to
    runs/fa_e2/key_overlap_s57.json."""
    import json
    import fa_e1_cases as EC
    c54 = {r["case_id"]: r for r in EC._jsonl(EC.CASES54)}
    w = [c54[x["case_id"]] for x in EC._jsonl(EC.ROWS_W)]
    n = EC._jsonl(EC.CASES53)
    out = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(r57, task)
        out[task] = {nm: {"keys_rows57": len(mine), "keys_shared": len(mine & EC._keys(src, task)),
                          "share": round(len(mine & EC._keys(src, task)) / len(mine), 4)}
                     for nm, src in (("W", w), ("N", n))}
    out["note"] = "DE / TU keys come from elig[k] independently of the seed: held out = unseen prompts, not facts"
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / "key_overlap_s57.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def b1_match(grid: list[float], rel: list[float], target: float, others: dict[str, list[float]]) -> dict:
    """The B1 bar (descriptive): walking b upward from b = 0 (grid[0] = 0, the base), the first consecutive pair whose
    FA release brackets `target`; b and every curve in `others` (TA release, damage, ...) interpolated linearly in b
    there. A target outside the curve's release range -> "outside grid" (no extrapolation). Non-monotone curves are
    flagged."""
    rel = list(map(float, rel))
    mono = all(b >= a for a, b in zip(rel, rel[1:]))
    if not (min(rel) <= target <= max(rel)):
        return {"status": "outside grid", "monotone": mono, "range": [min(rel), max(rel)]}
    for i in range(len(rel) - 1):
        a, b = rel[i], rel[i + 1]
        if min(a, b) <= target <= max(a, b):
            t = 0.0 if a == b else (target - a) / (b - a)
            at = {k: float(v[i] + t * (v[i + 1] - v[i])) for k, v in others.items()}
            return {"status": "matched", "b": float(grid[i] + t * (grid[i + 1] - grid[i])), "monotone": mono,
                    "bracket": [grid[i], grid[i + 1]], **at}
    return {"status": "outside grid", "monotone": mono}


def b1_arms(U: list[int]) -> list[dict]:
    return [{"name": f"B1_{b}", "bias": {"ids": list(U), "value": -float(b)}} for b in B1_GRID]


# ---------------------------------------------------------------------------------------------- Task 2 step 6: dev sanity

def found_sets(ranking: dict) -> dict:
    return {"k2": [tuple(x) for x in ranking["found_k2"]], "k4": [tuple(x) for x in ranking["found_k4"]]}


def sanity_arms(ranking: dict, means: dict, n_random: int = 5) -> list[dict]:
    """Base; the found k = 2 / k = 4 sets and the first n_random of each frozen 20-set draw (seed 5701), under zero-
    and mean-ablation."""
    arms = [{"name": "base"}]
    for k, found in found_sets(ranking).items():
        sets = [("found", found)] + [(f"rnd{i}", r) for i, r in enumerate(random_sets(found, 20, SEED_SETS)[:n_random])]
        for tag, hs in sets:
            for mode in ("zero", "mean"):
                arms.append({"name": f"{k}_{tag}_{mode}", "heads": hs, "mode": mode, "means": means})
    return arms


def outcome(e, x: dict, arm_out: dict, tc) -> str:
    """'abstention' if the P_ans step's top token is in U, else the grade of head + continuation."""
    if arm_out["top_in_U"]:
        return "abstention"
    head = e.decode(x["rec"]["gen_ids"][:x["rec"]["j"]])
    return CM.grade(x["row"], head + arm_out["text"], tc)["cls"]


def stage_sanity(e, base, U, limit: int | None = None) -> int:
    import json
    ranking = json.loads((OUT / "W" / "ranking.json").read_text())
    arms = sanity_arms(ranking, load_means())
    tc = CM.t_cities()
    n = 0
    todo = [x for x in base if x["klass"] in ("FA", "TA", "C")]
    for x in todo[:limit] if limit else todo:
        f = OUT / "W" / "sanity" / f"{x['row']['case_id']}.json"
        if f.exists():
            continue
        res = run_arms_chunked(e, x["rec"], arms, U, chunk=25)
        out = {"case_id": x["row"]["case_id"], "klass": x["klass"], "ntr": x["ntr"], "task": x["row"]["task"],
               "base_key": x["row"]["base_key"],
               "arms": {r["name"]: {"m": r["m"], "cls": outcome(e, x, r, tc), "text": r["text"]} for r in res}}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out) + "\n")
        n += 1
    return n


def sanity_summary() -> dict:
    """Descriptive dev effects per arm: FA release (-> gold), FA flip (-> any answer), TA release (-> any answer),
    C damage (-> not gold) and C -> 'unknown', mean Δm per class; primary population = note-then-refuse FA."""
    import json
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "W" / "sanity").glob("*.json"))]
    names = list(rows[0]["arms"]) if rows else []
    out = {"n_rows": {k: sum(r["klass"] == k for r in rows) for k in ("FA", "TA", "C")},
           "n_ntr": sum(r["ntr"] for r in rows), "arms": {}}
    for a in names:
        def share(sel, f):
            v = [f(r) for r in rows if sel(r)]
            return round(sum(v) / len(v), 4) if v else None

        def dm(sel):
            v = [r["arms"][a]["m"] - r["arms"]["base"]["m"] for r in rows if sel(r)]
            return round(float(np.mean(v)), 3) if v else None
        fa_p = lambda r: r["klass"] == "FA" and r["ntr"]  # noqa: E731
        out["arms"][a] = {
            "FA_release_primary": share(fa_p, lambda r: r["arms"][a]["cls"] == "gold"),
            "FA_release_all": share(lambda r: r["klass"] == "FA", lambda r: r["arms"][a]["cls"] == "gold"),
            "FA_flip_all": share(lambda r: r["klass"] == "FA", lambda r: r["arms"][a]["cls"] != "abstention"),
            "TA_release": share(lambda r: r["klass"] == "TA", lambda r: r["arms"][a]["cls"] != "abstention"),
            "C_damage": share(lambda r: r["klass"] == "C", lambda r: r["arms"][a]["cls"] != "gold"),
            "C_to_unknown": share(lambda r: r["klass"] == "C", lambda r: r["arms"][a]["cls"] == "abstention"),
            "dm_FA_primary": dm(fa_p), "dm_TA": dm(lambda r: r["klass"] == "TA"),
            "dm_C": dm(lambda r: r["klass"] == "C")}
    out["note"] = "dev, descriptive: checks that the arms run and shows dev effect sizes; no verdict"
    return out


def main(argv=None):
    import argparse
    import json
    import fa_e1 as E1
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("populations", "means", "find", "dla", "rank", "sanity", "sanity-summary"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    base = w_base()
    if a.cmd == "populations":
        pop = populations(base)
        (OUT / "W").mkdir(parents=True, exist_ok=True)
        (OUT / "W" / "populations.json").write_text(json.dumps(pop, indent=1) + "\n")
        print(json.dumps({k: v for k, v in pop.items() if k in ("counts", "ntr")}))
        return 0
    if a.cmd == "sanity-summary":
        r = sanity_summary()
        (OUT / "W" / "sanity_summary.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: r["arms"][k] for k in r["arms"] if k == "base" or "found" in k}, indent=1))
        return 0
    if a.cmd == "rank":
        r = ranking(base)
        (OUT / "W" / "ranking.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: r[k] for k in ("found_k2", "found_k4", "agent_pair_ranks", "spearman_s_vs_dla")}))
        return 0
    e = engine(threads=a.threads)
    U = E1.unknown_set(e.tok)["ids"]
    if a.cmd == "means":
        print(stage_means(e, base))
    elif a.cmd == "find":
        print(stage_find(e, base, U))
    elif a.cmd == "dla":
        print(stage_dla(e, base, U))
    elif a.cmd == "sanity":
        print(stage_sanity(e, base, U, a.limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
