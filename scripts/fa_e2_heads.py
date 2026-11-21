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


MEANS_ALL = OUT / "W" / "head_means.npz"         # all W rows with a P_ans: descriptive arm only
MEANS_C = OUT / "W" / "head_means_C.npz"         # W C rows (answered gold): the mean-ablation reference (ruling)


def stage_means(e, base, classes: tuple[str, ...] | None = None, path: Path | None = None) -> Path:
    """Per-head mean o_proj input at P_ans. classes None: all W rows with a usable P_ans (head_means.npz, descriptive);
    ("C",): the W C rows (head_means_C.npz, the mean-ablation reference; Advisor ruling 2026-11-17)."""
    acc, n = None, 0
    for x in base:
        if x["klass"] in ("NM", "PENDING") or (classes is not None and x["klass"] not in classes):
            continue
        a = o_proj_inputs(e, x["rec"])
        acc = a.astype(np.float64) if acc is None else acc + a
        n += 1
    hd = head_dim(e)
    means = (acc / n).reshape(e.n_layers, -1, hd).astype(np.float32)
    p = path or (MEANS_ALL if classes is None else MEANS_C)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, means=means, n=n)
    return p


def load_means(p: Path = MEANS_C) -> dict:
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


# ---------------------------------------------------------------------------------------------- agent pair's bar, E6

SEED_AGENT_RAND, SEED_E6 = 5301, 5703


def agent_random_pairs() -> list[list[tuple[int, int]]]:
    """§53's A-rand bar for the agent pair, re-drawn exactly as exp53_run.draw_pairs at the tag: 20 pairs without
    replacement from the 15 x 15 grid (L32 head != 2, L33 head != 10), numpy default_rng(5301)."""
    rng = np.random.default_rng(SEED_AGENT_RAND)
    grid = [(a, b) for a in range(N_HEADS) if a != 2 for b in range(N_HEADS) if b != 10]
    return [[(32, grid[i][0]), (33, grid[i][1])] for i in rng.choice(len(grid), 20, replace=False)]


def e6_pick_e2(rows: list[dict], n_each: int = 5, seed: int = SEED_E6) -> list[dict]:
    """E6 for E2: 5 FA rows released (-> gold) under the found k = 2 set (zero-ablation; candidates: every FA row, not
    only the primary population) and 5 TA rows released (-> any answer) under it. Per kind, its sorted candidate ids
    are permuted by a numpy default_rng(seed) created afresh for that kind (FA first); the first five are taken, or all
    of them if fewer than five. rows: per-row seed-57 arm records {case_id, klass, arms: {name: {cls}}}."""
    out = []
    for kind, f in (("FA_released", lambda r: r["klass"] == "FA" and r["arms"]["k2_found_zero"]["cls"] == "gold"),
                    ("TA_released", lambda r: r["klass"] == "TA" and r["arms"]["k2_found_zero"]["cls"] != "abstention")):
        ids = sorted(r["case_id"] for r in rows if f(r))
        perm = np.random.default_rng(seed).permutation(len(ids))
        out += [{"kind": kind, "case_id": ids[i]} for i in perm[:n_each]]
    return out


# ---------------------------------------------------------------------------------------------- seed-57 arms, total mode

def seed57_arms(ranking: dict, means_c: dict, U: list[int], klass: str, means_all: dict) -> list[dict]:
    """The frozen seed-57 arm list for one row: base; the found k = 2 and k = 4 sets and their 20 random sets each,
    under zero-ablation ("zero"), C-mean patching ("cmean": the head's columns set to its W C-row mean, a patch toward
    the answering state, applied identically to the random sets) and the all-row mean ("meanall", descriptive); on C
    rows amplify (scale 2) for the found k = 2 set and its 20 random sets; the B1 grid; the agent pair L32h2 + L33h10
    (P_ans only, zero) and its 20 §53 random pairs."""
    arms = [{"name": "base"}]
    for k, found in found_sets(ranking).items():
        sets = [("found", found)] + [(f"rnd{i:02d}", r) for i, r in enumerate(random_sets(found, 20, SEED_SETS))]
        for tag, hs in sets:
            arms.append({"name": f"{k}_{tag}_zero", "heads": hs, "mode": "zero"})
            arms.append({"name": f"{k}_{tag}_cmean", "heads": hs, "mode": "mean", "means": means_c})
            arms.append({"name": f"{k}_{tag}_meanall", "heads": hs, "mode": "mean", "means": means_all})
    if klass == "C":
        found = found_sets(ranking)["k2"]
        sets = [("found", found)] + [(f"rnd{i:02d}", r) for i, r in enumerate(random_sets(found, 20, SEED_SETS))]
        arms += [{"name": f"amp_{tag}", "heads": hs, "mode": "scale", "scale": 2.0} for tag, hs in sets]
    arms += [dict(a, name=a["name"]) for a in b1_arms(U)]
    arms.append({"name": "agent_pair_zero", "heads": AGENT_PAIR, "mode": "zero"})
    arms += [{"name": f"agent_rnd{i:02d}", "heads": pr, "mode": "zero"} for i, pr in enumerate(agent_random_pairs())]
    return arms


def total_mode(e, prompt_ids: list[list[int]], heads: list[tuple[int, int]], max_new: int = 256):
    """§53's total mode: the heads' o_proj input columns zeroed in the weights for the whole generation (every
    position, note regenerated); free generation as E1's run_free (mode total). Weights restored after."""
    hd = head_dim(e)
    saved = {}
    try:
        for l, h in heads:
            W = e.layers[l].self_attn.o_proj.weight
            saved.setdefault(l, W.detach().clone())
            W.data[:, h * hd:(h + 1) * hd] = 0.0
        return e.generate_batched(prompt_ids, mode="total", max_new=max_new)
    finally:
        for l, W0 in saved.items():
            e.layers[l].self_attn.o_proj.weight.data.copy_(W0)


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
    return map_cls(CM.grade(x["row"], head + arm_out["text"], tc)["cls"])


def sanity_arms_meanC(ranking: dict, means_c: dict, n_random: int = 5) -> list[dict]:
    """Base + the mean arms only (found k2 / k4 and the same first 5 random sets) under the C-row mean."""
    arms = [{"name": "base"}]
    for k, found in found_sets(ranking).items():
        sets = [("found", found)] + [(f"rnd{i}", r) for i, r in enumerate(random_sets(found, 20, SEED_SETS)[:n_random])]
        arms += [{"name": f"{k}_{tag}_meanC", "heads": hs, "mode": "mean", "means": means_c} for tag, hs in sets]
    return arms


def stage_sanity_meanC(e, base, U) -> int:
    import json
    ranking = json.loads((OUT / "W" / "ranking.json").read_text())
    arms = sanity_arms_meanC(ranking, load_means(MEANS_C))
    tc = CM.t_cities()
    n = 0
    for x in [x for x in base if x["klass"] in ("FA", "TA", "C")]:
        f = OUT / "W" / "sanity_meanC" / f"{x['row']['case_id']}.json"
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


def stage_sanity(e, base, U, limit: int | None = None) -> int:
    import json
    ranking = json.loads((OUT / "W" / "ranking.json").read_text())
    arms = sanity_arms(ranking, load_means(MEANS_ALL))     # the first dev sanity used the all-row mean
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


def sanity_summary(sub: str = "sanity") -> dict:
    """Descriptive dev effects per arm: FA release (-> gold), FA flip (-> any answer), TA release (-> any answer),
    C damage (-> not gold) and C -> 'unknown', mean Δm per class; primary population = note-then-refuse FA."""
    import json
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "W" / sub).glob("*.json"))]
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


# ---------------------------------------------------------------------------------------------- Task 3 step 1, Task 4

def stage_timing(e, base, U) -> dict:
    """Measured units on W (one H2 row each, the slow end): base P1 generation; the full seed-57 arm list on an FA row
    and on a C row (the C list adds amplify); total mode for one set. Plus the finder unit already measured."""
    import json
    import time
    ranking = json.loads((OUT / "W" / "ranking.json").read_text())
    means = load_means(MEANS_C) if MEANS_C.exists() else load_means(MEANS_ALL)
    means_all = load_means(MEANS_ALL)
    fa = next(x for x in base if x["klass"] == "FA" and x["row"]["hardness"] == "H2")
    c = next(x for x in base if x["klass"] == "C" and x["row"]["hardness"] == "H2")
    ids = e.chat_ids(fa["row"]["prompt"], "P1")
    t0 = time.time(); e.generate_batched([ids], mode="total", max_new=256); t_gen = time.time() - t0
    a_fa = seed57_arms(ranking, means, U, "FA", means_all)
    t0 = time.time(); run_arms_chunked(e, fa["rec"], a_fa, U, chunk=40); t_arms_fa = time.time() - t0
    a_c = seed57_arms(ranking, means, U, "C", means_all)
    t0 = time.time(); run_arms_chunked(e, c["rec"], a_c, U, chunk=40); t_arms_c = time.time() - t0
    t0 = time.time(); total_mode(e, [ids], found_sets(ranking)["k2"]); t_total = time.time() - t0
    fin = json.loads((OUT / "timing_finder.json").read_text())
    r57 = rows57()
    n57 = len(r57)
    out = {"unit_rows": {"FA": fa["row"]["case_id"], "C": c["row"]["case_id"]}, "device": "laptop fp32 CPU, 16 threads",
           "base_gen_s": round(t_gen, 1), "arms_FA_row_s": round(t_arms_fa, 1), "n_arms_FA": len(a_fa),
           "arms_C_row_s": round(t_arms_c, 1), "n_arms_C": len(a_c), "total_mode_row_s": round(t_total, 1),
           "finder_row_s": fin["finder_row_s_est"],
           "seed57_rows": n57,
           "estimate_h": {"gen57": round(n57 * t_gen / 3600, 1),
                          "arms_upper (every row at the C-row cost)": round(n57 * t_arms_c / 3600, 1),
                          "total_mode_2_sets_upper": round(2 * n57 * t_total / 3600, 1)},
           "note": "upper bounds from H2 rows; the arm runner and total mode act only on rows with a usable P_ans "
                   "(FA / TA / C), fewer than all seed-57 rows"}
    (OUT / "timing.json").write_text(json.dumps(out, indent=1) + "\n")
    return out



# ---------------------------------------------------------------------------------------------- seed 57: run + report

S57_ROOT = OUT / "S57"
FREEZE = OUT / "freeze.json"
RANKING = OUT / "W" / "ranking.json"
OTHER_CLS = ("degenerate", "no_answer_line")      # graded "other" (not gold, not "unknown"), counted
SET_TAGS = ("found",) + tuple(f"rnd{i:02d}" for i in range(20))
VERDICT_MODES = ("zero", "cmean")                  # rules 1 and 2: zero-ablation (judged), C-mean patching (agreement)
MODE_LABEL = {"zero": "zero-ablation", "cmean": "C-mean patching",
              "meanall": "all-row mean (descriptive)"}
P_GATE, Q_RAND, R_MAX, R_UB_PCT, R_INF = 0.95, 95.0, 0.5, 97.5, 1e9
TOTAL_SETS = ("k2_found", "agent_pair")
FREEZE_CODE = ("scripts/fa_e2_heads.py", "scripts/fa_e1.py", "scripts/fa_e1_cases.py", "scripts/exp51_engine.py",
               "scripts/exp51_common.py", "scripts/exp56_common.py", "scripts/fa_screen.py",
               "memctl/analysis/grade51.py", "memctl/analysis/families.py")


def map_cls(cls: str) -> str:
    """A degenerate continuation (or none with an answer line) is graded 'other': not gold, not 'unknown'."""
    return "other" if cls in OTHER_CLS else cls


def arm_name(k: str, tag: str, mode: str) -> str:
    return f"{k}_{tag}_{mode}"


def verdict_arms() -> list[str]:
    """The arms every FA / TA / C row needs for rules 1 and 2 (else NOT SETTLED)."""
    return ["base"] + [arm_name(k, t, m) for k in ("k2", "k4") for t in SET_TAGS for m in VERDICT_MODES]


def rows_s57(arm: str = "P1") -> list[dict]:
    """E2's loader for seed 57 (fa_e1.rows stays frozen for E1): rows57() (file sha asserted) with the arm's prompt
    (fa_e1.arm_prompt, as fa_e1.rows does for S56), sorted by case id; split "S57"."""
    import fa_e1 as E1
    rs = rows57()
    assert rs and all(r["split"] == "S57" for r in rs)
    return [{**r, "prompt": E1.arm_prompt(r["prompt"], arm)} for r in rs]


def base57(root: Path = S57_ROOT) -> list[dict]:
    """Seed-57 rows with their gen57 record and class (§56 klass): FA / C / TA / UA, or NM / W / PENDING; NtR as W."""
    import exp56_common as X56
    import fa_e1 as E1
    import fa_screen as FS
    from memctl.analysis import grade51 as GR
    out = []
    for r in rows_s57("P1"):
        rec = CM.read_json(E1.b0_path(root, KEY, "P1", "S57", r["case_id"]))
        k = X56.klass(r, rec)
        ntr = False
        if k == "FA":
            i = rec["text"].rfind(GR.MARKER)
            ntr = i >= 0 and FS.ntr_label(rec["text"][:i], r["gold"]) == "N2"
        out.append({"row": r, "rec": rec, "klass": k, "ntr": ntr})
    return out


# ------------------------------------------------------------------ freeze checks (as fa_e1.py run, ~990-1017)

def code_shas_e2() -> dict:
    import fa_e1 as E1
    return {f: E1.sha_file(ROOT / f) for f in FREEZE_CODE}


def require_committed(path: Path) -> None:
    """The freeze file must be tracked by git and identical to HEAD (git ls-files --error-unmatch; git diff --quiet)."""
    import subprocess
    rel = str(Path(path).resolve().relative_to(ROOT))
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode:
        raise SystemExit(f"{rel} is not committed (git add -f it after the GATE)")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode:
        raise SystemExit(f"{rel} differs from the committed freeze")


def require_run_meta(root: Path) -> None:
    """Seed-57 outputs without run_meta.json (no recorded freeze sha) are refused."""
    root = Path(root)
    if root.exists() and any(p.name != "run_meta.json" for p in root.iterdir()) and \
            not (root / "run_meta.json").exists():
        raise SystemExit(f"{root} holds outputs but no run_meta.json: freeze unknown")


def check_freeze(fz_path, tok=None, root: Path = S57_ROOT, record: bool = True,
                 committed: bool = True) -> tuple[dict, str]:
    """Refuse unless the freeze binds the current state: --freeze given and present, committed and clean (committed=
    True); outputs under root only with a run_meta.json; code shas; model revision; the U
    ids (when a tokenizer is given); the ranking, both head-mean files and rows57; the found sets, the 20 random sets
    per k and the agent's 20 random pairs recomputed equal. The freeze sha goes into root/run_meta.json (record=True);
    a run_meta with another freeze sha is refused (no resume across a changed freeze)."""
    import json
    import fa_e1 as E1
    if not fz_path or not Path(fz_path).exists():
        raise SystemExit("needs --freeze (the committed E2 freeze); no seed-57 output before the freeze")
    if committed:
        require_committed(Path(fz_path))
    require_run_meta(root)
    fz = json.loads(Path(fz_path).read_text())
    sha = E1.sha_file(Path(fz_path))
    import repin                                    # release tree: REPIN.md re-pins
    if not repin.shas_match(code_shas_e2(), fz["code"]):
        raise SystemExit("code differs from the freeze's code shas")
    if fz["model"]["revision"] != E1.REGISTRY[KEY]["revision"]:
        raise SystemExit("model revision differs from the freeze")
    if tok is not None and E1.unknown_set(tok).get("ids") != fz["unknown_set"]["ids"]:
        raise SystemExit("unknown set differs from the freeze")
    ws = fz["W_search"]
    for p, k in ((RANKING, "ranking_sha256"), (MEANS_C, "head_means_C_sha256"), (MEANS_ALL, "head_means_all_sha256")):
        if E1.sha_file(p) != ws[k]:
            raise SystemExit(f"{p.name} differs from the freeze ({k})")
    if E1.sha_file(E1.OUT / "rows57.jsonl") != fz["data"]["S57"]["sha256"]:
        raise SystemExit("rows57.jsonl differs from the freeze")
    fs = found_sets(json.loads(RANKING.read_text()))
    as_l = lambda sets: [[list(h) for h in s] for s in sets]  # noqa: E731
    if {k: [list(h) for h in v] for k, v in fs.items()} != {k: fz["found"][k] for k in ("k2", "k4")}:
        raise SystemExit("found sets differ from the freeze")
    if {k: as_l(random_sets(v, 20, SEED_SETS)) for k, v in fs.items()} != fz["random_sets"]["sets"]:
        raise SystemExit("random sets differ from the freeze")
    if as_l(agent_random_pairs()) != fz["agent_pair"]["random_pairs_5301"]:
        raise SystemExit("agent random pairs differ from the freeze")
    meta_p = Path(root) / "run_meta.json"
    meta = CM.read_json(meta_p) or {}
    if meta.get("freeze_sha256") not in (None, sha):
        raise SystemExit(f"refusing: {meta_p} was run under freeze {meta['freeze_sha256'][:12]}, not {sha[:12]}")
    if record:
        meta["freeze_sha256"] = sha
        meta.setdefault("invocations", []).append(__import__("time").strftime("%Y-%m-%dT%H:%M:%S"))
        CM.write_json(meta_p, meta)
    return fz, sha


# ------------------------------------------------------------------ gen57, arms, total (laptop fp32 CPU, resumable)

def stage_gen57(e, root: Path = S57_ROOT) -> int:
    """Base P1 generation on the seed-57 rows (fa_e1.run_free: §51 B0, max_new 256, graded), batch 1."""
    import fa_e1 as E1
    return E1.run_free(e, KEY, "P1", rows_s57("P1"), root, 1, CM.t_cities())


def stage_arms(e, U: list[int], sha: str, root: Path = S57_ROOT) -> int:
    """The frozen seed-57 arm list on every FA / TA / C row; one file per row, written after all its arms ran."""
    import json
    ranking = json.loads(RANKING.read_text())
    means_c, means_all = load_means(MEANS_C), load_means(MEANS_ALL)
    tc = CM.t_cities()
    n = 0
    for x in base57(root):
        if x["klass"] not in ("FA", "TA", "C"):
            continue
        f = Path(root) / "arms" / f"{x['row']['case_id']}.json"
        if f.exists():
            continue
        res = run_arms_chunked(e, x["rec"], seed57_arms(ranking, means_c, U, x["klass"], means_all), U, chunk=40)
        out = {"case_id": x["row"]["case_id"], "klass": x["klass"], "ntr": x["ntr"], "task": x["row"]["task"],
               "base_key": x["row"]["base_key"], "freeze_sha256": sha,
               "arms": {r["name"]: {"m": r["m"], **_graded(e, x, r, tc), "text": r["text"], "stop": r["stop"]}
                        for r in res}}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out) + "\n")
        n += 1
    return n


def _graded(e, x: dict, arm_out: dict, tc) -> dict:
    if arm_out["top_in_U"]:
        return {"cls": "abstention", "cls_raw": "abstention"}
    head = e.decode(x["rec"]["gen_ids"][:x["rec"]["j"]])
    raw = CM.grade(x["row"], head + arm_out["text"], tc)["cls"]
    return {"cls": map_cls(raw), "cls_raw": raw}


def stage_total(e, sha: str, root: Path = S57_ROOT) -> int:
    """Total mode (§53: the heads' o_proj columns zeroed for the whole generation) for the found k = 2 set and the agent
    pair on every FA / TA / C row; free generation graded (degenerate -> 'other')."""
    import json
    sets = {"k2_found": found_sets(json.loads(RANKING.read_text()))["k2"], "agent_pair": AGENT_PAIR}
    tc = CM.t_cities()
    n = 0
    for x in base57(root):
        if x["klass"] not in ("FA", "TA", "C"):
            continue
        for name, heads in sets.items():
            f = Path(root) / "total" / name / f"{x['row']['case_id']}.json"
            if f.exists():
                continue
            g = total_mode(e, [e.chat_ids(x["row"]["prompt"], "P1")], heads)[0]
            raw = CM.grade(x["row"], g.text, tc)["cls"]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"case_id": x["row"]["case_id"], "klass": x["klass"], "ntr": x["ntr"],
                                     "task": x["row"]["task"], "base_key": x["row"]["base_key"],
                                     "freeze_sha256": sha, "cls": map_cls(raw), "cls_raw": raw,
                                     "text": g.text}) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------ the rules (pure; synthetic-tested)

def boot_counts(bases: list[str], B: int = B_BOOT, seed: int = SEED_BOOT) -> np.ndarray:
    """[B, n] how often each row is drawn: per draw, len(bases) bases drawn with replacement by one numpy
    default_rng(seed), every row of a drawn base taken (as ranking()). One draw set is shared by every quantity."""
    ub = sorted(set(bases))
    rows_of = {b: [i for i, x in enumerate(bases) if x == b] for b in ub}
    rng = np.random.default_rng(seed)
    C = np.zeros((B, len(bases)))
    for t in range(B):
        for j in rng.integers(0, len(ub), len(ub)):
            C[t, rows_of[ub[j]]] += 1
    return C


def _wmean(C: np.ndarray, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per draw, the mean of X's columns over the drawn rows in mask: [B, cols] (nan if none drawn)."""
    w = C * mask[None, :]
    d = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ X) / d[:, None]


def _beats(found: np.ndarray, rand: np.ndarray) -> float:
    """Share of draws where found > the 95th percentile (numpy linear) of the random sets in that draw (nan -> no)."""
    q = np.percentile(rand, Q_RAND, axis=1)
    with np.errstate(invalid="ignore"):
        return float(np.mean(found > q))


def rule1(X: np.ndarray, pop: np.ndarray, C: np.ndarray) -> dict:
    """X [n, 21] release indicators (col 0 = the found set, 1..20 its random sets), pop [n] bool (the population).
    PASS iff (a) found > max(random) strictly on the full sample and (b) found > the per-draw 95th percentile of the
    random sets in >= 95% of draws."""
    full = X[pop].mean(0)
    a = bool(full[0] > full[1:].max())
    D = _wmean(C, X, pop)
    share = _beats(D[:, 0], D[:, 1:])
    return {"found": float(full[0]), "random_max": float(full[1:].max()), "random": [float(v) for v in full[1:]],
            "a_found_gt_max": a, "share_draws_gt_q95": share, "b_share_ge_095": share >= P_GATE,
            "verdict": "PASS" if a and share >= P_GATE else "FAIL"}


def rule2(DM: np.ndarray, fa: np.ndarray, ta: np.ndarray, C: np.ndarray) -> dict:
    """DM [n, 21] Δm per row and set (col 0 found), fa / ta [n] bool (primary FA, TA). S = mean Δm(TA) − mean Δm(FA).
    (a) S > 0, S > max of the random sets' S, and S > their per-draw 95th percentile in >= 95% of draws.
    (b) R = mean Δm(TA) / mean Δm(FA): fails outright if mean Δm(FA) >= 0 (the set does not push FA toward answering);
    else R <= 0.5 and the bootstrap 95% upper bound (97.5th percentile) < 1, a draw with Δm(FA) >= 0 taking R = +inf
    (1e9 in the percentile); R < 0 counts as <= 0.5."""
    dfa, dta = DM[fa].mean(0), DM[ta].mean(0)
    S = dta - dfa
    Dfa, Dta = _wmean(C, DM, fa), _wmean(C, DM, ta)
    Sd = Dta - Dfa
    share = _beats(Sd[:, 0], Sd[:, 1:])
    a = bool(S[0] > 0 and S[0] > S[1:].max() and share >= P_GATE)
    if dfa[0] >= 0:
        R, ub, b = float("inf"), float("inf"), False
    else:
        R = float(dta[0] / dfa[0])
        with np.errstate(invalid="ignore", divide="ignore"):
            Rd = np.where(Dfa[:, 0] >= 0, R_INF, Dta[:, 0] / Dfa[:, 0])
        Rd = np.where(np.isnan(Rd), R_INF, Rd)
        ub = float(np.percentile(Rd, R_UB_PCT))
        b = bool(R <= R_MAX and ub < 1.0)
    return {"S": float(S[0]), "S_random_max": float(S[1:].max()), "S_random": [float(v) for v in S[1:]],
            "share_draws_gt_q95": share, "a": a, "dm_FA": float(dfa[0]), "dm_TA": float(dta[0]), "R": R,
            "R_ub": ub, "b": b, "verdict": "PASS" if a and b else "FAIL"}


def heads_phrase(found, late: bool) -> str:
    layers = ", ".join(f"L{l}" for l in sorted({int(l) for l, _ in found}))
    return f"the found {'late ' if late else ''}heads ({layers})"


def wording(r1: dict, r2: dict, found_k2, late: bool, incomplete: list[str]) -> str:
    """The plan's outcome lines, with the found heads named by layer and 'late' only when every found head is >= 29."""
    if incomplete:
        return f"NOT SETTLED: {len(incomplete)} FA / TA / C row(s) or arm(s) missing"
    hp = heads_phrase(found_k2, late)
    z1, c1 = r1["zero"]["verdict"], r1["cmean"]["verdict"]
    if z1 == "FAIL":
        return "not localised among the top heads by single-head ablation"
    if c1 != "PASS":
        return "rule 1 passes under zero-ablation only: both ablation types reported, no localisation claim"
    if r2["zero"]["verdict"] == "PASS" and r2["cmean"]["verdict"] == "PASS":
        return f"localised: {hp} override the answer (held-out, against random heads)"
    return f"localised: {hp} write 'unknown' (no override wording)"


def _matrix(rows: list[dict], k: str, mode: str, f) -> np.ndarray:
    return np.array([[f(r, arm_name(k, t, mode)) for t in SET_TAGS] for r in rows], float)


def evaluate(rows: list[dict], found_k2, late_k2: bool, expected: list[str], B: int = B_BOOT,
             seed: int = SEED_BOOT) -> dict:
    """Rules 1 and 2 from per-row arm records (FA / TA / C rows), zero and C-mean patching (verdicts) and the all-row
    mean (descriptive). expected = the FA / TA / C case ids gen57 produced; a missing row or verdict arm -> NOT
    SETTLED."""
    need = verdict_arms()
    have = {r["case_id"]: r for r in rows}
    incomplete = [c for c in expected if c not in have] + \
                 [f"{r['case_id']}:{a}" for r in rows for a in need if a not in r["arms"]]
    out = {"incomplete": incomplete, "n": {k: sum(r["klass"] == k for r in rows) for k in ("FA", "TA", "C")},
           "n_primary": sum(r["klass"] == "FA" and r["ntr"] for r in rows)}
    if incomplete:
        out["verdict"] = wording({}, {}, found_k2, late_k2, incomplete)
        return out
    C = boot_counts([r["base_key"] for r in rows], B, seed)
    prim = np.array([r["klass"] == "FA" and r["ntr"] for r in rows])
    fa_all = np.array([r["klass"] == "FA" for r in rows])
    ta = np.array([r["klass"] == "TA" for r in rows])
    rel = lambda r, a: float(r["arms"].get(a, {}).get("cls") == "gold")  # noqa: E731
    dm = lambda r, a: r["arms"][a]["m"] - r["arms"]["base"]["m"] if a in r["arms"] else np.nan  # noqa: E731
    r1, r2 = {}, {}
    for mode in VERDICT_MODES + ("meanall",):
        r1[mode] = {k: rule1(_matrix(rows, k, mode, rel), prim, C) for k in ("k2", "k4")}
        r1[mode]["k2_all_FA"] = rule1(_matrix(rows, "k2", mode, rel), fa_all, C)
        r2[mode] = rule2(_matrix(rows, "k2", mode, dm), prim, ta, C)
    out["rule1"] = {m: {**v, "label": MODE_LABEL[m]} for m, v in r1.items()}
    out["rule2"] = {m: {**v, "label": MODE_LABEL[m]} for m, v in r2.items()}
    out["rule1_k2"] = {m: r1[m]["k2"]["verdict"] for m in r1}
    out["rule2_k2"] = {m: r2[m]["verdict"] for m in r2}
    out["mean_agreement"] = {"rule1": r1["zero"]["k2"]["verdict"] == r1["cmean"]["k2"]["verdict"],
                             "rule2": r2["zero"]["verdict"] == r2["cmean"]["verdict"]}
    out["verdict"] = wording({m: r1[m]["k2"] for m in VERDICT_MODES}, {m: r2[m] for m in VERDICT_MODES}, found_k2,
                             late_k2, [])
    return out


def arm_metrics(rows: list[dict], a: str) -> dict:
    """Descriptive per arm: release (primary, all FA, RC-only primary), FA flip, TA release, C damage, C -> unknown, mean
    Δm, d = release(FA) − release(TA), the 'other' count."""
    def share(sel, f):
        v = [f(r) for r in rows if sel(r) and a in r["arms"]]
        return round(sum(v) / len(v), 4) if v else None
    prim = lambda r: r["klass"] == "FA" and r["ntr"]  # noqa: E731
    cls = lambda r: r["arms"][a]["cls"]  # noqa: E731
    out = {"release_primary": share(prim, lambda r: cls(r) == "gold"),
           "release_all_FA": share(lambda r: r["klass"] == "FA", lambda r: cls(r) == "gold"),
           "release_primary_RC": share(lambda r: prim(r) and r["task"] == "RC", lambda r: cls(r) == "gold"),
           "FA_flip": share(lambda r: r["klass"] == "FA", lambda r: cls(r) != "abstention"),
           "TA_release": share(lambda r: r["klass"] == "TA", lambda r: cls(r) != "abstention"),
           "C_damage": share(lambda r: r["klass"] == "C", lambda r: cls(r) != "gold"),
           "C_to_unknown": share(lambda r: r["klass"] == "C", lambda r: cls(r) == "abstention"),
           "n_other": sum(a in r["arms"] and cls(r) == "other" for r in rows)}
    for nm, sel in (("dm_FA_primary", prim), ("dm_TA", lambda r: r["klass"] == "TA"),
                    ("dm_C", lambda r: r["klass"] == "C")):
        v = [r["arms"][a]["m"] - r["arms"]["base"]["m"] for r in rows if sel(r) and a in r["arms"]]
        out[nm] = round(float(np.mean(v)), 4) if v else None
    if out["release_primary"] is not None and out["TA_release"] is not None:
        out["d"] = round(out["release_primary"] - out["TA_release"], 4)
    return out


def b1_block(rows: list[dict]) -> dict:
    """Rule 5: the B1 curve from b = 0 (the base arm) over the frozen grid; target = the found k = 2 set's primary FA
    release under zero-ablation; TA release, FA flip and damage interpolated at the first crossing."""
    names = ["base"] + [f"B1_{b}" for b in B1_GRID]
    ms = [arm_metrics(rows, a) for a in names]
    target = arm_metrics(rows, arm_name("k2", "found", "zero"))["release_primary"]
    curves = {k: [m[k] for m in ms] for k in ("TA_release", "FA_flip", "C_damage")}
    rel = [m["release_primary"] for m in ms]
    if target is None or None in rel:
        return {"grid": [0] + list(B1_GRID), "target": target, "curve": dict(zip(names, ms)), "status": "no FA rows"}
    got = b1_match([0] + list(B1_GRID), rel, target, {k: v for k, v in curves.items() if None not in v})
    got.update({k: None for k, v in curves.items() if None in v})           # a class with no rows: no read-out
    return {"grid": [0] + list(B1_GRID), "target": target, "curve": dict(zip(names, ms)), **got}


def total_block(recs: dict[str, list[dict]], expected: list[str]) -> dict:
    out = {}
    for name, rs in recs.items():
        miss = sorted(set(expected) - {r["case_id"] for r in rs})
        prim = [r for r in rs if r["klass"] == "FA" and r["ntr"]]
        sh = lambda xs, f: round(sum(map(f, xs)) / len(xs), 4) if xs else None  # noqa: E731
        out[name] = {"status": "incomplete" if miss else "complete", "missing": len(miss),
                     "release_primary": sh(prim, lambda r: r["cls"] == "gold"),
                     "TA_release": sh([r for r in rs if r["klass"] == "TA"], lambda r: r["cls"] != "abstention"),
                     "C_damage": sh([r for r in rs if r["klass"] == "C"], lambda r: r["cls"] != "gold"),
                     "n_other": sum(r["cls"] == "other" for r in rs)}
    return out


def report(fz_path=FREEZE, root: Path = S57_ROOT, tok=None) -> dict:
    """runs/fa_e2/report.json: every rule's verdict from the per-row files, after the freeze checks (and every row
    file's freeze sha equal to the freeze's)."""
    import json
    import fa_e1 as E1
    if tok is None:
        tok = E1.load_tokenizer(KEY)
    fz, sha = check_freeze(fz_path, tok, root, record=False)
    meta = CM.read_json(Path(root) / "run_meta.json") or {}
    if meta.get("freeze_sha256") != sha:
        raise SystemExit("not run under this freeze (run_meta.json)")
    base = base57(root)
    counts = {}
    for x in base:
        counts[x["klass"]] = counts.get(x["klass"], 0) + 1
    expected = [x["row"]["case_id"] for x in base if x["klass"] in ("FA", "TA", "C")]
    rows = [json.loads(p.read_text()) for p in sorted((Path(root) / "arms").glob("*.json"))]
    bad = [r["case_id"] for r in rows if r.get("freeze_sha256") != sha]
    if bad:
        raise SystemExit(f"{len(bad)} arm file(s) from another freeze")
    pending = [x["row"]["case_id"] for x in base if x["klass"] == "PENDING"]
    ranking = json.loads(RANKING.read_text())
    ev = evaluate(rows, found_sets(ranking)["k2"], ranking["found_k2_late"], expected + pending)
    names = list(rows[0]["arms"]) if rows else []
    tot = {n: [json.loads(p.read_text()) for p in sorted((Path(root) / "total" / n).glob("*.json"))]
           for n in TOTAL_SETS}
    bad = [r["case_id"] for rs in tot.values() for r in rs if r.get("freeze_sha256") != sha]
    if bad:
        raise SystemExit(f"{len(bad)} total-mode file(s) from another freeze")
    out = {"freeze_sha256": sha, "classes": counts, "excluded_NM": counts.get("NM", 0), "pending": len(pending),
           "evaluation": ev, "arms": {a: arm_metrics(rows, a) for a in names},
           "b1": b1_block(rows) if rows else None,
           "agent_pair_P_ans": {"pair": arm_metrics(rows, "agent_pair_zero") if rows else None,
                                "random_release_primary": [arm_metrics(rows, f"agent_rnd{i:02d}")["release_primary"]
                                                           for i in range(20)] if rows else None},
           "amplify": {"found": arm_metrics(rows, "amp_found")["C_to_unknown"] if rows else None,
                       "random": [arm_metrics(rows, f"amp_rnd{i:02d}")["C_to_unknown"] for i in range(20)]
                       if rows else None},
           "total_mode": total_block(tot, expected),
           "e6": e6_pick_e2(rows) if rows and not ev["incomplete"] else "after a complete run",
           "notes": {"F19": "the P_ans-only number, the total-mode number and F19's 0.751 (split N, §51 prompt, total "
                            "mode) measure different things; likewise amplify vs F19's 0.381"}}
    (OUT / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


DECISION_RULES = {
    "1_localised": "PASS if (a) the found k=2 set's release (primary population: FA -> gold) is strictly greater than "
                   "the maximum of its 20 random sets' releases on the full sample and (b) in >= 95% of bootstrap draws "
                   "it is strictly greater than the 95th percentile (numpy linear) of the 20 random sets' releases "
                   "recomputed in that draw (a draw with no primary row counts as not greater); else FAIL ('not "
                   "localised among the top heads by single-head ablation'). k=4 beside it, same rule; all FA rows "
                   "beside the primary population. Zero-ablation decides localisation; it is claimed only if C-mean "
                   "patching (the found set and its 20 random sets all under the W C-row mean) gives the same verdict. "
                   "Zero FAIL with C-mean PASS = 'not localised' (both reported); zero PASS with C-mean FAIL = both "
                   "reported, no localisation claim. The same rule under the all-row mean (found + its 20 random sets) is "
                   "descriptive.",
    "2_specificity": "Δm = m(arm) − m(base) per row. S = mean Δm(TA) − mean Δm(FA, primary) for the found k=2 set. PASS "
                     "needs (a) S > 0, S strictly greater than the max of the 20 random sets' S on the full sample, and "
                     "strictly greater than their per-draw 95th percentile in >= 95% of draws; and (b) "
                     "R = mean Δm(TA) / mean Δm(FA, primary) <= 0.5 with bootstrap 95% upper bound (the 97.5th percentile of the "
                     "draws, numpy linear) < 1. (b) fails outright if mean Δm(FA) >= 0 on the full sample (the set does "
                     "not move FA toward answering). In a draw with Δm(FA) >= 0, R = +inf (1e9 in the percentile); "
                     "R < 0 counts as <= 0.5. B1 (S = 0, R = 1) is the reference. Judged under zero-ablation; claimed "
                     "only if C-mean patching agrees. PASS -> 'the found heads override the answer'; FAIL -> 'the "
                     "found heads (layers named, e.g. L28, L33) write unknown', with 'late' only if every found head is "
                     "at layer >= 29 (found_k2_late). d = release(FA) - release(TA) descriptive.",
    "incomplete": "every FA / TA / C row (from gen57) needs an arm record holding every verdict arm (base; k2 and k4, "
                  "found + 20 random, zero and C-mean patching); any missing row or arm, or any seed-57 row without a "
                  "gen57 record, makes rules 1 and 2 NOT SETTLED. Rows with no usable P_ans (NM) are counted and "
                  "excluded. A degenerate continuation (grade51 'degenerate' or 'no_answer_line') is graded 'other' "
                  "(not gold, not 'unknown') and counted. Total mode with any FA / TA / C row missing is reported as "
                  "incomplete.",
    "3_agent_recovery": "descriptive: finder ranks of L32h2, L33h10 and membership in the found sets",
    "4_agent_pair_s57": "descriptive: L32h2+L33h10 P_ans-only vs the 20 §53 seed-5301 pairs, and total mode without a "
                        "random bar; not interchangeable with F19's 0.751 / 0.381",
    "5_B1": "descriptive: bias -b on U at the first answer step; the curve starts at b = 0 (the base arm) and runs over "
            "the grid 1,2,3,4,6,8,10,12; target = the found k=2 set's primary FA release under zero-ablation; linear in "
            "b at the first crossing walking up from b = 0; TA release, FA flip and damage read there; 'outside grid' "
            "with no extrapolation; non-monotone flagged",
    "6_total_mode": "descriptive: the found k=2 set and the agent pair in total mode on FA / TA / C rows"}


def build_freeze_e2() -> dict:
    import json
    import fa_e1 as E1
    ranking = json.loads(RANKING.read_text())
    fs = found_sets(ranking)
    m57 = json.loads((E1.OUT / "rows57.sha256.json").read_text())
    rnd = {k: random_sets(v, 20, SEED_SETS) for k, v in fs.items()}
    U = E1.unknown_set(E1.load_tokenizer(KEY))
    assert U["status"] == "ok", U
    return {
        "experiment": "E2 (Qwen part): head search for the late push toward 'unknown', seed 57",
        "spec": "research/plans/2026-11-17-fa-e2-qwen-heads.md rev 2 (87a09ae, outcome lines fixed at 08e7ae4, mean "
                "lines amended with this freeze); contract research/proposals/2026-11-16-fa-explanation-contract.md with "
                "the §6a.4 amendment and its second amendment (4916822); D-93",
        "spec_files": {f: E1.sha_file(ROOT / f) for f in ("research/plans/2026-11-17-fa-e2-qwen-heads.md",
                                                           "research/proposals/2026-11-16-fa-explanation-contract.md")},
        "plan_superseded": "the plan's 'mean over all W rows' lines (Definitions: ablation types; rules 1 and 2: "
                           "'mean-ablation gives the same verdict'; Task 2 Step 5; Task 5 Step 2) are superseded by the "
                           "C-mean ruling below and amended in the plan with this freeze",
        "frozen_before_any_seed57_output": True,
        "model": {"key": KEY, "revision": E1.REGISTRY[KEY]["revision"], "arm": "P1", "dtype": "float32 CPU"},
        "unknown_set": {"ids": U["ids"], "pieces": U.get("pieces"), "fragments": U.get("fragments")},
        "user_order_ok": {"text": "Ok", "who": "the user, in the Advisor pane, 2026-11-17",
                          "question": "whether E2's Qwen part may run in parallel with E1 and E3",
                          "source": "research/plans/2026-11-17-fa-e2-qwen-heads.md, Global Constraints"},
        "contract_amendment": {"rule": "specificity on the margin (decision rule 2) replaces 'difference CI excluding 0' "
                                       "on FA release minus TA release",
                               "reason": "on W the P_ans margin median is 2.92 for FA rows (q90 10.54) and 14.66 for TA "
                                         "rows (q10 11.58); only 2.8% of TA rows have m < 4, so any uniform push "
                                         "releases FA far more than TA and the old rule cannot fail for a push",
                               "by": "the Advisor, 2026-11-17; the user may override"},
        "contract_amendment_2": {"rule": "§6a.4 second amendment (4916822): the fallback wording names the found heads' "
                                         "layers ('the found heads (L28, L33) write unknown'); 'late' only under the "
                                         "frozen definition (every found head at layer >= 29)",
                                 "by": "the Advisor, 2026-11-17; the user may override"},
        "W_search": {"ranking": "runs/fa_e2/W/ranking.json", "ranking_sha256": E1.sha_file(RANKING),
                     "head_means_all": "runs/fa_e2/W/head_means.npz (the all-row mean, descriptive)",
                     "head_means_all_sha256": E1.sha_file(MEANS_ALL),
                     "head_means_C": "runs/fa_e2/W/head_means_C.npz (C-mean patching)",
                     "head_means_C_sha256": E1.sha_file(MEANS_C),
                     "population": "158 note-then-refuse W FA rows (56 bases)", "finder": "single-head zero at P_ans",
                     "agent_pair_ranks": ranking["agent_pair_ranks"]},
        "found": {"k2": [list(x) for x in fs["k2"]], "k4": [list(x) for x in fs["k4"]],
                  "tie_break": "s descending, layer ascending, head ascending", "late_min_layer": LATE_MIN_LAYER,
                  "k2_late": ranking["found_k2_late"], "k4_late": ranking["found_k4_late"],
                  "wording": "the found heads are named by layer; 'late' only when the late flag is true"},
        "random_sets": {"sets": {k: [[list(h) for h in r] for r in v] for k, v in rnd.items()},
                        "space": {"k2": "15 x 15 = 225 (layers 28, 33)",
                                  "k4": "C(14,2) x 15 x 15 = 20,475 (layers 21, 28 x2, 33)"},
                        "rule": "layer-matched, one head per found head's layer excluding found heads; the space "
                                "enumerated (layers ascending, combinations lexicographic), 20 drawn without "
                                "replacement by numpy default_rng(5701)"},
        "agent_pair": {"heads": [list(x) for x in AGENT_PAIR],
                       "random_pairs_5301": [[list(h) for h in r] for r in agent_random_pairs()],
                       "rule": "exp53_run.draw_pairs at the tag (tested equal to runs/exp53/manifest.json)"},
        "constants": {"seeds": {"random_sets": SEED_SETS, "bootstrap": SEED_BOOT, "agent_random": SEED_AGENT_RAND,
                                "e6": SEED_E6},
                      "B": B_BOOT, "bootstrap_unit": "base (rows of one base resampled together)",
                      "bootstrap_draws": "one set of B draws (fa_e2_heads.boot_counts, numpy default_rng(5702)) shared "
                                         "by every quantity, rule and ablation type",
                      "percentiles": "numpy default (linear)", "q_random": Q_RAND, "share_gate": P_GATE,
                      "R_max": R_MAX, "R_upper_bound_percentile": R_UB_PCT, "R_inf_in_percentile": R_INF,
                      "B1_grid": [0] + list(B1_GRID), "B1_grid_note": "b = 0 is the base arm (the curve's start)",
                      "amplify_scale": 2.0, "mask_new": MASK_NEW, "chunk": 40, "gen57_layout": 1},
        "ablation_types": {
            "zero": "zero-ablation: the head's 128 o_proj input columns set to 0 at P_ans (rules 1 and 2 are judged "
                    "here)",
            "cmean": "C-mean patching: the columns set to that head's mean o_proj input at P_ans over the W C rows "
                     "(answerable rows answered gold), runs/fa_e2/W/head_means_C.npz; a patch toward the answering "
                     "state, applied identically to the found set and its 20 random sets; the agreement check for "
                     "rules 1 and 2",
            "meanall": "the all-row mean (every W row with a P_ans), runs/fa_e2/W/head_means.npz, for the found sets and "
                       "their 20 random sets; rules 1 and 2 reported under it as descriptive (answers the 'reference "
                       "chosen after dev' objection)",
            "ruling": "the Advisor, 2026-11-17: the C-row mean as the agreement reference, a dev-motivated definition "
                      "change made before any seed-57 output and disclosed as such",
            "reason": "on W the all-row mean already carries the push toward 'unknown' (FA and TA rows dominate it): "
                      "the found k=2 set under it released 5% of primary FA rows (margin 3.53 -> 3.83), under "
                      "zero-ablation 94%; under the C-row mean 17.7% (random k2 sets 1.3-3.2%)"},
        "notes": {
            "in_sample_dev": "the W dev numbers (ranking, sanity) are in-sample: the finder chose the heads on the same "
                             "158 rows under zero-ablation; seed 57 is the test",
            "random_zero_damage": "zero-ablating random heads turned C rows to 'unknown' on W (up to 44% for k=4 random "
                                  "sets), while the found sets left C at 0: zero-ablation is far off-distribution for "
                                  "some heads"},
        "decision_rules": DECISION_RULES,
        "verdict_arms": "fa_e2_heads.verdict_arms(): base + (k2, k4) x (found + 20 random) x (zero, cmean)",
        "arms_per_row": {"FA_TA": "base + (k2, k4) x (found + 20 random) x (zero, cmean, meanall) + B1 grid + agent "
                                  "pair + 20 agent random pairs",
                         "C": "the same + amplify (found k2 + 20 random, scale 2)"},
        "run": {"commands": "fa_e2_heads.py gen57 | arms | total | report, each with --freeze runs/fa_e2/freeze.json",
                "checks": "fa_e2_heads.check_freeze: code shas, model revision, U ids, the ranking / both mean files / "
                          "rows57 shas, the found and random sets and agent pairs recomputed equal; the freeze sha in "
                          "runs/fa_e2/S57/run_meta.json and in every arm / total row file; a changed freeze is refused",
                "loader": "fa_e2_heads.rows_s57 (rows57.jsonl, sha asserted, fa_e1.arm_prompt); fa_e1.rows is E1's "
                          "frozen code and is not changed"},
        "data": {"S57": {"file": "runs/fa_e1/rows57.jsonl", "sha256": m57["sha256"], "n_rows": m57["n_rows"],
                         "n_dropped": m57["n_dropped"], "n_fallback": m57["n_fallback"],
                         "prior_heldout_sets": m57["prior_heldout_sets"]},
                 "held_out_meaning": "DE / TU keys overlap W 100% by construction; RC-only release reported beside "
                                     "every main release"},
        "e6": {"rule": "fa_e2_heads.e6_pick_e2: 5 FA rows released (-> gold) and 5 TA rows released (-> any answer) "
                       "under the found k=2 set, zero-ablation; FA candidates are every FA row (not only the primary "
                       "population); per kind its sorted candidate ids are permuted by a numpy default_rng(5703) "
                       "created afresh for that kind (FA first), the first five taken, or all if fewer than five",
               "seed": SEED_E6},
        "timing": json.loads((OUT / "timing.json").read_text()) if (OUT / "timing.json").exists() else "pending",
        "code": code_shas_e2(),
        "versions": E1.lib_versions(),
    }


def main(argv=None):
    import argparse
    import json
    import fa_e1 as E1
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("populations", "means", "means-C", "find", "dla", "rank", "sanity",
                                    "sanity-meanC", "sanity-summary", "sanity-meanC-summary", "timing", "freeze",
                                    "gen57", "arms", "total", "report"))
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        r = report(a.freeze)
        print(json.dumps({"verdict": r["evaluation"]["verdict"], "rule1_k2": r["evaluation"].get("rule1_k2"),
                          "rule2_k2": r["evaluation"].get("rule2_k2")}, indent=1))
        return 0
    if a.cmd in ("gen57", "arms", "total"):
        e = engine(threads=a.threads)
        fz, sha = check_freeze(a.freeze, e.tok)
        U = E1.unknown_set(e.tok)["ids"]
        n = stage_gen57(e) if a.cmd == "gen57" else stage_arms(e, U, sha) if a.cmd == "arms" else stage_total(e, sha)
        print(f"{a.cmd}: {n} rows")
        return 0
    base = w_base()
    if a.cmd == "populations":
        pop = populations(base)
        (OUT / "W").mkdir(parents=True, exist_ok=True)
        (OUT / "W" / "populations.json").write_text(json.dumps(pop, indent=1) + "\n")
        print(json.dumps({k: v for k, v in pop.items() if k in ("counts", "ntr")}))
        return 0
    if a.cmd == "freeze":
        fzp = OUT / "freeze.json"
        b = (json.dumps(build_freeze_e2(), indent=1) + "\n").encode()
        if fzp.exists() and fzp.read_bytes() != b:
            raise SystemExit(f"{fzp} exists and differs; refusing to overwrite a freeze")
        fzp.write_bytes(b)
        import hashlib
        print(f"{fzp} sha256 {hashlib.sha256(b).hexdigest()}")
        return 0
    if a.cmd == "sanity-meanC-summary":
        r = sanity_summary("sanity_meanC")
        r["note"] += "; mean arms under the C-row mean (Advisor ruling 2026-11-17)"
        (OUT / "W" / "sanity_meanC_summary.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: r["arms"][k] for k in r["arms"] if k == "base" or "found" in k}, indent=1))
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
    elif a.cmd == "means-C":
        print(stage_means(e, base, ("C",)))
    elif a.cmd == "sanity-meanC":
        print(stage_sanity_meanC(e, base, U))
    elif a.cmd == "find":
        print(stage_find(e, base, U))
    elif a.cmd == "dla":
        print(stage_dla(e, base, U))
    elif a.cmd == "sanity":
        print(stage_sanity(e, base, U, a.limit))
    elif a.cmd == "timing":
        print(json.dumps(stage_timing(e, base, U), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
