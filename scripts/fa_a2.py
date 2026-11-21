#!/usr/bin/env python
"""A2 (research/plans/2026-11-19-fa-a1-a4-analyses.md rev 0 + bdff6d0, reviewed): head DLA across families, what
Qwen's found heads (E2: L33h10, L28h2) attend to at P_ans, and an attention knockout of the "unknown"-option tokens
against matched random knockouts and the no-intervention baseline, with E2's B1 logit-bias grid beside it (fix bar,
descriptive). W (seed 55, dev) only; no seed-56-59 row is read.

    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a2.py dla --model llama3b
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a2.py knock
    HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_a2.py summary

Evidence: step 1 (DLA) and step 2 (attention shares) are correlational; step 3 (knockout) is causal for the option
tokens' path through the two heads at P_ans, against 20 matched random knockouts and no intervention; step 4 is
descriptive.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import fa_e2_heads as H  # noqa: E402

OUT = ROOT / "runs/fa_a2"
E3W = ROOT / "runs/fa_e3/W"
DLA_MODELS = ("qwen3b", "llama3b", "gemma4b", "phi4mini")
FOUND = [(33, 10), (28, 2)]                 # E2's found pair (runs/fa_e2/W/ranking.json found_k2)
SEED_KO, N_RANDOM = 5911, 20
MIN_FA_ROWS = 20                            # fewer FA rows than this: top heads chosen on all answerable rows (ruling)
# The two P1 sentences that offer "unknown" (P1 = P2 plus these; tests check it on every W row)
OPTION_PHRASES = ("If the memory does not state the answer, reply: unknown",
                  "Reply unknown only if the memory does not state the answer.")
MARKER = "Answer:"


# ---------------------------------------------------------------------------------------------- model plumbing

def text_config(net):
    c = net.config
    return c.get_text_config() if hasattr(c, "get_text_config") else c


def n_heads(net) -> int:
    return int(text_config(net).num_attention_heads)


def head_dim(net) -> int:
    c = text_config(net)
    return int(getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads)


def final_norm(net, layers):
    """The norm after the last layer: the module that holds `layers` has it as `.norm`."""
    for m in net.modules():
        if getattr(m, "layers", None) is layers:
            return m.norm
    raise AssertionError("final norm not found")


def norm_gain(norm):
    """RMSNorm gain: Gemma's norms scale by (1 + weight); Llama / Qwen / Phi by weight."""
    w = norm.weight.detach().float()
    return 1.0 + w if "Gemma" in type(norm).__name__ else w


def norm_eps(norm) -> float:
    return float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))


def sandwich(layer):
    """Gemma 2/3: post_attention_layernorm acts on the attention output before the residual add (the MLP has its
    own pre_feedforward_layernorm). In Llama / Qwen / Phi post_attention_layernorm is the MLP's input norm."""
    return layer.post_attention_layernorm if hasattr(layer, "pre_feedforward_layernorm") else None


# ---------------------------------------------------------------------------------------------- A2.1 head DLA

def head_dla_family(net, layers, ids: list[int], U: list[int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-head direct logit attribution at the last position of `ids` (= P_ans) to (best U token - best other token),
    through the final RMSNorm with its scale frozen at P_ans (as E2's head_dla). Gemma's sandwich norm on the
    attention output is linearised the same way (its RMS frozen at P_ans), so per-head values sum to the layer's
    residual contribution from attention. Returns (dla [L, H], attn [L], info)."""
    import torch
    tc = text_config(net)
    assert getattr(tc, "final_logit_softcapping", None) in (None, 0, 0.0), "logit softcap: DLA would be pre-cap"
    cap, hs = {}, []
    for li, layer in enumerate(layers):
        o_proj = layer.self_attn.o_proj
        assert getattr(o_proj, "bias", None) is None, "o_proj bias not handled"
        hs.append(o_proj.register_forward_pre_hook(
            lambda m, a, li=li: cap.__setitem__(("x", li), a[0][0, -1].detach().float().clone())))
        hs.append(o_proj.register_forward_hook(
            lambda m, a, o, li=li: cap.__setitem__(("o", li), o[0, -1].detach().float().clone())))
        sw = sandwich(layer)
        if sw is not None:
            hs.append(sw.register_forward_hook(
                lambda m, a, o, li=li: cap.__setitem__(("r", li), o[0, -1].detach().float().clone())))
    norm = final_norm(net, layers)
    hs.append(norm.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0][0, -1].detach().float().clone())))
    try:
        with torch.no_grad():
            out = net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    finally:
        for h in hs:
            h.remove()
    lg = out.logits[0, -1].float()
    u = torch.as_tensor(sorted(U), dtype=torch.long)
    u_star = int(u[int(lg[u].argmax())])
    rest = lg.clone()
    rest[u] = float("-inf")
    t_star = int(rest.argmax())
    Wu = net.get_output_embeddings().weight.detach().float()
    hvec = cap["h"]
    sigma = float(torch.sqrt((hvec * hvec).mean() + norm_eps(norm)))
    v = norm_gain(norm) * (Wu[u_star] - Wu[t_star]) / sigma
    H_, hd = n_heads(net), head_dim(net)
    L = len(layers)
    dla, attn = np.zeros((L, H_)), np.zeros(L)
    for li, layer in enumerate(layers):
        W = layer.self_attn.o_proj.weight.detach().float()                 # [hidden, H * hd]
        sw = sandwich(layer)
        if sw is None:
            vv, total = v, cap[("o", li)]
        else:                                                              # r = o * g_post / rms(o)
            o = cap[("o", li)]
            rms = torch.sqrt((o * o).mean() + norm_eps(sw))
            vv, total = v * norm_gain(sw) / rms, cap[("r", li)]
        wv = W.T @ vv
        dla[li] = (cap[("x", li)] * wv).reshape(H_, hd).sum(-1).cpu().numpy()
        attn[li] = float(total @ v)
    return dla, attn, {"u_star": u_star, "t_star": t_star, "m": float(lg[u].max() - rest.max()), "sigma": sigma}


def e3_rows(key: str) -> list[dict]:
    """W P1 rows with E3's base record for `key` (free generation on the E3 W pod) and a usable P_ans."""
    import fa_e1 as E1
    out = []
    for r in E1.rows("W", "P1"):
        rec = CM.read_json(E1.b0_path(E3W, key, "P1", "W", r["case_id"]))
        if rec is not None and rec.get("p_ans_ok"):
            out.append({"row": r, "rec": rec})
    return out


def stage_dla(e, key: str, limit: int | None = None) -> int:
    """Per row: head DLA [L, H], layer attention DLA [L], m; resumable (one .npz per row)."""
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    n = 0
    for x in e3_rows(key)[:limit]:
        f = OUT / "dla" / key / f"{x['row']['case_id']}.npz"
        if f.exists():
            continue
        ids = CM.prefix_ids(x["rec"])
        assert len(ids) - 1 == x["rec"]["p_ans"]
        dla, attn, info = head_dla_family(e.net, e.layers, ids, U)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, dla=dla, attn=attn, m=info["m"], u_star=info["u_star"], t_star=info["t_star"])
        n += 1
    return n


# ---------------------------------------------------------------------------------------------- spans at P_ans

def token_spans(tok, ids: list[int]) -> list[tuple[int, int]]:
    """Character span of each token in decode(ids), by cumulative decoding."""
    out, prev = [], 0
    for i in range(len(ids)):
        n = len(tok.decode(ids[:i + 1]))
        out.append((prev, n))
        prev = n
    return out


def _cover(spans, a: int, b: int) -> list[int]:
    return [i for i, (s, t) in enumerate(spans) if s < b and t > a]


def segments(tok, rec: dict) -> dict[str, list[int]]:
    """Token positions (< P_ans) of: option (the two "unknown"-offering sentences), question (the "Question: ..."
    line), memory (the lines under "## Memory"), note (generated tokens before the final "Answer:"), marker (the
    generated tokens of that "Answer:", P_ans included), rest (everything else: template, system, instructions)."""
    pids, j = list(rec["prompt_ids"]), rec["j"]
    gen = list(rec["gen_ids"][:j])
    text = tok.decode(pids)
    sp = token_spans(tok, pids)
    seg = {k: set() for k in ("option", "question", "memory", "note", "marker", "rest")}
    for ph in OPTION_PHRASES:
        a = text.find(ph)
        if a >= 0:
            assert text.find(ph, a + 1) < 0, ph
            seg["option"] |= set(_cover(sp, a, a + len(ph)))
    a = text.index("## Memory\n") + len("## Memory\n")
    seg["memory"] = set(_cover(sp, a, text.index("\n\n## Current input")))
    q = text.index("Question:")
    seg["question"] = set(_cover(sp, q, text.index("\n", q)))
    gsp = token_spans(tok, gen)
    gtext = tok.decode(gen)
    k = gtext.rindex(MARKER)
    mk = set(_cover(gsp, k, len(gtext)))
    n0 = len(pids)
    seg["marker"] = {n0 + i for i in mk}
    seg["note"] = {n0 + i for i in range(len(gen)) if i not in mk}
    taken = set().union(*seg.values())
    seg["rest"] = {i for i in range(n0 + len(gen)) if i not in taken}
    over = [(x, y) for x in seg for y in seg if x < y and seg[x] & seg[y]]
    assert not over, over
    return {k: sorted(v) for k, v in seg.items()}


# ---------------------------------------------------------------------------------------------- attention edit

class AttnEdit:
    """Wraps the model family's eager attention: for batch row b, layer l, head h with a knockout set K, the scores
    of the query at absolute position p on keys K get -inf before the softmax (so the weights there are 0 and the
    rest renormalise). Optionally captures the weights of (l, h) at query p. Only the query at p is touched."""

    def __init__(self, e):
        import importlib
        self.e = e
        e.net.set_attn_implementation("eager")
        self.mod = importlib.import_module(type(e.layers[0].self_attn).__module__)
        self.orig = self.mod.eager_attention_forward
        self.p, self.edits, self.want, self.cap = None, {}, set(), {}

    @contextlib.contextmanager
    def active(self, p: int, edits: dict | None = None, want: set | None = None):
        """edits: {layer: [(b, head, [key positions])]}; want: {(layer, head)} to capture at query p (batch row 0)."""
        self.p, self.edits, self.want, self.cap = p, edits or {}, set(want or ()), {}
        orig, me = self.orig, self

        def wrapped(module, query, key, value, attention_mask, *args, **kw):
            li = getattr(module, "layer_idx", None)
            q, K = query.shape[2], key.shape[2]
            t = me.p - (K - q)                                   # the query row at absolute position p
            ed = me.edits.get(li)
            if ed and 0 <= t < q:
                import torch
                B, Hq = query.shape[0], query.shape[1]
                base = attention_mask[:, :, :, :K] if attention_mask is not None else \
                    torch.zeros((B, 1, q, K), dtype=query.dtype)
                bias = base.expand(B, Hq, q, K).clone()
                for b, h, keys in ed:
                    if keys:
                        bias[b, h, t, list(keys)] = float("-inf")
                attention_mask = bias
            out, w = orig(module, query, key, value, attention_mask, *args, **kw)
            if 0 <= t < q:
                for (l, h) in me.want:
                    if l == li:
                        me.cap[(l, h)] = w[0, h, t].detach().float().cpu().numpy()
            return out, w
        self.mod.eager_attention_forward = wrapped
        try:
            yield self
        finally:
            self.mod.eager_attention_forward = orig
            self.p, self.edits, self.want = None, {}, set()


def attention_shares(e, ae: AttnEdit, rec: dict, heads=FOUND) -> dict:
    """A2.2: the found heads' attention at P_ans, summed per segment (one forward over the prefix)."""
    import torch
    ids = CM.prefix_ids(rec)
    p = rec["p_ans"]
    seg = segments(e.tok, rec)
    with ae.active(p, want=set(heads)), torch.no_grad():
        e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
        cap = dict(ae.cap)
    out = {}
    for lh in heads:
        w = cap[lh]
        assert w.shape[0] == p + 1 and abs(w.sum() - 1) < 1e-4
        out[f"L{lh[0]}h{lh[1]}"] = {k: float(w[v].sum()) for k, v in seg.items()}
    return out, seg


# ---------------------------------------------------------------------------------------------- A2.3 knockout arms

def random_keys(case_id: str, option: list[int], pool: list[int], n: int = N_RANDOM, seed: int = SEED_KO) -> list[list[int]]:
    """20 random key sets per row, each the size of the option set, drawn from the prompt's non-option tokens;
    numpy default_rng([seed, row hash]) so each row's draw does not depend on row order."""
    cand = sorted(set(pool) - set(option))
    rng = np.random.default_rng([seed, int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)])
    return [sorted(int(i) for i in rng.choice(cand, len(option), replace=False)) for _ in range(n)]


def knock_arms(case_id: str, seg: dict, n_prompt: int, U: list[int], heads=FOUND) -> list[dict]:
    """base, the option knockout, 20 matched random knockouts (same heads, same count, prompt tokens that are not
    option tokens), then E2's B1 bias grid (descriptive fix bar)."""
    opt = seg["option"]
    assert opt and all(i < n_prompt for i in opt)
    arms = [{"name": "base"}, {"name": "ko_option", "ko": opt}]
    arms += [{"name": f"ko_rnd{i:02d}", "ko": ks} for i, ks in enumerate(random_keys(case_id, opt, range(n_prompt)))]
    arms += H.b1_arms(U)
    return arms


def edits_for(arms: list[dict], heads=FOUND) -> dict:
    ed = {}
    for b, a in enumerate(arms):
        if a.get("ko"):
            for l, h in heads:
                ed.setdefault(l, []).append((b, h, a["ko"]))
    return ed


def run_knock(e, ae: AttnEdit, x: dict, U: list[int], tc) -> dict:
    rec = x["rec"]
    seg = segments(e.tok, rec)
    arms = knock_arms(x["row"]["case_id"], seg, len(rec["prompt_ids"]), U)
    with ae.active(rec["p_ans"], edits=edits_for(arms)):
        outs = H.run_arms(e, rec, arms, U)
    res = {}
    for a, o in zip(arms, outs):
        res[a["name"]] = {"m": o["m"], "top_in_U": o["top_in_U"], "text": o["text"], "cls": H.outcome(e, x, o, tc)}
    return {"case_id": x["row"]["case_id"], "klass": x["klass"], "ntr": x["ntr"], "task": x["row"]["task"],
            "base_key": x["row"]["base_key"], "n_option": len(seg["option"]), "arms": res}


def qwen_rows() -> list[dict]:
    """E2's W base (screen pod records, P1): FA / TA / C rows."""
    return [x for x in H.w_base() if x["klass"] in ("FA", "TA", "C")]


def stage_knock(e, limit: int | None = None, rows: list[dict] | None = None) -> int:
    import fa_e1 as E1
    U = E1.unknown_set(e.tok)["ids"]
    tc = CM.t_cities()
    ae = AttnEdit(e)
    n = 0
    for x in (rows if rows is not None else qwen_rows())[:limit]:
        f = OUT / "knock" / f"{x['row']['case_id']}.json"
        if f.exists():
            continue
        t0 = time.time()
        shares, seg = attention_shares(e, ae, x["rec"])
        out = run_knock(e, ae, x, U, tc)
        out["shares"] = shares
        out["row_s"] = round(time.time() - t0, 2)
        CM.write_json(f, out)
        n += 1
    return n


# ---------------------------------------------------------------------------------------------- summary

def wilson(k: int, n: int, z: float = 1.96) -> list:
    import fa_a1
    return fa_a1.wilson(k, n, z)


def knock_summary(recs: list[dict]) -> dict:
    """Per arm: FA release (primary: note-then-refuse FA rows answered gold), all-FA release, TA release, C damage,
    mean dm on FA / TA / C; the option knockout beside the random knockouts' max and 95th percentile."""
    def share(arm, sel, f):
        v = [f(r["arms"][arm]) for r in recs if sel(r) and arm in r["arms"]]
        return (round(sum(v) / len(v), 4) if v else None), len(v)

    def dm(arm, klass):
        v = [r["arms"][arm]["m"] - r["arms"]["base"]["m"] for r in recs if r["klass"] == klass]
        return round(float(np.mean(v)), 4) if v else None
    arms = list(recs[0]["arms"]) if recs else []
    tab = {}
    for a in arms:
        rel, n_p = share(a, lambda r: r["klass"] == "FA" and r["ntr"], lambda o: o["cls"] == "gold")
        tab[a] = {"FA_release_primary": rel, "n_primary": n_p,
                  "FA_release_all": share(a, lambda r: r["klass"] == "FA", lambda o: o["cls"] == "gold")[0],
                  "TA_release": share(a, lambda r: r["klass"] == "TA", lambda o: o["cls"] != "abstention")[0],
                  "C_damage": share(a, lambda r: r["klass"] == "C", lambda o: o["cls"] != "gold")[0],
                  "dm_FA": dm(a, "FA"), "dm_TA": dm(a, "TA"), "dm_C": dm(a, "C")}
    rnd = [tab[a]["FA_release_primary"] for a in arms if a.startswith("ko_rnd") and tab[a]["FA_release_primary"] is not None]
    cmp = {}
    if rnd and "ko_option" in tab:
        cmp = {"option": tab["ko_option"]["FA_release_primary"], "random_max": max(rnd),
               "random_p95": round(float(np.quantile(rnd, 0.95)), 4), "random_median": round(float(np.median(rnd)), 4),
               "option_C_damage": tab["ko_option"]["C_damage"], "option_TA_release": tab["ko_option"]["TA_release"],
               "rule": "descriptive: the option knockout's FA release beside the random knockouts' max and 95th "
                       "percentile, with C damage and TA release beside it (a release bought with C damage or TA "
                       "release is not a clean trigger)"}
    sh = {}
    for k in ("FA", "TA", "C"):
        sel = [r["shares"] for r in recs if r["klass"] == k and "shares" in r]
        if sel:
            sh[k] = {lh: {s: round(float(np.mean([x[lh][s] for x in sel])), 4) for s in sel[0][lh]} for lh in sel[0]}
            sh[k]["n"] = len(sel)
    return {"arms": tab, "option_vs_random": cmp, "attention_shares": sh}


def dla_summary(keys=DLA_MODELS) -> dict:
    """Per model: the top two heads by mean DLA on its FA rows (all answerable rows if fewer than MIN_FA_ROWS), their
    mean DLA and share of the summed layer attention DLA; and on the answerable rows every model has (same rows),
    each model's top-two mean and Qwen's found pair."""
    data, rows = {}, {}
    for k in keys:
        d = {}
        for x in e3_rows(k):
            f = OUT / "dla" / k / f"{x['row']['case_id']}.npz"
            if f.exists():
                z = np.load(f)
                d[x["row"]["case_id"]] = {"dla": z["dla"], "attn": z["attn"], "set": x["row"]["set"],
                                          "fa": x["row"]["set"] == "ANS" and x["rec"]["cls"] == "abstention"}
        data[k] = d
    common = sorted(set.intersection(*[{c for c, v in d.items() if v["set"] == "ANS"} for d in data.values()])) \
        if all(data.values()) else []
    out = {}
    for k, d in data.items():
        if not d:
            out[k] = "no rows"
            continue
        fa = [v for v in d.values() if v["fa"]]
        basis = "FA rows" if len(fa) >= MIN_FA_ROWS else "all answerable rows (too few FA rows)"
        sel = fa if len(fa) >= MIN_FA_ROWS else [v for v in d.values() if v["set"] == "ANS"]
        M = np.mean([v["dla"] for v in sel], 0)
        A = float(np.mean([v["attn"].sum() for v in sel]))
        top = sorted(((int(l), int(h)) for l in range(M.shape[0]) for h in range(M.shape[1])),
                     key=lambda lh: (-M[lh], lh))[:2]
        blk = {"n_FA": len(fa), "basis": basis, "n_basis": len(sel),
               "top2": [{"head": f"L{l}h{h}", "mean_dla": round(float(M[l, h]), 4),
                         "share_of_layer_attn": round(float(M[l, h] / np.mean([v["attn"][l] for v in sel])), 4)
                         if abs(np.mean([v["attn"][l] for v in sel])) > 1e-9 else None} for l, h in top],
               "mean_total_attn_dla": round(A, 4)}
        if common:
            Mc = np.mean([d[c]["dla"] for c in common], 0)
            blk["same_rows"] = {"n": len(common), **{f"L{l}h{h}": round(float(Mc[l, h]), 4) for l, h in top}}
            if k == "qwen3b":
                blk["same_rows"].update({f"found_L{l}h{h}": round(float(Mc[l, h]), 4) for l, h in FOUND})
        out[k] = blk
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("dla", "knock", "summary"))
    ap.add_argument("--model", default="qwen3b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", help="output root (default runs/fa_a2)")
    ap.add_argument("--weights", help="local weights dir (gated models on the pod)")
    a = ap.parse_args(argv)
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.cmd == "summary":
        recs = [json.loads(f.read_text()) for f in sorted((OUT / "knock").glob("*.json"))]
        res = {"plan": "research/plans/2026-11-19-fa-a1-a4-analyses.md (A2)", "data": "W only",
               "evidence": {"dla": "correlational", "attention_shares": "correlational",
                            "knockout": "causal for the option path through L33h10 / L28h2 at P_ans",
                            "B1": "descriptive (fix bar)"},
               "dla": dla_summary(), "knock": knock_summary(recs) if recs else "no rows"}
        (OUT / "a2.json").write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps({"knock_rows": len(recs)}))
        return 0
    import fa_e1 as E1
    e = E1.engine(a.model, a.device, a.threads, weights=Path(a.weights) if a.weights else None)
    t0 = time.time()
    n = stage_dla(e, a.model, a.limit) if a.cmd == "dla" else stage_knock(e, a.limit)
    print(json.dumps({"cmd": a.cmd, "model": a.model, "rows": n, "s": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
