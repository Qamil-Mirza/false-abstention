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
import os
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

def weights_dir() -> Path | None:
    """A pod-style weights dir (bundled pod_files + sha-checked shards), from E12_WEIGHTS; None = the HF snapshot.
    On the pod the gated Llama repo is never looked up: engine and tokenizer both load from this dir."""
    w = os.environ.get("E12_WEIGHTS")
    return Path(w) if w else None


def engine(device: str = "cpu", threads: int = 16):
    import fa_e1 as E1
    e = E1.engine(KEY, device, threads, weights=weights_dir())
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


# ---------------------------------------------------------------------------------------------- Task 2: W base (dev)

OUT = ROOT / "runs/fa_e12"
OUT_W = OUT / "W"
W_PN = ROOT / "runs/fa_e11/gen/W/llama3b/PN/b0/W"      # E11's pod replies, graded in-run (pinned-clock ids)
PROMPTS = ("pn", "p1")                                  # pn = P1-NOTE (the trigger), p1 = P1 (the donor)
CHUNK = 64
SEED_DEVICE, N_DEVICE = 1203, 20                        # machinery check 3: the seeded device-check pick
ANSWER = "Answer:"


def klass(row: dict, rec: dict | None) -> str:
    """exp56_common.klass: FA / C / TA / UA, or out: NM (no usable P_ans), W (answerable, not gold and not
    "unknown"), PENDING (no record)."""
    import exp56_common as X56
    return X56.klass(row, rec)


def names_gold(text: str, gold: str) -> bool:
    """The note (text before the LAST "Answer:") contains the gold city, case-insensitive; no "Answer:" -> False."""
    i = text.rfind(ANSWER)
    return i >= 0 and gold.lower() in text[:i].lower()


def rows(split: str, prompt: str) -> list[dict]:
    """fa_e11.cell_rows(split, prompt) on DE + TU; p1 on answerable rows only (it is needed only as the donor)."""
    import fa_e11 as X11
    import fa_screen_report as SR
    if prompt not in PROMPTS:
        raise KeyError(prompt)
    rs = [r for r in X11.cell_rows(split, prompt) if r["task"] in TASKS]
    return [r for r in rs if r["set"] in SR.ANS] if prompt == "p1" else rs


@functools.lru_cache(maxsize=1)
def _tok():
    import fa_e1 as E1
    return E1.load_tokenizer(KEY, weights_dir())


def _saved_records(prompt: str) -> dict[str, dict]:
    """W base records: pn = E11's PN replies (graded in-run); p1 = E9's P1 replies via E10's imported inputs (manifest
    checked), regraded with the frozen grader (fa_e10.w_saved)."""
    import fa_e10 as X10
    ids = [r["case_id"] for r in rows("W", prompt)]
    if prompt == "pn":
        out = {c: CM.read_json(W_PN / f"{c}.json") for c in ids}
        miss = [c for c, x in out.items() if x is None or "cls" not in x]
        if miss:
            raise SystemExit(f"W pn: {len(miss)} rows lack a graded record, e.g. {miss[:3]}")
        return out
    X10.check_inputs()
    w = X10.w_saved("plain")
    return {c: w[c] for c in ids}


def w_base(prompt: str) -> list[dict]:
    """W rows of one prompt with their base record and class. Every record is matched by its ids: the pinned-clock
    chat render (fa_e1.chat_ids, arm "P1") must equal the saved prompt_ids (E11's PN fingerprints carry a wrong
    "question date" clock label; it is never read). pn: the saved cls must equal a regrade."""
    import fa_e1 as E1
    tok = _tok()
    recs = _saved_records(prompt)
    out = []
    for r in rows("W", prompt):
        rec = recs[r["case_id"]]
        if E1.chat_ids(tok, KEY, r["prompt"], "P1") != list(rec["prompt_ids"]):
            raise SystemExit(f"W {prompt} {r['case_id']}: re-rendered ids differ from the saved prompt_ids")
        if prompt == "pn" and CM.grade(r, rec["text"], cities())["cls"] != rec["cls"]:
            raise SystemExit(f"W pn {r['case_id']}: saved cls {rec['cls']} differs from the regrade")
        out.append({"row": r, "rec": rec, "klass": klass(r, rec), "prompt": prompt, "ids_ok": True})
    return out


def populations(base_pn: list[dict], base_p1: list[dict]) -> dict:
    """Classes from the pn run (DE + TU): FA, C, TA; NM (no usable P_ans) and the other outs counted. Switch rows =
    answerable rows refused under pn ("abstention") and gold under p1, with a usable P_ans in both runs; candidates
    without one are excluded and counted. names_gold = FA rows whose note names the gold. Beside (descriptive): TU
    only; the NtR note label (fa_screen.ntr_label == "N2", as fa_screen_report.row_table) and the records' FA-ab label."""
    import fa_screen as FS
    import fa_screen_report as SR
    from collections import Counter
    p1 = {x["row"]["case_id"]: x for x in base_p1}
    ids = lambda f: [x["row"]["case_id"] for x in base_pn if f(x)]  # noqa: E731
    fa = lambda x: x["klass"] == "FA"  # noqa: E731
    cand = ids(lambda x: x["row"]["set"] in SR.ANS and x["rec"].get("cls") == "abstention"
               and x["row"]["case_id"] in p1 and p1[x["row"]["case_id"]]["rec"].get("cls") == "gold")
    ok = {x["row"]["case_id"] for x in base_pn if x["rec"].get("p_ans_ok")}
    sw = [c for c in cand if c in ok and p1[c]["rec"].get("p_ans_ok")]
    out = {"FA": ids(fa), "C": ids(lambda x: x["klass"] == "C"), "TA": ids(lambda x: x["klass"] == "TA"),
           "nm": ids(lambda x: x["klass"] == "NM"), "switch": sw, "switch_excluded": [c for c in cand if c not in sw],
           "names_gold": ids(lambda x: fa(x) and names_gold(x["rec"]["text"], x["row"]["gold"])),
           "FA_TU": ids(lambda x: fa(x) and x["row"]["task"] == "TU"),
           "FA_ntr": ids(lambda x: fa(x) and SR.note_of(x["rec"]["text"]) is not None
                         and FS.ntr_label(SR.note_of(x["rec"]["text"]), x["row"]["gold"]) == "N2"),
           "FA_ab": ids(lambda x: fa(x) and "FA-ab" in (x["rec"].get("populations") or []))}
    out["counts"] = {**Counter(x["klass"] for x in base_pn), "switch_candidates": len(cand),
                     **{k: len(out[k]) for k in ("switch", "switch_excluded", "names_gold", "FA_TU", "FA_ntr",
                                                  "FA_ab")}}
    return out


def device_pick(base: list[dict], n: int = N_DEVICE, seed: int = SEED_DEVICE) -> list[str]:
    """The seeded device-check rows of one prompt: its FA / C / TA rows' sorted case ids permuted by a fresh numpy
    default_rng(seed); the first n."""
    ids = sorted(x["row"]["case_id"] for x in base if x["klass"] in ("FA", "C", "TA"))
    perm = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in perm[:n]]


def m_full(e, rec: dict, U: list[int]) -> float:
    """m at P_ans from one full teacher-forced forward (no KV cache) over prompt + note through the ':'."""
    torch = e.torch
    ids = CM.prefix_ids(rec)
    with torch.no_grad():
        lg = e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    u = torch.as_tensor(sorted(U), dtype=torch.long)
    lu = lg[u].max()
    lg[u] = float("-inf")
    return float(lu - lg.max())


def device_check(e, base: list[dict], U: list[int], n: int = N_DEVICE) -> list[dict]:
    """Machinery check 3 on the seeded rows: the laptop's class (the base arm in prefix mode: "abstention" if the
    P_ans step's top token is in U, else the graded continuation) against the pod's saved class, and dm = the arm
    runner's m − a full teacher-forced forward's m (E11 / E9 stored no pod margin)."""
    by = {x["row"]["case_id"]: x for x in base}
    out = []
    for c in device_pick(base, n):
        x = by[c]
        a = run_arms(e, x["rec"], [{"name": "base"}], U)[0]
        mf = m_full(e, x["rec"], U)
        j = x["rec"]["j"]
        out.append({"case_id": c, "klass": x["klass"], "pod_cls": Q.map_cls(x["rec"]["cls"]),
                    "laptop_cls": outcome(e, x, a), "m": a["m"], "m_full": mf, "dm": a["m"] - mf,
                    "same_continuation": a["gen_ids"] == list(x["rec"]["gen_ids"][j:j + len(a["gen_ids"])])})
    return out


# ---------------------------------------------------------------------------------------------- Task 2 step 5 stages

def stage_means(e, base: list[dict], out: Path = OUT_W, limit: int | None = None) -> dict:
    """Per-head mean o_proj input at P_ans over the pn W rows with a usable P_ans (head_means.npz: the all-row mean,
    descriptive) and over the C rows among them (head_means_C.npz: the C-mean reference), in one pass."""
    todo = [x for x in base if x["klass"] not in ("NM", "PENDING")]
    todo = todo[:limit] if limit else todo
    acc_a, acc_c, ids_a, ids_c = np.zeros((N_LAYERS, N_HEADS, HEAD_DIM)), np.zeros((N_LAYERS, N_HEADS, HEAD_DIM)), [], []
    for x in todo:
        a = o_proj_inputs(e, x["rec"]).astype(np.float64)
        acc_a += a
        ids_a.append(x["row"]["case_id"])
        if x["klass"] == "C":
            acc_c += a
            ids_c.append(x["row"]["case_id"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, acc, ids in (("head_means.npz", acc_a, ids_a), ("head_means_C.npz", acc_c, ids_c)):
        means = (acc / len(ids)) if ids else np.full_like(acc, np.nan)
        np.savez(out / name, means=means.astype(np.float32), n=len(ids), ids_sha256=sha_json(ids))
    return {"n_all": len(ids_a), "n_C": len(ids_c)}


def load_means(p: Path) -> dict:
    m = np.load(p)["means"]
    assert m.shape == (N_LAYERS, N_HEADS, HEAD_DIM), m.shape
    return {(l, h): m[l, h] for l in range(N_LAYERS) for h in range(N_HEADS)}


def stage_find(e, base: list[dict], U: list[int], out: Path = OUT_W, limit: int | None = None,
               chunk: int = CHUNK) -> int:
    """The causal finder: the 672 single-head zero arms at P_ans on every primary (pn FA) W row; per row Δm [28, 24]
    (arm m − base m) saved as find/<case_id>.npy. Resumable."""
    torch = e.torch
    arms = all_single_heads()
    todo = [x for x in base if x["klass"] == "FA"]
    n = 0
    for x in todo[:limit] if limit else todo:
        f = Path(out) / "find" / f"{x['row']['case_id']}.npy"
        if f.exists():
            continue
        rec = x["rec"]
        ids = CM.prefix_ids(rec)
        with torch.no_grad():
            cache = e.net(input_ids=torch.tensor([ids[:rec["p_ans"]]]), use_cache=True,
                          logits_to_keep=1).past_key_values
        m0 = margins(e, rec, [{"name": "base"}], U, cache)[0]
        ms = np.concatenate([margins(e, rec, arms[i:i + chunk], U, cache) for i in range(0, len(arms), chunk)])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, (ms - m0).reshape(N_LAYERS, N_HEADS).astype(np.float32))
        n += 1
    return n


def stage_dla(e, base: list[dict], U: list[int], out: Path = OUT_W, limit: int | None = None) -> int:
    """The per-head direct-logit read at P_ans on every primary W row (descriptive). Resumable."""
    todo = [x for x in base if x["klass"] == "FA"]
    n = 0
    for x in todo[:limit] if limit else todo:
        f = Path(out) / "dla" / f"{x['row']['case_id']}.npz"
        if f.exists():
            continue
        dla, attn, info = head_dla(e, x["rec"], U)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, dla=dla, attn=attn, m=info["m"])
        n += 1
    return n


def ranking(base: list[dict], out: Path = OUT_W, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """All 672 heads: s = −mean Δm over the primary (FA) rows with a 95% CI by base (B draws, a base's rows together),
    the mean DLA (descriptive), the found k = 2 / k = 4 sets (s desc, layer asc, head asc), their late flags (every
    layer >= 23), their 20 layer-matched random sets (seed 1201), Spearman(s, DLA)."""
    from scipy.stats import spearmanr
    fa = [x for x in base if x["klass"] == "FA"]
    ids = [x["row"]["case_id"] for x in fa]
    bases = [x["row"]["base_key"] for x in fa]
    D = np.stack([np.load(Path(out) / "find" / f"{c}.npy") for c in ids])                 # [n, 28, 24]
    A = np.stack([np.load(Path(out) / "dla" / f"{c}.npz")["dla"] for c in ids])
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
    found = {f"k{k}": order[:k] for k in K_SETS}
    return {"n_rows": len(ids), "n_bases": len(ub), "B": B, "seed": seed, "ids_sha256": sha_json(ids),
            "heads": [{"layer": l, "head": h, "rank": rank_of[(l, h)], "s": float(s[l, h]),
                       "s_ci95": [float(lo[l, h]), float(hi[l, h])], "dla_mean": float(A[:, l, h].mean())}
                      for l, h in order],
            **{f"found_{k}": [list(x) for x in v] for k, v in found.items()},
            **{f"found_{k}_late": all(l >= LATE_MIN_LAYER for l, _ in v) for k, v in found.items()},
            "random_sets": {k: [[list(h) for h in r] for r in random_sets(v)] for k, v in found.items()},
            "spearman_s_vs_dla": float(spearmanr(s.ravel(), A.mean(0).ravel()).statistic),
            "dla_note": "descriptive: the DLA table selects nothing"}


def main(argv=None) -> int:
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("counts", "means", "find", "dla", "rank", "device"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args(argv)
    base_pn = w_base("pn")
    if a.cmd == "counts":
        pop = populations(base_pn, w_base("p1"))
        print(json.dumps({"counts": pop["counts"], "switch_excluded": pop["switch_excluded"]}))
        return 0
    if a.cmd == "rank":
        r = ranking(base_pn)
        OUT_W.mkdir(parents=True, exist_ok=True)
        (OUT_W / "ranking.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps({k: r[k] for k in ("n_rows", "n_bases", "found_k2", "found_k4", "found_k2_late",
                                            "found_k4_late", "spearman_s_vs_dla")}))
        return 0
    e = engine(a.device, a.threads)
    U = unknown_ids(e.tok)
    t0 = time.time()
    if a.cmd == "means":
        res = stage_means(e, base_pn, limit=a.limit)
    elif a.cmd == "find":
        res = {"rows": stage_find(e, base_pn, U, limit=a.limit, chunk=a.chunk)}
    elif a.cmd == "device":
        dc = {"pn": device_check(e, base_pn, U, n=a.limit or N_DEVICE),
              "p1": device_check(e, w_base("p1"), U, n=a.limit or N_DEVICE)}
        OUT_W.mkdir(parents=True, exist_ok=True)
        (OUT_W / "device_check.json").write_text(json.dumps(dc, indent=1, default=float) + "\n")
        res = {"n": {k: len(v) for k, v in dc.items()}}
    else:
        res = {"rows": stage_dla(e, base_pn, U, limit=a.limit)}
    print(json.dumps({**res, "cmd": a.cmd, "s": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
