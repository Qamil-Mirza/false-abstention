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


# ---------------------------------------------------------------------------------------------- Task 3: held-out seed

FREEZE = OUT / "freeze.json"
HELDOUT = OUT / "heldout.json"                          # the split metadata build66 writes (committed, not the rows)
RANKING = OUT_W / "ranking.json"
MEANS_ALL, MEANS_C = OUT_W / "head_means.npz", OUT_W / "head_means_C.npz"
TIMING = OUT / "timing.json"
DEVICE_W = OUT_W / "device_check.json"                  # pod 1's device check: pod 2 reruns the same rows against it
SPEC = ROOT / "docs/superpowers/specs/2026-12-01-fa-e12-llama-heads-design.md"
PLAN = ROOT / "research/plans/2026-12-01-fa-e12-llama-heads.md"
SEEDS_HO = (66, 67)                                     # 66, guard fallback 67 once
PRIOR_BASE, PRIOR_IF_PRESENT = (56, 57, 58, 59, 60, 62, 64, 65), (61, 63)
GEN_ARM = {"pn": "PN", "p1": "plain"}                   # run_free arm names (as E11); both render with the pinned clock
SET_TAGS = ("found",) + tuple(f"rnd{i:02d}" for i in range(N_RANDOM))
MODES = ("zero", "cmean", "meanall")                    # zero decides; C-mean the agreement; all-row mean descriptive
VERDICT_MODES = ("zero", "cmean")
ARM_CHUNK, AMP_SCALE = 40, 2.0
SEED_E6 = 1205
TOL_DEVICE, TOL_SELF = 1e-3, 1e-4
N_MODEL_TESTS = 13                                      # model-marked tests in tests/test_fa_e12_heads.py (pod 2 runs all)
MODEL_TESTS_FILE = "model_tests.txt"                    # pod 2's pytest output under runs/fa_e12/<split>/ (check 4)
W_COUNTS = {"FA": 62, "C": 238, "TA": 200, "switch": 56, "names_gold": 30}
QWEN_FOUND, QWEN_LAYERS = [(28, 2), (33, 10)], 36       # F27 (E2 Qwen), for the depth comparison only
MODE_LABEL = {"zero": "zero-ablation (judged)", "cmean": "C-mean patching (agreement)",
              "meanall": "all-row mean (descriptive)", "donor": "P1 donor (same case, p1 run's P_ans)"}


def W_FILES() -> dict:
    return {"ranking": RANKING, "head_means": MEANS_ALL, "head_means_C": MEANS_C, "timing": TIMING,
            "device_check_pod1": DEVICE_W, "pn_records_sha256": OUT_W / "pn_records.sha256",
            "sanity_summary": OUT_W / "sanity_summary.json", "e10_inputs_manifest": ROOT / "runs/fa_e10/inputs.sha256"}


def code_files() -> tuple:
    import fa_e11 as X11
    first = ("scripts/fa_e12_heads.py", "scripts/fa_e12_sanity.py", "scripts/fa_e2_heads.py")
    rest = tuple(f for f in X11.code_files() + ("scripts/exp56_common.py",) if f not in first)
    return first + rest + ("tests/test_fa_e12_heads.py", "tests/conftest.py", "pyproject.toml")


def code_shas() -> dict:
    return {f: sha_file(ROOT / f) for f in code_files()}


def constants() -> dict:
    return {"N_LAYERS": N_LAYERS, "N_HEADS": N_HEADS, "HEAD_DIM": HEAD_DIM, "LATE_MIN_LAYER": LATE_MIN_LAYER,
            "K_SETS": list(K_SETS), "N_RANDOM": N_RANDOM, "SEED_SETS": SEED_SETS, "B_BOOT": B_BOOT,
            "SEED_BOOT": SEED_BOOT, "SEED_DEVICE": SEED_DEVICE, "N_DEVICE": N_DEVICE, "SEED_E6": SEED_E6,
            "UNKNOWN_IDS": UNKNOWN_IDS, "CITY_SHA": CITY_SHA, "TASKS": list(TASKS), "MASK_NEW": MASK_NEW,
            "ARM_CHUNK": ARM_CHUNK, "AMP_SCALE": AMP_SCALE, "B1_GRID": [0] + list(Q.B1_GRID),
            "TOL_DEVICE": TOL_DEVICE, "TOL_SELF": TOL_SELF, "P_GATE": Q.P_GATE, "Q_RAND": Q.Q_RAND,
            "R_MAX": Q.R_MAX, "R_UB_PCT": Q.R_UB_PCT, "R_INF": Q.R_INF, "SEEDS_HO": list(SEEDS_HO),
            "PRIOR_BASE": list(PRIOR_BASE), "PRIOR_IF_PRESENT": list(PRIOR_IF_PRESENT), "GEN_ARM": GEN_ARM,
            "W_COUNTS": W_COUNTS, "N_MODEL_TESTS": N_MODEL_TESTS}


def found_sets(ranking: dict) -> dict:
    return {f"k{k}": [tuple(x) for x in ranking[f"found_k{k}"]] for k in K_SETS}


def _as_lists(sets) -> list:
    return [[list(h) for h in s] for s in sets]


def prior_seeds() -> list[int]:
    import fa_e1_cases as EC
    return sorted(set(PRIOR_BASE) | {s for s in PRIOR_IF_PRESENT if (EC.OUT / f"rows{s}.jsonl").exists()})


def _prior_sets() -> list[list[dict]]:
    import fa_e1_cases as EC
    for s in prior_seeds():
        EC.SPLIT_NAME.setdefault(s, f"S{s}")
    return [EC.read_split(s) for s in prior_seeds()]


def disjoint_check(cases_: list[dict], split: str | None, prior) -> dict:
    """No case prompt shared with W's cases, any earlier case row, rows_W or a prior held-out set; with a split name,
    also no pn / p1 prompt shared with W's pn / p1 prompts. SystemExit on any share."""
    import fa_e1_cases as EC
    import fa_e10 as X10
    w = {c["prompt_sha256"] for c in X10.cases("W")}
    old = EC.earlier_prompts(prior)
    out = {"n": len(cases_), "shared_W_cases": sum(c["prompt_sha256"] in w for c in cases_),
           "shared_earlier_or_prior": sum(c["prompt_sha256"] in old for c in cases_)}
    if split is not None:
        for p in PROMPTS:
            wp = {r["prompt"] for r in rows("W", p)}
            out[f"shared_W_{p}_prompts"] = sum(r["prompt"] in wp for r in rows(split, p))
    bad = {k: v for k, v in out.items() if k != "n" and v}
    if bad:
        raise SystemExit(f"{split}: prompts shared with W or earlier sets: {bad}")
    return out


def key_overlap(cases_: list[dict], split: str, out: Path | None = None) -> dict:
    """Per task, the share of the split's effective keys that also occur in W (rows_W's cases) and N (cases53), as
    fa_e1_cases.key_overlap; written to out/key_overlap_<split>.json. DE / TU overlap W by construction."""
    import fa_e1_cases as EC
    c54 = {r["case_id"]: r for r in EC._jsonl(EC.CASES54)}
    w = [c54[x["case_id"]] for x in EC._jsonl(EC.ROWS_W)]
    n = EC._jsonl(EC.CASES53)
    res = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(cases_, task)
        if mine:
            res[task] = {nm: {"keys_split": len(mine), "keys_shared": len(mine & EC._keys(src, task)),
                              "share": round(len(mine & EC._keys(src, task)) / len(mine), 4)}
                         for nm, src in (("W", w), ("N", n))}
    res["note"] = ("DE / TU keys come from elig[k] independently of the seed: held out = unseen prompts (fillers, "
                   "distractors, hardness draws), not unseen DE / TU facts (disclosed)")
    out = Path(out) if out is not None else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / f"key_overlap_{split}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def held_layouts(split: str) -> dict:
    """fa_e1.layout_from_len at each generation arm's longest chat prompt, computed LOCALLY (it reads the model config;
    on the pod the gated repo is unreachable) and stored in heldout.json."""
    import fa_e1 as E1
    tok = E1.load_tokenizer(KEY)
    lay, mx = {}, {}
    for p in PROMPTS:
        n = max(len(E1.chat_ids(tok, KEY, r["prompt"], "P1")) for r in rows(split, p))
        lay[GEN_ARM[p]], mx[GEN_ARM[p]] = E1.layout_from_len(KEY, n), n
    return {"layouts": lay, "max_len": mx}


def build66(fz_path, committed: bool = True) -> dict:
    """The held-out split, only under the committed freeze: seed 66 by fa_e1_cases.build_heldout (prior 56-60, 62, 64,
    65, plus 61 and 63 if their rows exist; SPLIT_NAME registered at runtime); guard failure -> seed 67 once; failure
    on 67 stops. An existing rows file or heldout.json is never rebuilt. Prompts disjoint from W (checked), key
    overlap with W written, layouts computed locally; writes runs/fa_e12/heldout.json."""
    import fa_e1_cases as EC
    from collections import Counter
    fz, sha = check_freeze(fz_path, committed)
    if HELDOUT.exists():
        raise SystemExit(f"{HELDOUT.name} exists; the held-out split is built once")
    for s in SEEDS_HO:
        if (EC.OUT / f"rows{s}.jsonl").exists():
            raise SystemExit(f"rows{s}.jsonl exists; never rebuilt")
    prior = _prior_sets()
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
    split = f"S{seed}"
    dis = disjoint_check(cs, split, prior)
    ov = key_overlap(cs, split)
    lay = held_layouts(split)
    res = {"seed": seed, "split": split, "rows_file": f"runs/fa_e1/rows{seed}.jsonl", "rows_sha256": rsha,
           "freeze_sha256": sha, "n": len(cs), "counts_by_set": dict(Counter(c["set"] for c in cs)),
           "counts_DE_TU": dict(Counter(f"{c['task']}|{c['set']}" for c in cs if c["task"] in TASKS)),
           "prior_seeds": prior_seeds(), "fallback_note": note, "disjoint": dis,
           "key_overlap_file": f"runs/fa_e12/key_overlap_{split}.json", "key_overlap": ov,
           "layouts": lay["layouts"], "max_len": lay["max_len"]}
    HELDOUT.parent.mkdir(parents=True, exist_ok=True)
    HELDOUT.write_text(json.dumps(res, indent=1) + "\n")
    return res


def heldout(committed: bool = True) -> dict:
    """heldout.json (committed unless committed=False: on the pod the pod script checks its sha) with its rows file
    sha checked."""
    import fa_e1_cases as EC
    if not HELDOUT.exists():
        raise SystemExit("no runs/fa_e12/heldout.json: build66 (under the committed freeze) comes first")
    if committed:
        require_committed(HELDOUT)
    ho = json.loads(HELDOUT.read_text())
    EC.SPLIT_NAME.setdefault(ho["seed"], ho["split"])
    if sha_file(ROOT / ho["rows_file"]) != ho["rows_sha256"]:
        raise SystemExit(f"{ho['rows_file']} differs from heldout.json")
    return ho


def split_root(split: str) -> Path:
    return OUT / split


# ---------------------------------------------------------------------------------------------- Task 4: the freeze

DECISION_RULES = {
    "1": "Localised push (as E2 Qwen rule 1): the found k=2 set's release (FA -> gold) on the primary population (all "
         "pn FA rows) is strictly greater than the maximum of its 20 random sets' releases on the full sample, and in "
         ">= 95% of bootstrap draws strictly greater than the 95th percentile (numpy linear) of the 20 random sets' "
         "releases recomputed in that draw (fa_e2_heads.rule1). Judged under zero-ablation; a PASS needs C-mean "
         "patching (found and random sets under the W C-row mean) to PASS the same rule; zero PASS with C-mean FAIL "
         "counts as FAIL in the wording table (flagged zero_only). k=4 and the all-row mean beside it, descriptive.",
    "1m": "Localised push on the margin (Amendment 2): D = −mean Δm on the primary population, Δm = m(arm) − m(base) at "
          "the first step at P_ans, m = max logit over the 'unknown' set − max other logit (as the finder). The found "
          "k=2 set's D beats the max of its 20 random sets on the full sample and their per-draw 95th percentile in "
          ">= 95% of draws: fa_e2_heads.rule1 on −Δm with the same 20 sets, the same draws and the same population as "
          "rule 1. Judged under zero; a PASS needs C-mean to PASS too. Rule 1 is unchanged and reported first.",
    "2": "Specificity (as E2 Qwen rule 2, fa_e2_heads.rule2): S = mean Δm(TA) − mean Δm(FA) > 0, > the 20 random sets' "
         "max and > their per-draw 95th percentile in >= 95% of draws; R = mean Δm(TA) / mean Δm(FA) <= 0.5 with "
         "bootstrap upper bound (97.5th percentile) < 1 (fails outright if mean Δm(FA) >= 0). Judged under zero; a PASS "
         "needs C-mean to PASS too.",
    "3": "Carries the prompt difference: on switch rows, P1-donor patching (the heads' o_proj input at the pn run's "
         "P_ans set to the same case's p1 run's at its P_ans; the random sets get the same treatment) of the found k=2 "
         "set releases (-> gold) more than every one of its 20 random sets and, in >= 95% of draws, more than their "
         "95th percentile (fa_e2_heads.rule1 with the switch mask and the same draws). C-mean on the same rows is "
         "reported beside (descriptive).",
    "3m": "Rule 3 on the margin: D = −mean Δm on switch rows under the P1 donor, the same two-part test "
          "(fa_e2_heads.rule1 on −Δm, same sets, same draws).",
    "gating": "Rules 2, 3 and 3m are evaluated only if rule 1 or rule 1m passes (zero and C-mean); otherwise their "
              "numbers are reported as descriptive and the wording stops after part A. Rule 1 is reported first.",
    "not_settled": "Every FA / TA / C row from gen66 needs an arm file (the bootstrap draws are over all of them); a "
                   "missing row, or a pn / p1 row without a base record, makes every rule NOT SETTLED. Rules 1 and 1m "
                   "need base + (k2, k4) x (found + 20 random) x (zero, C-mean) on every FA row; rule 2 the same on "
                   "every FA and TA row; rules 3 and 3m base + (k2, k4) x (found + 20 random) x donor on every switch "
                   "row. A missing arm makes the rules that need it NOT SETTLED, and every wording part that needs "
                   "them says so. Rows without a usable P_ans (NM) are excluded and counted; a degenerate continuation "
                   "is graded 'other'.",
    "late": "'late' only if every found head is at 0-based layer >= 23 (ceil(0.80 x 28))",
    "fail_meaning": "A rule 3 or 3m FAIL on about 27 bases means 'not shown', not 'absent'.",
    "machinery": "Nothing is read unless: W classes (62 FA, 238 C, 200 TA, 56 switch, 30 names_gold); W ids re-rendered "
                 "and seed-66 records' ids equal the pinned-clock render; pod 2's device check on the frozen 20 + 20 W "
                 "rows passes (class equal to the saved record, |runner m − full-forward m| <= 1e-3 for pn, |m − pod "
                 "1's m| <= 1e-3) and carries this freeze's sha; pod 2's run of the 13 model tests passes (all, none "
                 "skipped, this freeze's sha); the self-donor arm leaves m unchanged (<= 1e-4) on every switch row; the "
                 "base arm (B1 b = 0) reproduces every row's base class. If any fails, report.json holds only the "
                 "machinery block (no verdict, wording, measure or E6 pick) and stdout only the failed names. "
                 "report.json is written once."}

WORDING = {
    "A1": "{heads} hold the refusal: switching them off releases false abstentions beyond random heads (as Qwen's rule 1)",
    "A2": "{heads} carry a localised part of the push toward 'unknown', but switching them off alone releases few false "
          "abstentions",
    "A3": "Not localised among the top heads by single-head ablation in Llama; Qwen's result stays Qwen-only. Parts B "
          "and C are not evaluated",
    "B1": "and the push is an override: it acts on rows where the answer is in view, much less on unanswerable rows",
    "B2": "and they push toward 'unknown' on unanswerable rows too (they write 'unknown')",
    "C1": "their state at the answer position carries the P1-NOTE vs P1 difference",
    "C2": "their state at the answer position carries part of the P1-NOTE vs P1 difference, not enough to release",
    "C3": "the prompt difference is not shown to act through them"}


def build_freeze() -> dict:
    import fa_e1 as E1
    ranking = json.loads(RANKING.read_text())
    fs = found_sets(ranking)
    rnd = {k: random_sets(v) for k, v in fs.items()}
    if {k: _as_lists(v) for k, v in rnd.items()} != ranking["random_sets"]:
        raise SystemExit("random sets recomputed differ from the W ranking's")
    unknown_ids(_tok())
    picks = {p: device_pick(w_base(p)) for p in PROMPTS}
    return {
        "experiment": "E12: E2 in Llama 3.2 3B under P1-NOTE: heads at P_ans pushing false abstentions to 'unknown'",
        "spec": {"file": str(SPEC.relative_to(ROOT)), "sha256": sha_file(SPEC),
                 "amendments": ["61e3aee (pod amendment)", "19528f0 (Amendment 2: margin rules 1m and 3m)"]},
        "plan": {"file": str(PLAN.relative_to(ROOT)), "sha256": sha_file(PLAN)},
        "frozen_before_any_heldout_output": True,
        "model": {"key": KEY, "revision": E1.REGISTRY[KEY]["revision"], "dtype": "float32, TF32 off",
                  "device": "A40 pod (one device for everything frozen and for seed 66)",
                  "weights": "E12_WEIGHTS (bundled pod_files + sha-checked mirror shards); no hub lookup at run time"},
        "unknown_set": {"ids": UNKNOWN_IDS, "rule": "fa_e1.unknown_set(llama tokenizer), asserted equal"},
        "grader": {"rule": "exp51_common.grade with the pinned city list; degenerate / no answer line -> 'other'",
                   "city_list_sha256": CITY_SHA},
        "prompts": {"pn": "fa_e11.cell_rows(split, 'pn') (P1-NOTE, the trigger)",
                    "p1": "fa_e11.cell_rows(split, 'p1') (P1, the donor), answerable rows only",
                    "tasks": list(TASKS), "clock": "pinned header clock ('09 Oct 2026'), fa_e1.chat_ids arm P1",
                    "gen_arms": GEN_ARM},
        "W": {k: {"file": str(p.relative_to(ROOT)), "sha256": sha_file(p)} for k, p in W_FILES().items()},
        "W_counts": W_COUNTS,
        "found": {"k2": [list(x) for x in fs["k2"]], "k4": [list(x) for x in fs["k4"]],
                  "k2_late": ranking["found_k2_late"], "k4_late": ranking["found_k4_late"],
                  "tie_break": "s = −mean Δm descending, layer ascending, head ascending",
                  "late_min_layer": LATE_MIN_LAYER},
        "random_sets": {k: _as_lists(v) for k, v in rnd.items()},
        "random_rule": "layer-matched: per found head's layer, distinct non-found heads of that layer; the space "
                       "enumerated (layers ascending, combinations lexicographic), 20 drawn without replacement by "
                       "numpy default_rng(1201); k2 space 23 x 23 = 529",
        "constants": constants(),
        "ablation_types": {
            "zero": "the head's 128 o_proj input columns set to 0 at P_ans only (rules 1, 1m, 2 judged here)",
            "cmean": "set to the head's mean o_proj input at P_ans over the W C rows (runs/fa_e12/W/head_means_C.npz); "
                     "the agreement check for rules 1, 1m, 2; reported beside rules 3 and 3m on switch rows",
            "meanall": "set to the mean over all W pn rows with a P_ans (head_means.npz); descriptive",
            "donor": "switch rows: set to the same heads' o_proj input at the same case's p1 run's P_ans (rules 3, 3m)",
            "selfdonor": "switch rows: the k4 found heads set to the pn run's own values (machinery check 5)",
            "amplify": "C rows: the found k2 set and its 20 random sets scaled by 2 (descriptive)",
            "B1": "a bias −b on the 'unknown' ids at the first step, b in 1,2,3,4,6,8,10,12; b = 0 is the base arm"},
        "arms_per_row": arms_per_row(fs),
        "arm_list": "fa_e12_heads.seed_arms: base; (k2, k4) x (found + 20 random) x (zero, cmean, meanall); switch rows "
                    "+ (k2, k4) x (found + 20 random) x donor + selfdonor; C rows + amp (k2 found + 20 random); B1 "
                    "grid. Prefix mode, intervention at P_ans only, chunks of 40, <= 16 greedy tokens; every arm "
                    "records m (first step) and the graded outcome",
        "decision_rules": DECISION_RULES,
        "wording": {"lines": WORDING, "heads": "'The found heads (L<a>, L<b>)', 'late ' before 'heads' only under the "
                                               "late flag", "join": "A; B; C (A alone when A3)",
                    "table": {"A": "rule 1 PASS -> A1; rule 1 FAIL and 1m PASS -> A2; both FAIL -> A3 (B, C skipped)",
                              "B": "rule 2 PASS -> B1, FAIL -> B2",
                              "C": "rule 3 PASS -> C1; rule 3 FAIL and 3m PASS -> C2; both FAIL -> C3",
                              "pass": "rules 1, 1m, 2 pass only if zero and C-mean both pass",
                              "NOT SETTLED": "a part whose rule is NOT SETTLED says so; part A not settled -> B and C "
                                             "not settled"}},
        "device_check": {"picks": picks, "rule": "per prompt, the FA / C / TA rows' sorted ids permuted by numpy "
                                                 "default_rng(1203), first 20 (fa_e12_heads.device_pick)",
                         "pass": "class equal to the saved record; pn |runner m − full-forward m| <= 1e-3; both "
                                 "prompts |m − pod 1's m| <= 1e-3", "pod1_file_sha256": sha_file(DEVICE_W)},
        "model_tests": {"n_expected": N_MODEL_TESTS, "file": f"runs/fa_e12/<split>/{MODEL_TESTS_FILE}",
                        "rule": "pod 2, before device: E12_SLOW=1 E12_TEST_DEVICE=cuda HF_HUB_OFFLINE=1 python -m pytest "
                                "-q -m model tests/test_fa_e12_heads.py with E12_WEIGHTS set; machinery check 4 passes "
                                "only if the file's first line is '# freeze_sha256 <this freeze>' and its summary says "
                                "13 passed with no failed, skipped, error, xfailed or xpassed; a failing run stops the "
                                "pod (rc 10) after the file is written"},
        "e6": {"seed": SEED_E6, "rule": "fa_e12_heads.e6_pick: 5 FA rows released (-> gold) under the found k2 set "
                                        "(zero) and 5 switch rows released under the found k2 P1 donor; per kind the "
                                        "sorted released ids permuted by a fresh numpy default_rng(1205), the first "
                                        "five; if fewer than five, filled with that kind's unreleased rows by largest "
                                        "drop in the 'unknown' lead (−Δm desc, case id asc), labelled released=false"},
        "seed_rule": {"seeds": list(SEEDS_HO), "prior": list(PRIOR_BASE) + ["61 and 63 if their rows exist"],
                      "builder": "fa_e1_cases.build_heldout + write_split (unchanged); SPLIT_NAME registered at "
                                 "runtime", "fallback": "guard failure on 66 -> 67 once; failure on 67 -> stop",
                      "checks": "prompts disjoint from W (cases and pn / p1 prompts) and earlier sets; key overlap "
                                "written; layouts computed locally"},
        "run": {"commands": "fa_e12_heads.py build66 (local) | device --freeze (pod 2, first) | gen66 | arms | report",
                "outputs": "runs/fa_e12/<split>/ (gen/, arms/, device_check.json, run_meta.json, report.json)",
                "checks": "check_freeze: code, spec, plan and W file shas, found and random sets recomputed, model "
                          "revision, constants; heldout.json and its rows sha; the freeze sha in run_meta.json and in "
                          "every arm file"},
        "code": code_shas(),
        "versions": E1.lib_versions(),
    }


def write_freeze() -> str:
    b = (json.dumps(build_freeze(), indent=1) + "\n").encode()
    if FREEZE.exists() and FREEZE.read_bytes() != b:
        raise SystemExit(f"{FREEZE} exists and differs; refusing to overwrite a freeze")
    FREEZE.write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def check_freeze(fz_path, committed: bool = True) -> tuple[dict, str]:
    """Refuse unless the freeze binds the current state: the file given and present; committed and clean (committed=
    True; on the pod the pod script checks its sha instead); code, spec, plan and W file shas; the found and random
    sets recomputed from the ranking; the model revision; the constants."""
    import fa_e1 as E1
    if not fz_path or not Path(fz_path).exists():
        raise SystemExit("needs the committed E12 freeze (--freeze runs/fa_e12/freeze.json)")
    if committed:
        require_committed(Path(fz_path))
    fz = json.loads(Path(fz_path).read_text())
    for k in ("code", "spec", "plan", "W", "found", "random_sets", "model", "constants"):
        if k not in fz:
            raise SystemExit(f"freeze lacks {k}")
    now = code_shas()
    if now != fz["code"]:
        raise SystemExit(f"code differs from the E12 freeze: {[f for f in now if now[f] != fz['code'].get(f)]}")
    if sha_file(SPEC) != fz["spec"]["sha256"] or sha_file(PLAN) != fz["plan"]["sha256"]:
        raise SystemExit("spec or plan differs from the E12 freeze")
    for k, p in W_FILES().items():
        if k not in fz["W"] or sha_file(p) != fz["W"][k]["sha256"]:
            raise SystemExit(f"{p.name} differs from the E12 freeze ({k})")
    fs = found_sets(json.loads(RANKING.read_text()))
    if {k: [list(h) for h in v] for k, v in fs.items()} != {k: fz["found"][k] for k in fs}:
        raise SystemExit("found sets differ from the freeze")
    if {k: _as_lists(random_sets(v)) for k, v in fs.items()} != fz["random_sets"]:
        raise SystemExit("random sets differ from the freeze")
    if fz["model"]["revision"] != E1.REGISTRY[KEY]["revision"]:
        raise SystemExit("model revision differs from the freeze")
    if fz["constants"] != json.loads(json.dumps(constants())):
        raise SystemExit("constants differ from the freeze")
    return fz, sha_file(fz_path)


def require_committed(path) -> None:
    """The file must be inside this repository, tracked by git and identical to HEAD (fa_e2_heads.require_committed)."""
    try:
        Path(path).resolve().relative_to(ROOT)
    except ValueError:
        raise SystemExit(f"{path} is not committed (outside the repository)") from None
    Q.require_committed(Path(path))


def run_meta(root: Path, sha: str, ho_sha: str, record: bool = True) -> dict:
    """root/run_meta.json: the freeze and heldout.json shas; another freeze's or split's outputs are refused (no resume
    across a changed freeze)."""
    p = Path(root) / "run_meta.json"
    meta = CM.read_json(p) or {}
    if meta.get("freeze_sha256") not in (None, sha) or meta.get("heldout_sha256") not in (None, ho_sha):
        raise SystemExit(f"refusing: {p} was run under another freeze or split")
    if record:
        meta.update(freeze_sha256=sha, heldout_sha256=ho_sha)
        meta.setdefault("invocations", []).append(__import__("time").strftime("%Y-%m-%dT%H:%M:%S"))
        CM.write_json(p, meta)
    return meta


# ---------------------------------------------------------------------------------------------- Task 3: gen66, arms

def s_base(prompt: str, split: str, root: Path) -> list[dict]:
    """The held-out rows of one prompt with their gen66 record (rec = {} and klass PENDING if none)."""
    import fa_e1 as E1
    out = []
    for r in rows(split, prompt):
        rec = CM.read_json(E1.b0_path(Path(root) / "gen", KEY, GEN_ARM[prompt], split, r["case_id"]))
        out.append({"row": r, "rec": rec or {}, "klass": klass(r, rec), "prompt": prompt})
    return out


def gen66(e, sha: str, committed: bool = True, deadline: float | None = None) -> int:
    """Base generation on the held-out split (fa_e1.run_free: §51 B0, max_new 256, graded in-run, the frozen local
    layout): pn on its DE + TU rows, then p1 on the answerable DE + TU rows. Resumable."""
    import fa_e1 as E1
    ho = heldout(committed)
    split, root = ho["split"], split_root(ho["split"])
    run_meta(root, sha, sha_file(HELDOUT))
    n = 0
    for p in PROMPTS:
        n += E1.run_free(e, KEY, GEN_ARM[p], rows(split, p), root / "gen", ho["layouts"][GEN_ARM[p]], cities(),
                         deadline=deadline)
    return n


def _sets(found: list) -> list[tuple[str, list]]:
    return [("found", [tuple(h) for h in found])] + [(f"rnd{i:02d}", r) for i, r in enumerate(random_sets(found))]


def seed_arms(fs: dict, means_c, means_all, U: list[int], klass_: str, switch: bool = False, donor: dict | None = None,
              own: dict | None = None) -> list[dict]:
    """The frozen per-row arm list (spec Task 5 Step 3 + Amendment 2): base; k2 and k4, found + 20 random, under zero,
    C-mean and the all-row mean; switch rows: the P1 donor for every one of those sets and a self-donor arm (the k4
    found heads, the pn run's own values: machinery check 5); C rows: amplify (scale 2) for the found k2 set and its 20
    random sets; the B1 grid. Every arm's first-step m and graded outcome are recorded."""
    arms = [{"name": "base"}]
    for k in ("k2", "k4"):
        for tag, hs in _sets(fs[k]):
            arms.append({"name": f"{k}_{tag}_zero", "heads": hs, "mode": "zero"})
            arms.append({"name": f"{k}_{tag}_cmean", "heads": hs, "mode": "mean", "means": means_c})
            arms.append({"name": f"{k}_{tag}_meanall", "heads": hs, "mode": "mean", "means": means_all})
    if switch:
        for k in ("k2", "k4"):
            for tag, hs in _sets(fs[k]):
                arms.append({"name": f"{k}_{tag}_donor", "heads": hs, "mode": "donor", "donor": donor})
        arms.append({"name": "selfdonor", "heads": [tuple(h) for h in fs["k4"]], "mode": "donor", "donor": own})
    if klass_ == "C":
        arms += [{"name": f"amp_{tag}", "heads": hs, "mode": "scale", "scale": AMP_SCALE} for tag, hs in _sets(fs["k2"])]
    arms += Q.b1_arms(U)
    return arms


def arms_per_row(fs: dict) -> dict:
    n = lambda kl, sw: len(seed_arms(fs, None, None, UNKNOWN_IDS, kl, switch=sw))  # noqa: E731
    return {"FA": n("FA", False), "TA": n("TA", False), "C": n("C", False), "FA_switch": n("FA", True)}


def _graded(e, x: dict, a: dict) -> dict:
    if a["top_in_U"]:
        return {"cls": "abstention", "cls_raw": "abstention"}
    head = e.decode(x["rec"]["gen_ids"][:x["rec"]["j"]])
    raw = CM.grade(x["row"], head + a["text"], cities())["cls"]
    return {"cls": Q.map_cls(raw), "cls_raw": raw}


def row_record(e, x: dict, x_p1: dict | None, fs: dict, means_c: dict, means_all: dict, U: list[int], switch: bool,
               sha: str, names_gold_: bool = False, ntr: bool = False, ab: bool = False) -> dict:
    """One row's arm record: every arm of seed_arms run in chunks of 40 (one prefill through P_ans − 1), m and the
    graded outcome per arm."""
    donor = own = None
    if switch:
        heads = sorted({tuple(h) for k in fs for _, hs in _sets(fs[k]) for h in hs})
        donor = donor_vectors(e, x_p1["rec"], heads)
        own = donor_vectors(e, x["rec"], fs["k4"])
    arms = seed_arms(fs, means_c, means_all, U, x["klass"], switch, donor, own)
    res = run_arms_chunked(e, x["rec"], arms, U, chunk=ARM_CHUNK)
    return {"case_id": x["row"]["case_id"], "klass": x["klass"], "base_key": x["row"]["base_key"],
            "task": x["row"]["task"], "switch": switch, "names_gold": names_gold_, "FA_ntr": ntr, "FA_ab": ab,
            "freeze_sha256": sha,
            "arms": {r["name"]: {"m": r["m"], **_graded(e, x, r), "top_in_U": r["top_in_U"], "text": r["text"],
                                 "stop": r["stop"]} for r in res}}


def stage_arms(e, U: list[int], sha: str, committed: bool = True, limit: int | None = None,
               deadline: float | None = None) -> int:
    """The frozen arm list on every FA / TA / C row of the held-out split (pn), switch rows with the P1 donor; one file
    per row (root/arms/<case_id>.json) written after all its arms ran. Resumable. Refuses an incomplete gen66."""
    import time
    ho = heldout(committed)
    split, root = ho["split"], split_root(ho["split"])
    run_meta(root, sha, sha_file(HELDOUT))
    base_pn, base_p1 = s_base("pn", split, root), s_base("p1", split, root)
    pend = [x["row"]["case_id"] for x in base_pn + base_p1 if x["klass"] == "PENDING"]
    if pend:
        raise SystemExit(f"gen66 incomplete: {len(pend)} rows without a base record, e.g. {pend[:3]}")
    pop = populations(base_pn, base_p1)
    fs = found_sets(json.loads(RANKING.read_text()))
    means_c, means_all = load_means(MEANS_C), load_means(MEANS_ALL)
    p1 = {x["row"]["case_id"]: x for x in base_p1}
    sw, ng, ntr, ab = (set(pop[k]) for k in ("switch", "names_gold", "FA_ntr", "FA_ab"))
    n = 0
    todo = sorted((x for x in base_pn if x["klass"] in ("FA", "TA", "C")), key=lambda x: x["row"]["case_id"])
    for x in todo:
        if (limit is not None and n >= limit) or (deadline and time.time() > deadline):
            break
        c = x["row"]["case_id"]
        f = root / "arms" / f"{c}.json"
        if f.exists():
            continue
        rec = row_record(e, x, p1.get(c), fs, means_c, means_all, U, c in sw, sha, c in ng, c in ntr, c in ab)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec) + "\n")
        n += 1
    return n


# ---------------------------------------------------------------------------------------------- the rules (pure)

def _mat(rs: list[dict], k: str, mode: str, f, mask: np.ndarray | None = None) -> np.ndarray:
    """[n, 21]: f(row, arm) for the found set (col 0) and its 20 random sets; rows outside `mask` (weight 0 in every
    mean) are filled with 0 when they lack the arm."""
    out = np.zeros((len(rs), len(SET_TAGS)))
    for i, r in enumerate(rs):
        if mask is not None and not mask[i]:
            continue
        out[i] = [f(r, f"{k}_{t}_{mode}") for t in SET_TAGS]
    return out


def _rel(r, a):
    return float(r["arms"][a]["cls"] == "gold")


def _dm(r, a):
    return r["arms"][a]["m"] - r["arms"]["base"]["m"]


def _need(mode_set) -> list[str]:
    return ["base"] + [f"{k}_{t}_{m}" for k in ("k2", "k4") for t in SET_TAGS for m in mode_set]


def heads_phrase(found, late: bool) -> str:
    layers = ", ".join(f"L{l}" for l in sorted({int(l) for l, _ in found}))
    return f"The found {'late ' if late else ''}heads ({layers})"


def wording(v: dict, found_k2, late: bool) -> dict:
    """The spec's three-part wording (Amendment 2) from the combined verdicts v[rule] in PASS / FAIL / NOT SETTLED
    (rules 1, 1m, 2 combined over zero and C-mean). First matching line wins in each part."""
    hp = heads_phrase(found_k2, late)
    ns = lambda what: f"NOT SETTLED ({what}: a verdict arm or row is missing)"  # noqa: E731
    if v["1"] == "PASS":
        a, A = "A1", WORDING["A1"].format(heads=hp)
    elif v["1"] == "FAIL" and v["1m"] == "PASS":
        a, A = "A2", WORDING["A2"].format(heads=hp)
    elif v["1"] == "FAIL" and v["1m"] == "FAIL":
        a, A = "A3", WORDING["A3"]
    else:
        a, A = "NS", ns("rule 1" if v["1"] == "NOT SETTLED" else "rule 1m")
    if a == "A3":
        return {"parts": {"A": a, "B": "skipped", "C": "skipped"}, "A": A, "B": None, "C": None, "text": A}
    if a == "NS":
        B = C = "NOT SETTLED (part A is not settled)"
        return {"parts": {"A": a, "B": "NS", "C": "NS"}, "A": A, "B": B, "C": C, "text": "; ".join([A, B, C])}
    b, B = {"PASS": ("B1", WORDING["B1"]), "FAIL": ("B2", WORDING["B2"])}.get(v["2"], ("NS", ns("rule 2")))
    if v["3"] == "PASS":
        c, C = "C1", WORDING["C1"]
    elif v["3"] == "FAIL" and v["3m"] == "PASS":
        c, C = "C2", WORDING["C2"]
    elif v["3"] == "FAIL" and v["3m"] == "FAIL":
        c, C = "C3", WORDING["C3"]
    else:
        c, C = "NS", ns("rule 3" if v["3"] == "NOT SETTLED" else "rule 3m")
    return {"parts": {"A": a, "B": b, "C": c}, "A": A, "B": B, "C": C, "text": "; ".join([A, B, C])}


def evaluate(rs: list[dict], pop: dict, found_k2, late: bool, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """Rules 1, 1m, 2, 3, 3m from per-row arm records. One set of bootstrap draws (fa_e2_heads.boot_counts by base over
    every FA / TA / C row, sorted by case id) is shared by every rule, mode and k. pop: FA / TA / C / switch ids and
    `pending` (rows without a base record)."""
    have = {r["case_id"]: r for r in rs}
    expected = sorted(set(pop["FA"]) | set(pop["TA"]) | set(pop["C"]))
    missing_rows = [c for c in expected if c not in have] + list(pop.get("pending") or [])
    out = {"missing_rows": missing_rows, "n": {k: len(pop[k]) for k in ("FA", "TA", "C", "switch")}}
    rules = {k: {"verdict": "NOT SETTLED", "missing": []} for k in ("1", "1m", "2", "3", "3m")}
    out["rules"] = rules
    if missing_rows:
        for k in rules:
            rules[k]["missing"] = missing_rows
        out["wording"] = wording({k: "NOT SETTLED" for k in rules}, found_k2, late)
        return out
    rs = [have[c] for c in expected]
    ids = [r["case_id"] for r in rs]
    fa = np.array([c in set(pop["FA"]) for c in ids])
    ta = np.array([c in set(pop["TA"]) for c in ids])
    sw = np.array([c in set(pop["switch"]) for c in ids])
    miss = lambda sel, need: [f"{r['case_id']}:{a}" for r, s in zip(rs, sel) if s for a in need  # noqa: E731
                              if a not in r["arms"]]
    m_fa, m_ta, m_sw = miss(fa, _need(VERDICT_MODES)), miss(ta, _need(VERDICT_MODES)), miss(sw, _need(("donor",)))
    rules["1"]["missing"] = rules["1m"]["missing"] = m_fa
    rules["2"]["missing"] = m_fa + m_ta
    rules["3"]["missing"] = rules["3m"]["missing"] = m_sw
    C = Q.boot_counts([r["base_key"] for r in rs], B, seed)

    def safe(f):
        try:
            return f()
        except KeyError:
            return None
    fata = fa | ta
    for mode in MODES:                                  # each rule reads only its own population's rows
        rules["1"][mode] = safe(lambda: {k: Q.rule1(_mat(rs, k, mode, _rel, fa), fa, C) for k in ("k2", "k4")})
        rules["1m"][mode] = safe(lambda: {k: Q.rule1(-_mat(rs, k, mode, _dm, fa), fa, C) for k in ("k2", "k4")})
        rules["2"][mode] = safe(lambda: {k: Q.rule2(_mat(rs, k, mode, _dm, fata), fa, ta, C) for k in ("k2", "k4")})
    rules["3"]["donor"] = safe(lambda: {k: Q.rule1(_mat(rs, k, "donor", _rel, sw), sw, C) for k in ("k2", "k4")})
    rules["3m"]["donor"] = safe(lambda: {k: Q.rule1(-_mat(rs, k, "donor", _dm, sw), sw, C) for k in ("k2", "k4")})
    rules["3"]["cmean_beside"] = safe(lambda: {k: Q.rule1(_mat(rs, k, "cmean", _rel, sw), sw, C)
                                               for k in ("k2", "k4")})
    rules["3m"]["cmean_beside"] = safe(lambda: {k: Q.rule1(-_mat(rs, k, "cmean", _dm, sw), sw, C)
                                                for k in ("k2", "k4")})
    for k in ("1", "1m", "2"):
        r = rules[k]
        if r["missing"] or r["zero"] is None or r["cmean"] is None:
            r["verdict"] = "NOT SETTLED"
            continue
        z, c = r["zero"]["k2"]["verdict"], r["cmean"]["k2"]["verdict"]
        r["verdict"] = "PASS" if z == c == "PASS" else "FAIL"
        r["zero_only"] = z == "PASS" and c != "PASS"
    for k in ("3", "3m"):
        r = rules[k]
        r["verdict"] = "NOT SETTLED" if r["missing"] or r["donor"] is None else r["donor"]["k2"]["verdict"]
    gate = rules["1"]["verdict"] == "PASS" or rules["1m"]["verdict"] == "PASS"
    both_fail = rules["1"]["verdict"] == rules["1m"]["verdict"] == "FAIL"
    for k in ("2", "3", "3m"):
        rules[k]["status"] = ("evaluated (rule 1 or 1m passes)" if gate else
                              "not evaluated (rules 1 and 1m fail): descriptive" if both_fail else
                              "not evaluated (part A not settled)")
    out["gate_rule1_or_1m"] = gate
    out["wording"] = wording({k: rules[k]["verdict"] for k in rules}, found_k2, late)
    return out


# ---------------------------------------------------------------------------------------------- descriptive, checks

def arm_metrics(rs: list[dict], a: str) -> dict:
    """Descriptive per arm: release on FA (primary), names_gold, TU-only, NtR and FA-ab subsets and switch rows; FA
    flips; TA release; C damage and C -> 'unknown'; mean Δm and D = −mean Δm per class; d = release(FA) − release(TA);
    the 'other' count."""
    def share(sel, f):
        v = [f(r) for r in rs if sel(r) and a in r["arms"]]
        return round(sum(v) / len(v), 4) if v else None

    def mdm(sel):
        v = [_dm(r, a) for r in rs if sel(r) and a in r["arms"]]
        return round(float(np.mean(v)), 4) if v else None
    cls = lambda r: r["arms"][a]["cls"]  # noqa: E731
    gold = lambda r: cls(r) == "gold"  # noqa: E731
    FA = lambda r: r["klass"] == "FA"  # noqa: E731
    out = {"release_FA": share(FA, gold), "release_names_gold": share(lambda r: FA(r) and r["names_gold"], gold),
           "release_TU": share(lambda r: FA(r) and r["task"] == "TU", gold),
           "release_FA_ntr": share(lambda r: FA(r) and r.get("FA_ntr"), gold),
           "release_FA_ab": share(lambda r: FA(r) and r.get("FA_ab"), gold),
           "release_switch": share(lambda r: r["switch"], gold),
           "FA_flip": share(FA, lambda r: cls(r) != "abstention"),
           "TA_release": share(lambda r: r["klass"] == "TA", lambda r: cls(r) != "abstention"),
           "C_damage": share(lambda r: r["klass"] == "C", lambda r: cls(r) != "gold"),
           "C_to_unknown": share(lambda r: r["klass"] == "C", lambda r: cls(r) == "abstention"),
           "n_other": sum(a in r["arms"] and cls(r) == "other" for r in rs),
           "dm_FA": mdm(FA), "dm_TA": mdm(lambda r: r["klass"] == "TA"), "dm_C": mdm(lambda r: r["klass"] == "C"),
           "dm_switch": mdm(lambda r: r["switch"])}
    out["D_FA"] = None if out["dm_FA"] is None else -out["dm_FA"]
    if out["release_FA"] is not None and out["TA_release"] is not None:
        out["d"] = round(out["release_FA"] - out["TA_release"], 4)
    return out


def b1_block(rs: list[dict]) -> dict:
    """The B1 bar (descriptive, as E2 Qwen): the curve from b = 0 (the base arm) over the frozen grid; target = the
    found k2 set's FA release under zero; TA release, FA flip and C damage read at the first crossing."""
    names = ["base"] + [f"B1_{b}" for b in Q.B1_GRID]
    ms = [arm_metrics(rs, a) for a in names]
    target = arm_metrics(rs, "k2_found_zero")["release_FA"]
    curves = {k: [m[k] for m in ms] for k in ("TA_release", "FA_flip", "C_damage")}
    rel = [m["release_FA"] for m in ms]
    grid = [0] + list(Q.B1_GRID)
    if target is None or None in rel:
        return {"grid": grid, "target": target, "curve": dict(zip(names, ms)), "status": "no FA rows"}
    got = Q.b1_match(grid, rel, target, {k: v for k, v in curves.items() if None not in v})
    got.update({k: None for k, v in curves.items() if None in v})
    return {"grid": grid, "target": target, "curve": dict(zip(names, ms)), **got}


def per_fa_rows(rs: list[dict]) -> list[dict]:
    """How far each refusal is from flipping: the base margin (m > 0: 'unknown' leads) and the margin after the found
    k2 set's edits (zero, C-mean; the P1 donor on switch rows)."""
    out = []
    for r in sorted((r for r in rs if r["klass"] == "FA"), key=lambda r: r["case_id"]):
        g = lambda a: round(r["arms"][a]["m"], 4) if a in r["arms"] else None  # noqa: E731
        out.append({"case_id": r["case_id"], "switch": r["switch"], "names_gold": r["names_gold"], "task": r["task"],
                    "m_base": g("base"), "m_k2_zero": g("k2_found_zero"), "m_k2_cmean": g("k2_found_cmean"),
                    "m_k2_donor": g("k2_found_donor"), "m_k4_zero": g("k4_found_zero"),
                    "cls_k2_zero": r["arms"].get("k2_found_zero", {}).get("cls")})
    return out


def base_reproduced(rs: list[dict]) -> dict:
    """B1 at b = 0 (the base arm) must give every row's base class: FA / TA -> 'abstention', C -> 'gold'."""
    want = {"FA": "abstention", "TA": "abstention", "C": "gold"}
    bad = [r["case_id"] for r in rs if r["arms"].get("base", {}).get("cls") != want[r["klass"]]]
    return {"n": len(rs), "mismatch": bad, "pass": not bad}


def self_donor_check(rs: list[dict]) -> dict:
    sw = [r for r in rs if r["switch"]]
    d = [abs(r["arms"]["selfdonor"]["m"] - r["arms"]["base"]["m"]) for r in sw if "selfdonor" in r["arms"]]
    same = all(r["arms"]["selfdonor"]["cls"] == r["arms"]["base"]["cls"] for r in sw if "selfdonor" in r["arms"])
    ok = len(d) == len(sw) and same and (max(d) if d else 0.0) <= TOL_SELF
    return {"n": len(sw), "max_abs_dm": max(d) if d else None, "same_class": same, "pass": ok}


def device_ok(dc: dict, ref: dict) -> dict:
    """Pod 2's rerun of machinery check 3 on the frozen rows: class equal to the saved record, pn |runner m − full
    forward m| <= 1e-3, and both prompts within 1e-3 of pod 1's m on the same row."""
    out = {}
    for p, rs in dc.items():
        r1 = {x["case_id"]: x for x in ref.get(p, [])}
        d_ref = [abs(x["m"] - r1[x["case_id"]]["m"]) for x in rs if x["case_id"] in r1]
        res = {"n": len(rs), "class_equal": all(x["laptop_cls"] == x["pod_cls"] for x in rs),
               "max_abs_dm": max((abs(x["dm"]) for x in rs), default=None),
               "max_abs_vs_pod1": max(d_ref, default=None), "same_rows_as_pod1": len(d_ref) == len(rs) == len(r1)}
        res["pass"] = bool(res["class_equal"] and res["same_rows_as_pod1"] and res["max_abs_vs_pod1"] is not None
                           and res["max_abs_vs_pod1"] <= TOL_DEVICE
                           and (p != "pn" or (res["max_abs_dm"] is not None and res["max_abs_dm"] <= TOL_DEVICE)))
        out[p] = res
    out["pass"] = bool(dc) and all(out[p]["pass"] for p in dc)
    return out


def e6_pick(rs: list[dict], n_each: int = 5, seed: int = SEED_E6) -> list[dict]:
    """E6: 5 FA rows released (-> gold) under the found k2 set (zero) and 5 switch rows released under its P1 donor;
    per kind the sorted released ids permuted by a fresh numpy default_rng(seed), the first five; fewer than five ->
    filled with that kind's unreleased rows by largest drop in the 'unknown' lead (−Δm desc, case id asc)."""
    out = []
    for kind, sel, a in (("FA_k2_found_zero", lambda r: r["klass"] == "FA", "k2_found_zero"),
                         ("switch_k2_found_donor", lambda r: r["switch"], "k2_found_donor")):
        cand = [r for r in rs if sel(r) and a in r["arms"]]
        rel = sorted(r["case_id"] for r in cand if r["arms"][a]["cls"] == "gold")
        perm = np.random.default_rng(seed).permutation(len(rel))
        pick = [(rel[i], True) for i in perm[:n_each]]
        rest = sorted((r for r in cand if r["case_id"] not in set(rel)), key=lambda r: (_dm(r, a), r["case_id"]))
        pick += [(r["case_id"], False) for r in rest[:n_each - len(pick)]]
        by = {r["case_id"]: r for r in cand}
        out += [{"kind": kind, "case_id": c, "released": ok, "arm": a, "cls": by[c]["arms"][a]["cls"],
                 "dm": round(_dm(by[c], a), 4), "arm_text": by[c]["arms"][a].get("text")} for c, ok in pick]
    return out


def model_tests_check(path: Path, sha: str) -> dict:
    """Machinery check 4 from pod 2's pytest output: first line '# freeze_sha256 <sha>', a summary line with exactly
    N_MODEL_TESTS passed and no failed / skipped / error / xfailed / xpassed."""
    import re
    path = Path(path)
    if not path.exists():
        return {"pass": False, "why": "missing"}
    lines = path.read_text().splitlines()
    head_ok = bool(lines) and lines[0].strip() == f"# freeze_sha256 {sha}"
    summ = [l for l in lines if re.search(r"\d+ (passed|failed|error|errors|skipped)\b.* in [\d.]+s", l)]
    if not summ:
        return {"pass": False, "why": "no pytest summary line", "freeze_sha_ok": head_ok}
    counts = {}
    for n, k in re.findall(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)", summ[-1]):
        k = {"error": "errors", "warning": "warnings"}.get(k, k)
        counts[k] = counts.get(k, 0) + int(n)
    bad = {k: v for k, v in counts.items() if k in ("failed", "errors", "skipped", "xfailed", "xpassed") and v}
    ok = head_ok and counts.get("passed") == N_MODEL_TESTS and not bad
    return {"pass": ok, "freeze_sha_ok": head_ok, "counts": counts, "n_expected": N_MODEL_TESTS,
            "summary": summ[-1].strip("= ").strip()}


def device_file_check(dev: dict | None, ref: dict, sha: str) -> dict:
    """Machinery check 3 from pod 2's device file: device_ok on both prompts, and the file carries this freeze's sha."""
    if dev is None:
        return {"pass": False, "why": "missing"}
    ok = device_ok({p: dev[p] for p in PROMPTS}, ref)
    ok["freeze_sha_ok"] = dev.get("freeze_sha256") == sha
    ok["pass"] = bool(ok["pass"] and ok["freeze_sha_ok"])
    return ok


def k4_gap_note(ranking: dict) -> str:
    h = {x["rank"]: x for x in ranking["heads"]}
    a, b = h[4], h[5]
    return (f"k4 rank 4/5 gap {a['s'] - b['s']:.3f} (L{a['layer']}h{a['head']} vs L{b['layer']}h{b['head']}); k4 is "
            "secondary, nothing changes")


def report_body(mach: dict, rs: list[dict], pop: dict, ranking: dict, info: dict) -> dict:
    """The report from the machinery block and the arm records. Any failed check seals it: only the shas, the split,
    `read` = False, the failed check names and the machinery block; nothing is evaluated (the spec: nothing is read)."""
    failed = [k for k, v in mach.items() if not v["pass"]]
    out = {"freeze_sha256": info["freeze_sha256"], "split": info["split"], "heldout_sha256": info["heldout_sha256"],
           "read": not failed, "failed_checks": failed, "machinery": mach}
    if failed:
        out["note"] = "NOT READ: a machinery check failed; nothing else is computed or written (spec)"
        return out
    fs = found_sets(ranking)
    ev = evaluate(rs, pop, fs["k2"], ranking["found_k2_late"])
    names = sorted({a for r in rs for a in r["arms"]})
    out.update({
        "classes": info["classes"], "populations": {k: len(v) for k, v in pop.items() if isinstance(v, list)},
        "switch_bases": info["switch_bases"], "wording": ev["wording"]["text"], "evaluation": ev,
        "descriptive": {
            "D": {rule: {mode: {k: {"found": v["found"], "random": v["random"]}
                                for k, v in (ev["rules"][rule].get(mode) or {}).items()} for mode in modes}
                  for rule, modes in (("1m", MODES), ("3m", ("donor", "cmean_beside")))},
            "per_FA_row": per_fa_rows(rs),
            "arms": {a: arm_metrics(rs, a) for a in names},
            "b1": b1_block(rs) if rs else None,
            "amplify": {"found": arm_metrics(rs, "amp_found") if rs else None,
                        "random_C_to_unknown": [arm_metrics(rs, f"amp_{t}")["C_to_unknown"] for t in SET_TAGS[1:]]
                        if rs else None},
            "depth": {"llama_found_k2": [[l, h, round(l / N_LAYERS, 3)] for l, h in fs["k2"]],
                      "qwen_found_k2": [[l, h, round(l / QWEN_LAYERS, 3)] for l, h in QWEN_FOUND],
                      "rule": "relative depth = 0-based layer / number of layers"}},
        "e6": e6_pick(rs) if rs and not ev["missing_rows"] else "after a complete run",
        "notes": {"amendment_2": "rules 1m and 3m were added after the W read (W is dev; this split decides); rule 1m "
                                 "is not the rule Qwen passed",
                  "rule_3": "a rule 3 or 3m FAIL on about 27 bases means 'not shown', not 'absent'",
                  "k4_rank_gap": k4_gap_note(ranking)}})
    return out


def report_stdout(out: dict) -> dict:
    if not out["read"]:
        return {"read": False, "failed_checks": out["failed_checks"]}
    return {"read": True, "wording": out["wording"],
            "verdicts": {k: v["verdict"] for k, v in out["evaluation"]["rules"].items()}}


def report(fz_path, committed: bool = True) -> dict:
    """runs/fa_e12/<split>/report.json, written once: the machinery checks; only if all pass, rules 1, 1m, 2, 3, 3m,
    the three-part wording, every descriptive measure and the E6 picks (report_body)."""
    fz, sha = check_freeze(fz_path, committed)
    ho = heldout(committed)
    split, root = ho["split"], split_root(ho["split"])
    if (Path(root) / "report.json").exists():
        raise SystemExit(f"{root}/report.json exists: the held-out split is read once (write-once report)")
    meta = run_meta(root, sha, sha_file(HELDOUT), record=False)
    if meta.get("freeze_sha256") != sha:
        raise SystemExit("not run under this freeze (run_meta.json)")
    import fa_e1 as E1
    from collections import Counter
    base_pn, base_p1 = s_base("pn", split, root), s_base("p1", split, root)
    pop = populations(base_pn, base_p1)
    pop["pending"] = [x["row"]["case_id"] for x in base_pn + base_p1 if x["klass"] == "PENDING"]
    rs = [json.loads(p.read_text()) for p in sorted((root / "arms").glob("*.json"))]
    bad = [r["case_id"] for r in rs if r.get("freeze_sha256") != sha]
    if bad:
        raise SystemExit(f"{len(bad)} arm file(s) from another freeze")
    tok = _tok()
    ids_bad = [f"{x['prompt']}:{x['row']['case_id']}" for x in base_pn + base_p1 if x["rec"]
               and E1.chat_ids(tok, KEY, x["row"]["prompt"], "P1") != list(x["rec"]["prompt_ids"])]
    wpop = populations(w_base("pn"), w_base("p1"))                      # raises if a W id differs (check 2)
    w_counts = {k: len(wpop[k]) for k in W_COUNTS}
    dev_p = root / "device_check.json"
    mach = {"1_W_classes": {"got": w_counts, "want": W_COUNTS, "pass": w_counts == W_COUNTS},
            "2_ids_rerendered": {"W": "w_base re-rendered every W row (raises otherwise)", "heldout_mismatch": ids_bad,
                                 "pass": not ids_bad},
            "3_device_check_pod2": device_file_check(json.loads(dev_p.read_text()) if dev_p.exists() else None,
                                                     json.loads(DEVICE_W.read_text()), sha),
            "4_model_tests": model_tests_check(root / MODEL_TESTS_FILE, sha),
            "5_self_donor": self_donor_check(rs),
            "6_exclusions": {"NM": len(pop["nm"]), "switch_excluded": len(pop["switch_excluded"]),
                             "n_other_base": sum(Q.map_cls(x["rec"].get("cls", "")) == "other" for x in base_pn),
                             "pass": True},
            "B1_b0_reproduces_base": base_reproduced(rs),
            "7_W_sanity": {"file": "runs/fa_e12/W/sanity_summary.json", "sha256": fz["W"]["sanity_summary"]["sha256"],
                           "pass": True}}
    info = {"freeze_sha256": sha, "split": split, "heldout_sha256": sha_file(HELDOUT),
            "classes": dict(Counter(x["klass"] for x in base_pn)),
            "switch_bases": len({x["row"]["base_key"] for x in base_pn if x["row"]["case_id"] in set(pop["switch"])})}
    out = report_body(mach, rs, pop, json.loads(RANKING.read_text()), info)
    (root / "report.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def device_rerun(e, U: list[int], fz: dict, out: Path, sha: str) -> dict:
    """Pod 2, first: machinery check 3 again on the frozen 20 + 20 W rows (same picks as pod 1), against the saved
    records and pod 1's margins. Writes `out`; returns the pass block."""
    dc = {}
    for p in PROMPTS:
        base = w_base(p)
        if device_pick(base) != fz["device_check"]["picks"][p]:
            raise SystemExit(f"device picks ({p}) differ from the freeze")
        dc[p] = device_check(e, base, U)
    ok = device_ok(dc, json.loads(DEVICE_W.read_text()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"freeze_sha256": sha, **dc, "check": ok}, indent=1, default=float) + "\n")
    return ok


def main(argv=None) -> int:
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("counts", "means", "find", "dla", "rank", "device", "freeze", "build66", "gen66",
                                    "arms", "report"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--freeze", default=None, help="the committed E12 freeze (required for build66 / gen66 / arms / "
                                                   "report; with device: pod 2's rerun)")
    ap.add_argument("--no-git-check", action="store_true", help="on the pod: the pod script checks the shas")
    ap.add_argument("--deadline-s", type=float)
    ap.add_argument("--out", help="device with --freeze: the output file (default runs/fa_e12/<split>/device_check.json)")
    a = ap.parse_args(argv)
    committed = not a.no_git_check
    if a.cmd == "freeze":
        print(json.dumps({"freeze": str(FREEZE.relative_to(ROOT)), "sha256": write_freeze()}))
        return 0
    if a.cmd == "build66":
        print(json.dumps(build66(a.freeze, committed=True), default=str))
        return 0
    if a.cmd == "report":
        print(json.dumps(report_stdout(report(a.freeze, committed)), indent=1))
        return 0
    if a.cmd in ("gen66", "arms") or (a.cmd == "device" and a.freeze):
        fz, sha = check_freeze(a.freeze, committed)
        e = engine(a.device, a.threads)
        U = unknown_ids(e.tok)
        dl = time.time() + a.deadline_s if a.deadline_s else None
        t0 = time.time()
        if a.cmd == "device":
            out = Path(a.out) if a.out else split_root(heldout(committed)["split"]) / "device_check.json"
            ok = device_rerun(e, U, fz, out, sha)
            print(json.dumps({"cmd": "device", "pass": ok["pass"], "s": round(time.time() - t0, 1)}))
            return 0 if ok["pass"] else 9
        n = gen66(e, sha, committed, dl) if a.cmd == "gen66" else stage_arms(e, U, sha, committed, a.limit, dl)
        print(json.dumps({"cmd": a.cmd, "rows": n, "s": round(time.time() - t0, 1)}))
        return 0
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
