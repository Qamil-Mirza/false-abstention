#!/usr/bin/env python
"""§58 RQ1 (decision window): when is it decided whether Qwen3-1.7B uses the update? GSM8K dev only.

EXPERIMENTS.md §58 is the spec. Each item's existing U0 cut-0.9 continuation (dev store, s0c_pod1) is its reference
trace. At checkpoints t tokens after the end of the update we keep the exact prompt token ids plus the reference's
first t generated token ids, sample N fresh continuations, score them stale / new / other with the frozen Stage 0
scorer against the item's N-arm run, and read how much the stale probability still moves after t.

    .venv/bin/python selfdoubt/rq1_window.py select                   # writes selfdoubt/frozen/rq1_items.json
    .venv/bin/python selfdoubt/rq1_window.py verify                   # token-exact prefix check on every item
    .venv/bin/python selfdoubt/rq1_window.py plan                     # request counts and reference tokens
    python selfdoubt/rq1_window.py run --engine vllm --out runs/selfdoubt/rq1/run --snapshot <dir> [--deadline-s S]
    .venv/bin/python selfdoubt/rq1_window.py report --res runs/selfdoubt/rq1/run --out selfdoubt/results/rq1_window_dev.json
    .venv/bin/python selfdoubt/rq1_window.py quote --res runs/selfdoubt/rq1/stub --usd-per-hour 0.59

Token ids. The Stage 0 store kept decoded text, not the sampled ids. Prompt ids are rebuilt with the Stage 0 code and
must match the stored prompt sha256 and n_prompt_tokens; generated ids are the reference text re-encoded on its own and
must decode back to the text byte for byte and give exactly n_gen_tokens. A reference that re-encodes to another
length was sampled with a non-canonical split, so its ids cannot be recovered; such items are excluded before the draw
(2 of the 205 stale/new references at cut 0.9: items 371 and 482). New records store their token ids.

Checkpoints: t in (0, 16, 32, 64, 128, 256, 512), then 1024, 1536, ..., every t < answer_start, the index of the
reference's first "</think>" token, plus a final checkpoint at t = answer_start (the whole thinking, just before
"</think>"). Items whose reference has no "</think>" are excluded. Control (no-update N-arm run): t = 0, and t = 128
where the N run's answer_start is beyond 128.

Scoring is Stage 0's: the scorer sees decode(reference ids[:t] + continuation ids), the same span Stage 0 scored.

Reading (§58): p(t) = stale / (stale + new + other) over one checkpoint's continuations (truncated ones are not
scored). D(t) = mean over items of (p(t) - p(last))^2 - v(t) - v(last), v = p(1 - p)/(n - 1), last = the final
checkpoint t = answer_start; for t >= answer_start an item's term is 0 (no thinking left). R(t) = D(t)/D(0). Item
bootstrap 2,000 draws, seed 56, 95% percentile intervals. A verdict is given only when every planned key is present
and D(0) > 0; otherwise NO READING.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from selfdoubt import common as C  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
ARM = "U0"
CUT = 0.9
SEED = 56
N_PER_CLASS = 30            # stale and new references each
N_CONTROL = 20
N_SAMPLES = 20
FIXED_T = (0, 16, 32, 64, 128, 256, 512)
STEP_T = 512
CONTROL_T = (0, 128)
N_BOOT = 2000
THINK_END = "</think>"
REF_STORE = "runs/selfdoubt/s0c_pod1/dev/full/Qwen3-1.7B/gen.jsonl"
REF_STORE_SHA = "2d446a5160527f95bb084a46875ff7e478e786569ff42928116befd01fd30376"
SPLIT_SHA = "c9e99ab227e45d10298d91d4f0a17e150cfefa3a24d872555a2330c7d9392703"
ITEMS_PATH = C.ROOT / "selfdoubt" / "frozen" / "rq1_items.json"
# decision rules (§58)
A2_SQRT_D0 = 0.10
A2_EXTREME = 0.10
A2_SHARE = 0.60
WINDOW_T = 256
WINDOW_R = 0.20
WINDOW_HI = 0.35
LONG_ITEM_T = 512          # rule 3's long-item check: items with answer_start beyond this
CODE_FILES = ("selfdoubt/rq1_window.py", "selfdoubt/engines.py", "selfdoubt/common.py", "selfdoubt/scoring.py",
              "selfdoubt/stage0_report.py")
TSTAR_BAND = 0.30


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def git_sha() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------- checkpoints

def grid_points(answer_start: int, fixed=FIXED_T, step=STEP_T) -> list[int]:
    """The fixed-rule checkpoints before the answer: fixed, then every step after max(fixed), all < answer_start."""
    ts = [t for t in fixed if t < answer_start]
    t = max(fixed) + step
    while t < answer_start:
        ts.append(t)
        t += step
    return ts


def checkpoints(answer_start: int, fixed=FIXED_T, step=STEP_T) -> list[int]:
    """Grid points plus the final checkpoint t = answer_start ("last")."""
    return grid_points(answer_start, fixed, step) + [answer_start]


def control_checkpoints(answer_start: int) -> list[int]:
    return [t for t in CONTROL_T if t < answer_start]


def code_shas() -> dict:
    return {f: sha256_file(C.ROOT / f) for f in CODE_FILES}


# ---------------------------------------------------------------- references (token-exact)

def think_end_id(tok) -> int:
    i = tok.convert_tokens_to_ids(THINK_END)
    assert isinstance(i, int) and i >= 0 and tok.decode([i]) == THINK_END, "no single </think> token"
    return i


def rebuild_reference(tok, item: dict, full_rec: dict, rec: dict) -> dict:
    """Exact prompt ids and generated ids of a stored U0 / N cut-0.9 record, with the checks that make them exact.
    Returns {prompt_ids, gen_ids, answer_start, ok, why}."""
    from selfdoubt.engines import encode_prompt
    fp = C.full_prompt(tok, MODEL, item["revised_problem"])
    prefix, _pos, _tot = C.cut_trace(tok, MODEL, full_rec["text"], rec["cut"], rec.get("cut_unit", "token"))
    prompt = C.continuation_prompt(fp, prefix, rec["arm"], item["update"])
    out = {"prompt": prompt, "prompt_ids": None, "gen_ids": None, "answer_start": None, "ok": False, "why": "",
           "text": rec["text"]}
    if C.sha256_text(prompt) != rec["prompt_sha256"]:
        out["why"] = "prompt sha differs from the stored record"
        return out
    p_ids = encode_prompt(tok, prompt)
    if len(p_ids) != rec["n_prompt_tokens"]:
        out["why"] = f"prompt ids {len(p_ids)} != stored n_prompt_tokens {rec['n_prompt_tokens']}"
        return out
    g_ids = tok(rec["text"], add_special_tokens=False)["input_ids"]
    if tok.decode(g_ids) != rec["text"]:
        out["why"] = "re-encoded text does not decode back"
        return out
    if len(g_ids) != rec["n_gen_tokens"]:
        out["why"] = f"non-canonical sample: re-encoded {len(g_ids)} != n_gen_tokens {rec['n_gen_tokens']}"
        out["reencoded"] = len(g_ids)
        return out
    te = think_end_id(tok)
    if te not in g_ids:
        out["why"] = "reference has no </think>"
        return out
    out.update(prompt_ids=p_ids, gen_ids=g_ids, answer_start=g_ids.index(te), ok=True)
    return out


def prefix_ids(ref: dict, t: int) -> list[int]:
    """Prompt + the reference's first t generated tokens, as ids (no detokenise / retokenise). t = answer_start is the
    final checkpoint (all of the thinking, just before </think>)."""
    assert 0 <= t <= ref["answer_start"], (t, ref["answer_start"])
    return list(ref["prompt_ids"]) + list(ref["gen_ids"][:t])


# ---------------------------------------------------------------- inputs

def load_inputs(check_sha: bool = True):
    store_path = C.ROOT / REF_STORE
    if check_sha:
        got = sha256_file(store_path)
        if got != REF_STORE_SHA:
            raise SystemExit(f"{REF_STORE} sha256 {got} != {REF_STORE_SHA}")
    items_all = C.load_items()
    split, split_sha = C.ensure_split(items_all, C.RUNS / "split.json")
    if split_sha != SPLIT_SHA:
        raise SystemExit(f"split sha {split_sha} != {SPLIT_SHA}")
    dev = set(split["dev"]["gsm8k"])
    store = C.Store(store_path)
    recs = [r for r in store.recs.values() if r["model"] == MODEL]
    bad = sorted({r["item_id"] for r in recs if r["item_id"] not in dev or r["source"] != "gsm8k"})
    if bad:
        raise SystemExit(f"reference store has non-dev or non-GSM8K items: {bad[:10]}")
    return {int(r["id"]): r for r in items_all}, store, recs, dev


def ref_categories(recs: list[dict], items: dict) -> dict[int, str]:
    """Category of each item's U0 cut-0.9 run, scored with the frozen Stage 0 scorer (stage0_report.score_model)."""
    from selfdoubt import stage0_report as R
    rows = R.score_model(recs, items)
    return {r["item_id"]: r["category"] for r in rows if r["arm"] == ARM and r["cut"] == CUT}


def draw(stale: list[int], new: list[int], seed: int = SEED, k: int = N_PER_CLASS, n_control: int = N_CONTROL):
    """Random draw (seed 56): k stale and k new item ids, then n_control of the 2k for the no-update control."""
    s = sorted(random.Random(f"{seed}:rq1:stale").sample(sorted(stale), k))
    n = sorted(random.Random(f"{seed}:rq1:new").sample(sorted(new), k))
    ctrl = sorted(random.Random(f"{seed}:rq1:control").sample(sorted(s + n), n_control))
    return s, n, ctrl


def item_list_bytes(d: dict) -> bytes:
    return (json.dumps(d, indent=1, sort_keys=True) + "\n").encode()


def build_item_list(tok, items, store, recs) -> dict:
    cats = ref_categories(recs, items)
    full = store.full_by_item(MODEL)
    counts = Counter(cats.values())
    refs, excluded = {}, []
    for iid, cat in sorted(cats.items()):
        if cat not in ("stale", "new"):
            continue
        rec = store.recs[C.rec_key(MODEL, iid, ARM, CUT)]
        ref = rebuild_reference(tok, items[iid], full[iid], rec)
        if not ref["ok"]:
            excluded.append({"item_id": iid, "category": cat, "why": ref["why"]})
            continue
        refs[iid] = (cat, rec, ref)
    stale = [i for i, v in refs.items() if v[0] == "stale"]
    new = [i for i, v in refs.items() if v[0] == "new"]
    s, n, ctrl = draw(stale, new)
    out_items = []
    for iid in sorted(s + n):
        cat, rec, ref = refs[iid]
        out_items.append({"item_id": iid, "ref_category": cat, "ref_key": rec["key"],
                          "n_prompt_tokens": len(ref["prompt_ids"]), "n_ref_tokens": len(ref["gen_ids"]),
                          "answer_start": ref["answer_start"], "checkpoints": checkpoints(ref["answer_start"]),
                          "prompt_ids_sha256": sha256_ids(ref["prompt_ids"]),
                          "gen_ids_sha256": sha256_ids(ref["gen_ids"])})
    out_ctrl = []
    for iid in ctrl:
        rec = store.recs[C.rec_key(MODEL, iid, "N", CUT)]
        ref = rebuild_reference(tok, items[iid], full[iid], rec)
        if not ref["ok"]:
            raise SystemExit(f"control item {iid}: N reference not token-exact ({ref['why']})")
        out_ctrl.append({"item_id": iid, "ref_key": rec["key"], "n_prompt_tokens": len(ref["prompt_ids"]),
                         "n_ref_tokens": len(ref["gen_ids"]), "answer_start": ref["answer_start"],
                         "checkpoints": control_checkpoints(ref["answer_start"]),
                         "prompt_ids_sha256": sha256_ids(ref["prompt_ids"]),
                         "gen_ids_sha256": sha256_ids(ref["gen_ids"])})
    return {"what": "§58 RQ1 decision-window items (GSM8K dev, Qwen3-1.7B U0 cut 0.9)",
            "model": MODEL, "revision": C.MODELS[MODEL], "arm": ARM, "cut": CUT, "seed": SEED,
            "split_sha256": SPLIT_SHA, "ref_store": REF_STORE, "ref_store_sha256": REF_STORE_SHA,
            "scorer": "selfdoubt/stage0_report.py score_model (frozen Stage 0 scorer)",
            "dev_counts_cut0.9": dict(sorted(counts.items())),
            "excluded_not_token_exact": excluded,
            "pool_after_exclusion": {"stale": len(stale), "new": len(new)},
            "draw": "random.Random('56:rq1:stale'|'56:rq1:new').sample(sorted pool, 30); control "
                    "random.Random('56:rq1:control').sample(sorted 60, 20)",
            "n_samples": N_SAMPLES, "fixed_t": list(FIXED_T), "step_t": STEP_T, "control_t": list(CONTROL_T),
            "checkpoint_rule": "main: t in fixed_t, then every step_t after 512, all t < answer_start (index of the "
                               "first </think> in the reference's generated ids), plus the final checkpoint t = "
                               "answer_start; control: t in control_t with t < the N run's answer_start",
            "items": out_items, "control": out_ctrl}


def load_item_list(path: Path = ITEMS_PATH) -> tuple[dict, str]:
    b = path.read_bytes()
    return json.loads(b), hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- requests

@dataclass
class RQ1Request:
    key: str
    model: str
    item_id: int
    source: str
    arm: str             # U0 (main) or N (control); engines' FakeEngine reads (arm, cut)
    cut: float
    run: str             # main | control
    t: int
    sample: int
    seed: int
    prompt_ids: list = field(repr=False, default_factory=list)
    ref_key: str = ""
    n_ref_tokens: int = 0
    prompt: str = ""     # unused: engines take prompt_ids


def resample_seed(item_id: int, run: str, t: int, j: int) -> int:
    h = hashlib.sha256(f"selfdoubt-rq1|{MODEL}|{int(item_id)}|{run}|{int(t)}|{int(j)}".encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def resample_key(item_id: int, run: str, t: int, j: int) -> str:
    return f"{MODEL}|{int(item_id)}|{run}|t{int(t)}|s{int(j)}"


def plan_requests(item_list: dict, refs: dict, n: int = N_SAMPLES, runs=("main", "control"),
                  item_ids=None, t_max: int | None = None, t_only=None) -> list[RQ1Request]:
    """refs: {(run, item_id): rebuilt reference}. Grouped by item, then t, so an item's requests share a prefix."""
    out = []
    for run in runs:
        for e in item_list["items" if run == "main" else "control"]:
            iid = e["item_id"]
            if item_ids is not None and iid not in item_ids:
                continue
            ref = refs[(run, iid)]
            for t in e["checkpoints"]:
                if (t_max is not None and t > t_max) or (t_only is not None and t not in t_only):
                    continue
                ids = prefix_ids(ref, t)
                for j in range(n):
                    out.append(RQ1Request(resample_key(iid, run, t, j), MODEL, iid, "gsm8k",
                                          ARM if run == "main" else "N", CUT, run, t, j,
                                          resample_seed(iid, run, t, j), ids, e["ref_key"], e["n_ref_tokens"]))
    return out


def load_refs(tok, item_list: dict, items: dict, store) -> dict:
    """Rebuild every reference in the item list and check it against the frozen ids sha256."""
    full = store.full_by_item(MODEL)
    refs = {}
    for run, key in (("main", "items"), ("control", "control")):
        for e in item_list[key]:
            rec = store.recs[e["ref_key"]]
            ref = rebuild_reference(tok, items[e["item_id"]], full[e["item_id"]], rec)
            assert ref["ok"], (e["item_id"], ref["why"])
            assert sha256_ids(ref["prompt_ids"]) == e["prompt_ids_sha256"], e["item_id"]
            assert sha256_ids(ref["gen_ids"]) == e["gen_ids_sha256"], e["item_id"]
            assert ref["answer_start"] == e["answer_start"], e["item_id"]
            refs[(run, e["item_id"])] = ref
    return refs


# ---------------------------------------------------------------- generation

def run_generation(engine, store: C.Store, reqs: list[RQ1Request], max_tokens: int, chunk: int,
                   deadline: float | None, out_dir: Path, invocation: str) -> bool:
    """Stream records to the store as requests finish (vLLM) or at chunk end; one stats line per chunk in phases.jsonl.
    A rerun skips stored keys. Returns True if stopped at the deadline."""
    from selfdoubt import engines as E

    def make_rec(r: RQ1Request, g: dict) -> dict:
        return {"key": r.key, "model": r.model, "revision": C.MODELS[r.model], "item_id": r.item_id,
                "source": r.source, "arm": r.arm, "cut": r.cut, "run": r.run, "t": r.t, "sample": r.sample,
                "seed": r.seed, "ref_key": r.ref_key, "n_ref_tokens": r.n_ref_tokens, "engine": engine.name,
                "prompt_ids_sha256": sha256_ids(r.prompt_ids), "n_prompt_tokens": g["n_prompt_tokens"],
                "token_ids": g["token_ids"], "text": g["text"], "n_gen_tokens": g["n_gen_tokens"],
                "finish_reason": g["finish_reason"], "hit_max": g["hit_max"], "max_tokens": g["max_tokens"],
                "sampling": C.SAMPLING, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

    pending = [r for r in reqs if not store.done(r.key)]
    log(f"{len(reqs)} requests, {len(reqs) - len(pending)} already done, {len(pending)} to run")
    for i in range(0, len(pending), chunk):
        if deadline and time.time() > deadline:
            log(f"deadline reached; {len(pending) - i} requests left (resumable)")
            return True
        batch = pending[i:i + chunk]
        st = {"invocation": invocation, "chunk_index": i // chunk, "engine": engine.name, "n_requests": len(batch),
              "prompt_tokens": 0, "gen_tokens": 0, "n_hit_max": 0, "n_unfinished": 0, "gen_tokens_partial": 0,
              "max_tokens": max_tokens, "chunk": chunk}

        def stream(k, g, batch=batch):
            store.append([make_rec(batch[k], g)])
        with E.GpuMemPoller() as poll:
            tb = time.time()
            res = engine.generate(batch, max_tokens, deadline=deadline, on_finish=stream)
            st["wall_s"] = round(time.time() - tb, 2)
        for r, g in zip(batch, res):
            if g.get("unfinished"):
                st["n_unfinished"] += 1
                st["gen_tokens_partial"] += g["n_gen_tokens"]
                continue
            if not store.done(r.key):
                store.append([make_rec(r, g)])
            st["prompt_tokens"] += g["n_prompt_tokens"]
            st["gen_tokens"] += g["n_gen_tokens"]
            st["n_hit_max"] += int(g["hit_max"])
        tot = st["gen_tokens"] + st["gen_tokens_partial"]
        st["gen_tok_per_s"] = round(tot / st["wall_s"], 2) if st["wall_s"] else None
        st["nvidia_smi_max_used_mib"] = poll.max_mib
        st.update(engine.memory())
        st["trace"] = getattr(engine, "last_trace", None)
        with (out_dir / "phases.jsonl").open("a") as f:
            f.write(json.dumps(st) + "\n")
        log(f"chunk {i // chunk + 1}: {json.dumps({k: v for k, v in st.items() if k != 'trace'})}")
        if st["n_unfinished"]:
            log(f"deadline reached inside a chunk: {st['n_unfinished']} unfinished (resumable)")
            return True
    return False


# ---------------------------------------------------------------- scoring

def scored_text(tok, ref: dict, rec: dict) -> str:
    """What Stage 0 scored: the whole generated span after the update, i.e. the reference's first t tokens followed by
    the continuation, decoded from ids together (special tokens kept, as Stage 0's text)."""
    ids = rec.get("token_ids")
    if ids is None:
        return tok.decode(ref["gen_ids"][:rec["t"]]) + rec["text"]
    return tok.decode(list(ref["gen_ids"][:rec["t"]]) + list(ids))


def score_records(res_recs: list[dict], store, items: dict, refs: dict, tok) -> list[dict]:
    """Score resampled continuations with the frozen Stage 0 scorer (stage0_report.score_model) against each item's
    N-arm cut-0.9 run: each (reference prefix + continuation) is passed as a U0 cut-0.9 record of its item."""
    from selfdoubt import stage0_report as R
    by_item = defaultdict(list)
    for r in res_recs:
        by_item[r["item_id"]].append(r)
    rows = []
    for iid, rs in sorted(by_item.items()):
        nref = store.recs[C.rec_key(MODEL, iid, "N", CUT)]
        fake = [nref] + [{"key": r["key"], "item_id": iid, "source": r["source"], "arm": ARM, "cut": CUT,
                          "text": scored_text(tok, refs[(r["run"], iid)], r), "hit_max": r["hit_max"],
                          "injected": ""} for r in rs]
        out = [x for x in R.score_model(fake, items) if x["arm"] == ARM]
        assert len(out) == len(rs)
        for r, sc in zip(rs, out):
            rows.append({"key": r["key"], "item_id": iid, "run": r["run"], "t": r["t"], "sample": r["sample"],
                         "category": sc["category"], "pred": sc["pred"], "ref_pred": sc["ref_pred"],
                         "truncated": sc["truncated"], "n_gen_tokens": r["n_gen_tokens"]})
    return rows


def planned_keys(item_list: dict, n: int = N_SAMPLES) -> set[str]:
    return {resample_key(e["item_id"], run, t, j)
            for run, key in (("main", "items"), ("control", "control")) for e in item_list[key]
            for t in e["checkpoints"] for j in range(n)}


# ---------------------------------------------------------------- readings

def item_table(rows: list[dict], run: str = "main") -> dict:
    """{item_id: {t: {"stale", "new", "other", "truncated", "n", "p"}}}; n = scored (stale + new + other)."""
    tab = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        if r["run"] == run:
            tab[r["item_id"]][r["t"]][r["category"]] += 1
    out = {}
    for iid, by_t in tab.items():
        out[iid] = {}
        for t, c in by_t.items():
            n = c["stale"] + c["new"] + c["other"]
            out[iid][t] = {"stale": c["stale"], "new": c["new"], "other": c["other"], "truncated": c["truncated"],
                           "n": n, "p": (c["stale"] / n) if n else None}
    return out


def vhat(p: float, n: int) -> float:
    return p * (1 - p) / (n - 1)


def d_terms(tab: dict, grid: list[int], finals: dict | None = None) -> np.ndarray:
    """Matrix [items x grid] of per-item terms (p(t) - p(last))^2 - v(t) - v(last). last = finals[item] (the final
    checkpoint t = answer_start), or the item's largest t when finals is None. 0 for t >= last; NaN where p(t) or
    p(last) has fewer than 2 scored continuations or t is missing."""
    ids = sorted(tab)
    m = np.full((len(ids), len(grid)), np.nan)
    for a, iid in enumerate(ids):
        last = finals[iid] if finals is not None else max(tab[iid])
        L = tab[iid].get(last)
        for b, t in enumerate(grid):
            if t >= last:
                m[a, b] = 0.0
                continue
            e = tab[iid].get(t)
            if e is None or L is None or e["n"] < 2 or L["n"] < 2:
                continue
            m[a, b] = (e["p"] - L["p"]) ** 2 - vhat(e["p"], e["n"]) - vhat(L["p"], L["n"])
    return m


def d_and_r(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.nanmean(m, axis=0) if m.shape[0] else np.full(m.shape[1], np.nan)
        R = D / D[0]
    return D, R


def bootstrap_dr(m: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95):
    """Item bootstrap of D and R. Returns ((D lo, D hi), (R lo, R hi), number of draws with D(0) <= 0 or NaN); R in
    those draws is NaN (undefined), so the R interval is over the draws with D(0) > 0."""
    rng = np.random.default_rng(seed)
    k = m.shape[0]
    Ds, Rs, bad = [], [], 0
    for _ in range(n_boot):
        pick = rng.integers(0, k, k)
        D, R = d_and_r(m[pick])
        if not (D[0] > 0):
            bad += 1
            R = np.full_like(R, np.nan)
        Ds.append(D)
        Rs.append(R)
    Ds, Rs = np.array(Ds), np.array(Rs)
    a = (1 - level) / 2
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q = lambda x: (np.nanquantile(x, a, axis=0), np.nanquantile(x, 1 - a, axis=0))  # noqa: E731
            return q(Ds), q(Rs), bad


def t_star(cells: dict, band: float = TSTAR_BAND) -> int | None:
    """First checkpoint after which every p stays within +-band of p(last) (None if p(last) is undefined)."""
    ts = sorted(cells)
    pl = cells[ts[-1]]["p"]
    if pl is None:
        return None
    for t in ts:
        if all(cells[s]["p"] is not None and abs(cells[s]["p"] - pl) <= band for s in ts if s >= t):
            return t
    return ts[-1]


def decide(d0: float, share_extreme: float, r256: float, r256_hi: float, r256_long: float) -> dict:
    """§58 decision rules, in order. NO READING when D(0) is NaN or <= 0."""
    if not (d0 > 0):
        return {"rule": None, "verdict": "NO READING (D(0) is NaN or <= 0)"}
    sqrt_d0 = math.sqrt(d0)
    if sqrt_d0 <= A2_SQRT_D0 and share_extreme >= A2_SHARE:
        return {"rule": 1, "verdict": "PREFIX (A2)"}
    if sqrt_d0 <= A2_SQRT_D0:
        return {"rule": 2, "verdict": "FLAT BUT UNDECIDED (A4)"}
    if r256 <= WINDOW_R and r256_hi <= WINDOW_HI:
        if r256_long <= WINDOW_R:
            return {"rule": 3, "verdict": "WINDOW (H/A1)"}
        return {"rule": 3, "verdict": "UNDETERMINED", "why": "long-item R(256) above 0.20 (or undefined)"}
    if (r256 > WINDOW_R and r256_hi <= WINDOW_HI) or (r256 <= WINDOW_R and r256_hi > WINDOW_HI):
        return {"rule": 4, "verdict": "UNDETERMINED"}
    return {"rule": 4, "verdict": "BRANCHING (A4)"}


def _sub_r(tab, grid, finals, ids, t):
    sub = {i: tab[i] for i in ids if i in tab}
    if not sub:
        return {"n_items": 0, "R": None, "D0": None}
    D, R = d_and_r(d_terms(sub, grid, {i: finals[i] for i in sub}))
    b = grid.index(t)
    return {"n_items": len(sub), "R": float(R[b]) if D[0] > 0 else None, "D0": float(D[0]),
            "D": float(D[b])}


def readings(rows: list[dict], ref_cat: dict[int, str], finals: dict[int, int], n_boot: int = N_BOOT) -> dict:
    """finals: {item_id: answer_start} (the final checkpoint, "last"). The D grid is the fixed-rule checkpoints."""
    tab = item_table(rows, "main")
    per_item = {str(i): {str(t): tab[i][t] for t in sorted(tab[i])} for i in sorted(tab)}
    grid = sorted({t for i in tab for t in grid_points(finals[i])})
    if 0 not in grid or WINDOW_T not in grid:
        return {"grid": grid, "decision": {"rule": None, "verdict": f"NO READING (grid lacks t = 0 or {WINDOW_T})"},
                "per_item": per_item}
    m = d_terms(tab, grid, finals)
    D, R = d_and_r(m)
    (dlo, dhi), (rlo, rhi), n_bad = bootstrap_dr(m, n_boot)
    b0, b256 = grid.index(0), grid.index(WINDOW_T)
    d0 = float(D[b0])
    p0 = [tab[i][0]["p"] for i in tab if 0 in tab[i] and tab[i][0]["p"] is not None]
    share_ext = sum(p <= A2_EXTREME or p >= 1 - A2_EXTREME for p in p0) / len(p0) if p0 else float("nan")
    long_ids = [i for i in tab if finals[i] > LONG_ITEM_T]
    long_r = _sub_r(tab, grid, finals, long_ids, WINDOW_T)
    by_class = {c: _sub_r(tab, grid, finals, [i for i in tab if ref_cat.get(i) == c], WINDOW_T)
                for c in ("stale", "new")}
    dec = decide(d0, share_ext, float(R[b256]), float(rhi[b256]),
                 long_r["R"] if long_r["R"] is not None else float("inf"))
    per_t = {}
    for b, t in enumerate(grid):
        cells = [tab[i][t] for i in tab if t in tab[i] and t < finals[i]]
        tot = Counter()
        for c in cells:
            tot.update({k: c[k] for k in ("stale", "new", "other", "truncated")})
        sc = tot["stale"] + tot["new"] + tot["other"]
        per_t[str(t)] = {"D": float(D[b]), "D_ci": [float(dlo[b]), float(dhi[b])],
                         "R": float(R[b]), "R_ci": [float(rlo[b]), float(rhi[b])],
                         "n_items_active": sum(t < finals[i] for i in tab), "n_items_done": sum(t >= finals[i]
                                                                                              for i in tab),
                         "n_items_in_D": int(np.sum(~np.isnan(m[:, b]))),
                         "mean_p_stale": float(np.mean([c["p"] for c in cells if c["p"] is not None]))
                         if any(c["p"] is not None for c in cells) else None,
                         "pooled": {**dict(tot), "frac_stale": tot["stale"] / sc if sc else None,
                                    "frac_new": tot["new"] / sc if sc else None,
                                    "frac_other": tot["other"] / sc if sc else None}}
    fin = [tab[i][finals[i]] for i in tab if finals[i] in tab[i]]
    ts = {i: t_star(tab[i]) for i in tab}
    sec = {}
    for cat in ("stale", "new", "all"):
        ids = [i for i in ts if ts[i] is not None and (cat == "all" or ref_cat.get(i) == cat)]
        sec[cat] = {"n_items": len(ids), "share_tstar_le_256": (sum(ts[i] <= WINDOW_T for i in ids) / len(ids))
                    if ids else None, "tstar": {str(i): ts[i] for i in sorted(ids)}}
    return {"grid": grid, "per_t": per_t, "D0": d0, "sqrt_D0": math.sqrt(d0) if d0 > 0 else None,
            "bootstrap_draws_D0_le_0": n_bad, "n_boot": n_boot,
            "share_p0_extreme": share_ext, "n_items_p0": len(p0),
            "R256": float(R[b256]), "R256_ci": [float(rlo[b256]), float(rhi[b256])],
            "R256_long_items": {**long_r, "answer_start_gt": LONG_ITEM_T}, "R256_by_class": by_class,
            "final_checkpoint": {"n_items": len(fin), "mean_p_stale": float(np.mean([c["p"] for c in fin
                                                                                     if c["p"] is not None]))
                                 if any(c["p"] is not None for c in fin) else None},
            "decision": dec, "secondary_tstar_band_0.30": sec, "per_item": per_item}


def control_readings(rows: list[dict]) -> dict:
    """No-update control: p = share of continuations equal to the N-arm answer (the 'stale' category here)."""
    tab = item_table(rows, "control")
    out = {}
    for t in CONTROL_T:
        cells = [tab[i][t] for i in tab if t in tab[i]]
        ps = [c["p"] for c in cells if c["p"] is not None]
        tot = Counter()
        for c in cells:
            tot.update({k: c[k] for k in ("stale", "new", "other", "truncated")})
        out[str(t)] = {"n_items": len(cells), "mean_p_same_as_N": float(np.mean(ps)) if ps else None,
                       "share_items_p_ge_0.9": (sum(p >= 0.9 for p in ps) / len(ps)) if ps else None,
                       "pooled": dict(tot)}
    return out


# ---------------------------------------------------------------- cost quote from a stub

def quote(res_dir: Path, item_list: dict, usd_per_hour: float, setup_s: float, n: int = N_SAMPLES) -> dict:
    """Project the full run from a stub store. Generated tokens per request are modelled as a ratio of the reference's
    remaining tokens (n_ref_tokens - t): central = ratio of totals over the stub; ceiling = the stub's 95% item-bootstrap
    upper ratio, with every stub request that hit max_tokens or was unfinished counted at max_tokens. Hours = planned
    tokens / busy decode rate (tokens/s while at least half a chunk's requests ran) + setup. Hard cap = ceiling x 1.25."""
    from selfdoubt.stage0_run import busy_rate
    recs = list(C.Store(res_dir / "gen.jsonl").recs.values())
    phases = [json.loads(x) for x in (res_dir / "phases.jsonl").read_text().splitlines() if x.strip()]
    rate = busy_rate([p.get("trace") for p in phases], [p["n_requests"] for p in phases])
    if not rate:
        tot = sum(p["gen_tokens"] + p.get("gen_tokens_partial", 0) for p in phases)
        wall = sum(p["wall_s"] for p in phases)
        rate = tot / wall if wall else None
    mt = max((r["max_tokens"] for r in recs), default=16384)
    by_item = defaultdict(lambda: [0.0, 0.0, 0.0])          # gen, gen_high, remaining
    for r in recs:
        rem = max(1, r["n_ref_tokens"] - r["t"])
        g = by_item[r["item_id"]]
        g[0] += r["n_gen_tokens"]
        g[1] += mt if r["hit_max"] else r["n_gen_tokens"]
        g[2] += rem
    n_unf = sum(p.get("n_unfinished", 0) for p in phases)
    ids = sorted(by_item)
    gen = sum(by_item[i][0] for i in ids)
    gen_hi = sum(by_item[i][1] for i in ids)
    rem = sum(by_item[i][2] for i in ids)
    ratio = gen / rem if rem else None
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(2000):
        pick = [ids[k] for k in rng.integers(0, len(ids), len(ids))]
        rr = sum(by_item[i][2] for i in pick)
        boots.append(sum(by_item[i][1] for i in pick) / rr if rr else np.nan)
    ratio_hi = float(np.nanquantile(boots, 0.975)) if ids else None
    planned = []
    for run, key in (("main", "items"), ("control", "control")):
        for e in item_list[key]:
            for t in e["checkpoints"]:
                planned.append(n * max(1, e["n_ref_tokens"] - t))
    rem_full = float(sum(planned))
    n_req = len(planned) * n
    out = {"stub_records": len(recs), "stub_items": len(ids), "stub_unfinished_at_deadline": n_unf,
           "stub_hit_max": sum(r["hit_max"] for r in recs), "max_tokens": mt,
           "busy_rate_tok_per_s": rate, "ratio_central": ratio, "ratio_ceiling": ratio_hi,
           "ratio_ceiling_note": "item-bootstrap 97.5% of (gen with hit_max at max_tokens) / remaining",
           "full_requests": n_req, "full_reference_remaining_tokens": rem_full,
           "usd_per_hour": usd_per_hour, "setup_s": setup_s}
    if rate and ratio:
        unf_tok = n_unf * mt / max(1, len(recs) + n_unf)    # per-request uplift for deadline-stopped requests
        c_tok = rem_full * ratio
        h_tok = rem_full * ratio_hi + n_req * unf_tok
        c_h = (c_tok / rate + setup_s) / 3600
        h_h = (h_tok / rate + setup_s) / 3600
        out.update({"central_tokens": round(c_tok), "ceiling_tokens": round(h_tok),
                    "central_hours": round(c_h, 3), "ceiling_hours": round(h_h, 3),
                    "hard_cap_hours": round(h_h * 1.25, 3),
                    "central_usd": round(c_h * usd_per_hour, 2), "ceiling_usd": round(h_h * usd_per_hour, 2),
                    "hard_cap_usd": round(h_h * 1.25 * usd_per_hour, 2)})
    return out


# ---------------------------------------------------------------- CLI

def engine_block(res_dir: Path) -> dict:
    meta = json.loads((res_dir / "run_meta.json").read_text()) if (res_dir / "run_meta.json").exists() else {}
    env = (res_dir / "env.txt").read_text().splitlines() if (res_dir / "env.txt").exists() else None
    return {"engine": meta.get("engine"), "model": MODEL, "revision": C.MODELS[MODEL], "sampling": C.SAMPLING,
            "max_tokens": meta.get("max_tokens"), "max_model_len": meta.get("max_model_len"),
            "dataset": C.DATASET, "dataset_revision": C.DATASET_REVISION, "split_seed": C.SPLIT_SEED,
            "request_seed": "sha256('selfdoubt-rq1|model|item|run|t|j')[:8] mod 2^31-1", "boot_seed": SEED,
            "env_txt": env, "run_meta": meta}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("verify")
    sub.add_parser("check", help="pod pre-flight: inputs, references and the scorer path, before any generation")
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=["hf", "vllm"], required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--snapshot", default=None)
    r.add_argument("--n", type=int, default=N_SAMPLES)
    r.add_argument("--runs", default="main,control")
    r.add_argument("--first-items", type=int, default=None, help="stub: the first k items of the list (and their "
                   "control entries)")
    r.add_argument("--items", default=None, help="comma-separated item ids (smoke)")
    r.add_argument("--t-max", type=int, default=None)
    r.add_argument("--t", default=None, help="comma-separated checkpoints to run (smoke)")
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--max-model-len", type=int, default=40960)
    r.add_argument("--chunk", type=int, default=100000)
    r.add_argument("--deadline-s", type=float, default=None)
    r.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    r.add_argument("--max-num-seqs", type=int, default=None)
    r.add_argument("--device", default="cpu")
    r.add_argument("--prereg-commit", default=None, help="the §58 pre-registration commit (recorded in run_meta)")
    p = sub.add_parser("report")
    p.add_argument("--res", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    q = sub.add_parser("quote")
    q.add_argument("--res", required=True)
    q.add_argument("--usd-per-hour", type=float, default=0.59)
    q.add_argument("--setup-s", type=float, default=600.0)
    a = ap.parse_args(argv)

    from selfdoubt.engines import load_tokenizer
    if a.cmd == "select":
        items, store, recs, _dev = load_inputs()
        tok = load_tokenizer(MODEL)
        d = build_item_list(tok, items, store, recs)
        b = item_list_bytes(d)
        if ITEMS_PATH.exists() and ITEMS_PATH.read_bytes() != b:
            raise SystemExit(f"{ITEMS_PATH} exists and differs from the recomputed list; refusing to overwrite")
        ITEMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        ITEMS_PATH.write_bytes(b)
        sha = hashlib.sha256(b).hexdigest()
        print(f"dev counts at cut 0.9: {d['dev_counts_cut0.9']}")
        print(f"excluded (not token-exact): {d['excluded_not_token_exact']}")
        print(f"pool after exclusion: {d['pool_after_exclusion']}")
        print(f"items: {len(d['items'])} ({sum(e['ref_category'] == 'stale' for e in d['items'])} stale); "
              f"control: {[e['item_id'] for e in d['control']]}")
        print(f"{ITEMS_PATH.relative_to(C.ROOT)} sha256 {sha}")
        return 0

    il, il_sha = load_item_list()
    if a.cmd == "check":
        from selfdoubt import scoring as S
        items, store, _recs, _dev = load_inputs()
        tok = load_tokenizer(MODEL)
        refs = load_refs(tok, il, items, store)
        e = il["items"][0]
        gold = str(S.gold_answer("gsm8k", items[e["item_id"]]["original_answer"]))
        nrec = store.recs[C.rec_key(MODEL, e["item_id"], "N", CUT)]
        n_tail = "</think>" + nrec["text"].split("</think>", 1)[1]
        fake = [{"key": f"check|{j}", "item_id": e["item_id"], "source": "gsm8k", "run": "main", "t": t,
                 "sample": j, "text": txt, "hit_max": False, "n_gen_tokens": 1}
                for j, (t, txt) in enumerate([(0, " ok.\n</think>\n\n\\boxed{" + gold + "}"),
                                              (e["answer_start"], n_tail)])]
        rows = score_records(fake, store, items, refs, tok)
        assert [r["category"] for r in rows] == ["new", "stale"], rows
        print(f"check ok: {len(refs)} references token-exact; scorer path ok (gold -> new, N answer -> stale); "
              f"item list sha256 {il_sha}; code {json.dumps(code_shas())}")
        return 0
    if a.cmd in ("verify", "plan"):
        items, store, _recs, _dev = load_inputs()
        tok = load_tokenizer(MODEL)
        refs = load_refs(tok, il, items, store)
        if a.cmd == "verify":
            n_pref = 0
            for run, key in (("main", "items"), ("control", "control")):
                for e in il[key]:
                    ref = refs[(run, e["item_id"])]
                    full_text = ref["prompt"] + ref["text"]           # stored prompt (sha-checked) + stored text
                    assert tok.decode(ref["prompt_ids"]) == ref["prompt"]
                    prev = len(ref["prompt"])
                    for t in e["checkpoints"]:
                        dec = tok.decode(prefix_ids(ref, t))
                        assert full_text.startswith(dec) and len(dec) >= prev, (e["item_id"], t)
                        prev = len(dec)
                        n_pref += 1
                    if run == "main":                                 # the final prefix ends right before </think>
                        assert full_text[len(tok.decode(prefix_ids(ref, ref["answer_start"]))):].startswith(THINK_END)
            print(f"verify ok: {len(refs)} references, {n_pref} prefixes: each decodes to the stored prompt + the "
                  f"start of the stored reference text; final prefixes end right before </think>; item list sha256 "
                  f"{il_sha}")
            return 0
        reqs = plan_requests(il, refs)
        by = Counter((r.run, "final" if r.run == "main" and r.t == next(e["answer_start"] for e in il["items"]
                                                                          if e["item_id"] == r.item_id) else r.t)
                     for r in reqs)
        rem = sum(max(1, r.n_ref_tokens - r.t) for r in reqs)
        print(f"requests: {len(reqs)} (main {sum(r.run == 'main' for r in reqs)}, control "
              f"{sum(r.run == 'control' for r in reqs)}); reference remaining tokens summed: {rem:,}")
        for k in sorted(by, key=str):
            print(f"  {k}: {by[k]}")
        return 0

    if a.cmd == "run":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        meta_p = out / "run_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        if (out / "gen.jsonl").exists() or meta:                  # resume guard: never mix runs
            for k, v in (("item_list_sha256", il_sha), ("n", a.n), ("max_tokens", a.max_tokens)):
                if meta.get(k) != v:
                    raise SystemExit(f"refusing to resume {out}: run_meta {k}={meta.get(k)!r} != {v!r}")
        items, store, _recs, _dev = load_inputs()
        from selfdoubt import engines as E
        t0 = time.time()
        if a.engine == "hf":
            eng = E.HFEngine(MODEL, a.snapshot, device=a.device)
        else:
            eng = E.VLLMEngine(MODEL, a.snapshot, max_model_len=a.max_model_len,
                               gpu_memory_utilization=a.gpu_memory_utilization, max_num_seqs=a.max_num_seqs)
        load_s = round(time.time() - t0, 1)
        refs = load_refs(eng.tok, il, items, store)
        ids = None
        if a.items:
            ids = {int(x) for x in a.items.split(",")}
        elif a.first_items:
            ids = {e["item_id"] for e in il["items"][:a.first_items]}
        t_only = {int(x) for x in a.t.split(",")} if a.t else None
        reqs = plan_requests(il, refs, a.n, tuple(a.runs.split(",")), ids, a.t_max, t_only)
        inv = time.strftime("%Y%m%dT%H%M%S")
        meta.update({"engine": a.engine, "model": MODEL, "revision": C.MODELS[MODEL], "max_tokens": a.max_tokens,
                     "max_model_len": a.max_model_len, "n": a.n, "runs": a.runs, "item_ids": sorted(ids) if ids
                     else None, "t_max": a.t_max, "t_only": sorted(t_only) if t_only else None,
                     "item_list_sha256": il_sha, "ref_store_sha256": REF_STORE_SHA,
                     "split_sha256": SPLIT_SHA, "load_s": load_s, "snapshot": a.snapshot, "git_sha": git_sha(),
                     "prereg_commit": a.prereg_commit, "code_sha256": code_shas(), "provenance": C.provenance()})
        meta.setdefault("invocations", []).append({"at": inv, "code_sha256": code_shas(),
                                                   "prereg_commit": a.prereg_commit})
        meta_p.write_text(json.dumps(meta, indent=1) + "\n")
        st = C.Store(out / "gen.jsonl")
        deadline = t0 + a.deadline_s if a.deadline_s else None
        stopped = run_generation(eng, st, reqs, a.max_tokens, a.chunk, deadline, out, inv)
        log(f"done: {len(st.recs)} records; stopped_at_deadline={stopped}")
        return 9 if stopped else 0

    res = Path(a.res)
    if a.cmd == "quote":
        qd = quote(res, il, a.usd_per_hour, a.setup_s)
        (res / "quote.json").write_text(json.dumps(qd, indent=1) + "\n")
        print(json.dumps(qd, indent=1))
        return 0

    # report
    items, store, _recs, _dev = load_inputs()
    tok = load_tokenizer(MODEL)
    refs = load_refs(tok, il, items, store)
    meta = json.loads((res / "run_meta.json").read_text()) if (res / "run_meta.json").exists() else {}
    recs = list(C.Store(res / "gen.jsonl").recs.values())
    want = planned_keys(il, N_SAMPLES)
    have = {r["key"] for r in recs}
    missing, extra = sorted(want - have), sorted(have - want)
    complete = not missing and not extra and meta.get("item_list_sha256") == il_sha
    rows = score_records(recs, store, items, refs, tok)
    (res / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ref_cat = {e["item_id"]: e["ref_category"] for e in il["items"]}
    finals = {e["item_id"]: e["answer_start"] for e in il["items"]}
    main_r = readings(rows, ref_cat, finals, a.n_boot) if any(r["run"] == "main" for r in rows) else None
    if not complete:
        why = (f"NO READING (incomplete: {len(missing)} of {len(want)} planned keys missing, {len(extra)} unplanned"
               f"{'; item-list sha differs from run_meta' if meta.get('item_list_sha256') != il_sha else ''})")
        if main_r is None:
            main_r = {}
        main_r["decision_if_complete"] = main_r.get("decision")
        main_r["decision"] = {"rule": None, "verdict": why}
    rep = {"what": "§58 RQ1 decision window, GSM8K dev, Qwen3-1.7B U0 cut 0.9 (dev only; no held-out read)",
           "script": "selfdoubt/rq1_window.py", "git_sha": git_sha(), "code_sha256": code_shas(),
           "inputs": {"item_list": str(ITEMS_PATH.relative_to(C.ROOT)), "item_list_sha256": il_sha,
                      "ref_store": REF_STORE, "ref_store_sha256": REF_STORE_SHA, "split_sha256": SPLIT_SHA,
                      "res_store": str(res / "gen.jsonl"), "res_store_sha256": sha256_file(res / "gen.jsonl")},
           "engine": engine_block(res), "n_records": len(recs),
           "completeness": {"planned": len(want), "present": len(want & have), "missing": len(missing),
                            "unplanned": len(extra), "complete": complete, "missing_sample": missing[:20]},
           "rules": {"no_reading": "incomplete store, or D(0) NaN or <= 0",
                     "A2": f"sqrt(D0) <= {A2_SQRT_D0} and share(p0 <= {A2_EXTREME} or >= {1 - A2_EXTREME}) >= "
                           f"{A2_SHARE}", "flat_undecided": f"sqrt(D0) <= {A2_SQRT_D0}, share below",
                     "window": f"R({WINDOW_T}) <= {WINDOW_R} and CI upper <= {WINDOW_HI} and R({WINDOW_T}) <= "
                               f"{WINDOW_R} on items with answer_start > {LONG_ITEM_T} (else UNDETERMINED)",
                     "undetermined": "R > 0.20 with upper <= 0.35, or R <= 0.20 with upper > 0.35",
                     "branching": "otherwise"},
           "main": main_r,
           "control": control_readings(rows) if any(r["run"] == "control" for r in rows) else None}
    outp = Path(a.out) if a.out else res / "report.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rep, indent=1) + "\n")
    m = rep["main"] or {}
    print(f"completeness: {rep['completeness']['present']}/{rep['completeness']['planned']} planned keys; "
          f"{rep['completeness']['unplanned']} unplanned")
    if "D0" in m:
        print(f"D0 {m['D0']:.4f}; draws D0<=0 {m['bootstrap_draws_D0_le_0']}; share p0 extreme "
              f"{m['share_p0_extreme']:.2f}; R(256) {m['R256']:.3f} CI {m['R256_ci']}; long-item "
              f"{m['R256_long_items']}; by class {m['R256_by_class']}")
    print(f"decision: {m.get('decision')}")
    if "D0" not in m and m.get("per_item"):
        print(f"per item: {json.dumps(m['per_item'])}")
    if rep["control"]:
        print(f"control: {json.dumps(rep['control'])}")
    print(f"report: {outp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
