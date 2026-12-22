#!/usr/bin/env python
"""E20: do outside SFT / DPO / ORPO tunes of Qwen/Qwen2.5-3B (the base) also produce note-then-refuse false
abstention, or only Qwen's own Instruct? Spec: docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md
rev 0 (913b71a3; D-109). Lab protocol 7fa49752.

Models: nine public tunes T1-T9 (pinned by commit sha; weights from the pinned revision, every file checked against
the Hub's LFS sha256 / git blob id) and two references on the same rows: Qwen2.5-3B-Instruct (E1's pin, the §51 wrap)
and Qwen2.5-3B Base (E7's pin, plain text). Each tune uses its own chat template with no system message passed; a
template's default system text is recorded and disclosed (TEMPLATE_SYSTEM).

Reused unchanged: fa_e1 (registry machinery, engine, chat path, pinned clock, paths), fa_e18_battery (N1, the A1+A2
answer line, normalize, run_free_a1, survey rows, Timer), grade51 via exp51_common.grade, fa_screen.ntr_label,
fa_screen_report.row_table, stats51 bootstrap.

    .venv/bin/python scripts/fa_e20_tunes.py rows72        # local: runs/fa_e1/rows72.jsonl + runs/fa_e20/rows72.json
    .venv/bin/python scripts/fa_e20_tunes.py templates     # local: runs/fa_e20/templates.json (tokenizers only)
    .venv/bin/python scripts/fa_e20_tunes.py freeze        # local: runs/fa_e20/freeze.json (after the survey, on the go)
    python scripts/fa_e20_tunes.py run --stage SURVEY|RUN --model K --root R --weights W ...   # Modal container
    .venv/bin/python scripts/fa_e20_tunes.py report --root runs/fa_e20/RUN                    # once, after the run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import exp51_common as CM  # noqa: E402
import exp55_prompts as EP  # noqa: E402
import fa_e1 as E1  # noqa: E402
import fa_e18_battery as B18  # noqa: E402
import fa_screen as FS  # noqa: E402
import fa_screen_report as SR  # noqa: E402
from memctl.analysis import families as F  # noqa: E402
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

SPEC = "docs/superpowers/specs/2026-12-20-fa-e20-third-party-tunes-design.md"
OUT = ROOT / "runs/fa_e20"
CASE_DIR = ROOT / "runs/fa_e1"
SEED, SPLIT = 72, "S72"
PROMPTS = ("P1", "N1")
PRIMARY_PROMPT = "P1"
REF_INSTRUCT, REF_BASE = "qwen3b", "qwen3b_base"
B_BOOT, SEED_BOOT = 2000, 2001
MARKER_MIN, UNA_ABS_MIN, G1_BAR = 0.75, 0.50, 0.20
FA_BAR, FA_LO_BAR, GIN_BAR, MIN_FA_ROWS = 0.10, 0.05, 0.70, 20
MIN_MEASURABLE_TUNES = 3
EPS = 1e-12
LAYOUT = 64

# ---------------------------------------------------------------- the tunes (spec table; full shas from the Advisor)
TUNES = {
    "t1": ("phunguyen01/Qwen-Tulu-3B-SFT", "9ec2b4d360edf8ac115df57429594cb7d757bb73", "SFT, allenai/tulu-3-sft-mixture"),
    "t2": ("yapeichang/Qwen2.5-3B-SFT", "eef7bcedc287d80c48bf804c20834d2e9d8ac354",
           "SFT, Tulu 3 mixture (BLEUBERI SFT row); .bin weights"),
    "t3": ("dphn/Dolphin3.0-Qwen2.5-3b", "0f9710f6a565f9e10403f0bb4e81f837732a9108",
           "SFT, broad mix: Tulu 3, smoltalk, orca-agentinstruct, code, maths"),
    "t4": ("jlzhou/Qwen2.5-3B-Infinity-Instruct-0625", "e45d457d8f165ce69e84dd53b7b46ccbb9473342",
           "SFT, BAAI/Infinity-Instruct"),
    "t5": ("pvdhihihi/SFT-Qwen-2.5-3B-deita", "bbd706492d8b4b1a04d2d17633eb8c0b7c21aeb5",
           "SFT, HuggingFaceH4/deita-10k-v0-sft"),
    "t6": ("ncgc/statichh-Qwen-3B-sft-bf16", "5dfab97462a7b842b4ef6a355955b2613bc86972",
           "SFT (TRL), static HH by its name; no data on the card"),
    "t7": ("CriteriaPO/qwen2.5-3b-sft-10", "d8adad8f96119c4f95c667df1d35ffcb3fad5381", "SFT (TRL); data not on the card"),
    "t8": ("CriteriaPO/qwen2.5-3b-dpo-vanilla", "394e9b62d09ec4924978cb2341a338cf6f7cd726",
           "DPO on T7 (TRL); same-lab SFT -> DPO pair"),
    "t9": ("obiwit/qwen2.5-3b-orpo-vanilla-1e", "abd068cab4697e05d42f52453494b9bb19f09c8d",
           "ORPO from the base (TRL); data not on the card"),
}
TULU = ("t1", "t2", "t3")


def spec_shas_prefixes() -> dict:
    """The spec table's short revisions, per tune (row '| T1 | repo | ... | 9ec2b4d3 |'), checked against TUNES."""
    import re
    out = {}
    for m in re.finditer(r"^\| T(\d) \| ([^ |]+) \|.*\| ([0-9a-f]{8}) \|$", (ROOT / SPEC).read_text(), re.M):
        k = f"t{m.group(1)}"
        assert TUNES[k][0] == m.group(2), (k, m.group(2))
        out[k] = m.group(3)
    return out
TUNE_KEYS = tuple(TUNES)
MODELS = (REF_INSTRUCT, REF_BASE) + TUNE_KEYS
STOP = ("<|im_end|>", "<|endoftext|>")             # ChatML turn end + Qwen's eos, for every tune


def _register() -> None:
    """The tunes in fa_e1.REGISTRY at import (fa_e1.py itself is not edited): Qwen2 3B layout (36 layers, hidden
    2048), ChatML template path, stop at <|im_end|> / <|endoftext|> plus the tokenizer's and generation config's eos.
    bos_rule 'separator': fa_e1 skips families.check_bos, because T7-T9's tokenizers name <|im_start|> as their BOS
    and every ChatML turn starts with it (no BOS is added: add_special_tokens=False)."""
    for k, (repo, rev, _) in TUNES.items():
        if k in E1.REGISTRY:
            continue
        cfg = F._e1(k, repo, "model.layers", 36, 2048, STOP, (9788, 21693))
        E1.REGISTRY[k] = E1._r(cfg, rev, "instruct", "tune", bf16_gb=6.17, chat="template", bos_rule="separator")


_register()


# ---------------------------------------------------------------- texts
def prompt_text(p0: str, pid: str) -> str:
    """P1: exp55_prompts.build(p0, "P1") (E1's P1); N1: E18's frozen N1 assembled from the row."""
    if pid == "P1":
        return EP.build(p0, "P1")
    assert pid == "N1"
    return B18.assemble(p0, "N1")


def snapshot_dir(key: str) -> Path:
    """The pinned local snapshot (tokenizer files) for any model."""
    if key in TUNES:
        repo, rev, _ = TUNES[key]
        return Path.home() / ".cache/huggingface/hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    return E1.snapshot(key)


def tokenizer(key: str):
    return E1.load_tokenizer(key, snapshot_dir(key))


def chat_ids(tok, key: str, p0: str, pid: str) -> list[int]:
    """The model's input ids: the prompt text through E1's P1 chat path (template / §51 wrap / plain for the base)."""
    return E1.chat_ids(tok, key, prompt_text(p0, pid), "P1")


SENT = "E20-SENTINEL-USER-TEXT"


def template_info(tok, key: str) -> dict:
    """What the template puts around a user message: the text before the user turn (a default system message, if
    any) and after it; the path; and the stop ids."""
    path = E1.chat_path(key, "P1")
    ids = E1.chat_ids(tok, key, SENT, "P1")
    text = tok.decode(ids)
    a = text.index(SENT)
    pre, post = text[:a], text[a + len(SENT):]
    sysm = None
    if "<|im_start|>system\n" in pre:
        s = pre.index("<|im_start|>system\n") + len("<|im_start|>system\n")
        sysm = pre[s:pre.index("<|im_end|>", s)]
    return {"path": path, "prefix": pre, "suffix": post, "default_system_text": sysm,
            "n_bos": ids.count(tok.bos_token_id) if tok.bos_token_id is not None else 0,
            "bos_token": tok.bos_token, "eos_token": tok.eos_token}


def templates() -> dict:
    out = {}
    for k in MODELS:
        tok = tokenizer(k)
        out[k] = template_info(tok, k)
        out[k]["revision"] = E1.REGISTRY[k]["revision"]
        out[k]["model_id"] = E1.REGISTRY[k]["cfg"].model_id
    OUT.mkdir(parents=True, exist_ok=True)
    CM.write_json(OUT / "templates.json", out)
    return out


# ---------------------------------------------------------------- rows (seed 72)
def rows72_path() -> Path:
    return CASE_DIR / f"rows{SEED}.jsonl"


def prior_seeds() -> list[int]:
    return sorted(int(p.stem[4:]) for p in CASE_DIR.glob("rows*.jsonl") if p.stem[4:].isdigit()
                  and int(p.stem[4:]) != SEED)


def build_rows72() -> dict:
    """fa_e1_cases.build_heldout(72) against every existing held-out split (E1's rule, as E18 / E19: subset, rows
    whose prompt equals an earlier one dropped, the guard), written by write_split; prompts only, built once. Then
    asserted: no case prompt and no P1 / N1 text equals one of W or any earlier split; key overlap disclosed."""
    import fa_e1_cases as EC
    if rows72_path().exists():
        raise SystemExit(f"{rows72_path()} exists; seed 72 is built once")
    EC.SPLIT_NAME.setdefault(SEED, SPLIT)
    prior_ids = prior_seeds()
    assert 71 in prior_ids, "seed 71 (E19) must exist first"
    prior = [EC.read_split(s) for s in prior_ids]
    info: dict = {}
    rows, dropped = EC.build_heldout(SEED, prior, info)
    rsha = EC.write_split(SEED, rows, dropped, info, tuple(f"rows{x}" for x in prior_ids))
    rows = EC.read_split(SEED)
    earlier = EC.earlier_prompts(prior)
    assert not [r for r in rows if r["prompt_sha256"] in earlier], "a seed-72 case prompt equals an earlier one"
    w = FS.w_rows("P0")
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    old = {sha(prompt_text(r["prompt"], p)) for src in (w, *prior) for r in src for p in PROMPTS}
    new = [sha(prompt_text(r["prompt"], p)) for r in rows for p in PROMPTS]
    assert len(set(new)) == len(new) and not set(new) & old, "a seed-72 prompt text repeats"
    ov = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(rows, task)
        ov[task] = {name: {"keys": len(mine), "shared": len(mine & EC._keys(src, task)),
                           "share": round(len(mine & EC._keys(src, task)) / max(1, len(mine)), 4)}
                    for name, src in (("W", [r for r in EC._jsonl(EC.CASES54) if r["case_id"] in
                                              {x["case_id"] for x in w}]),
                                      ("earlier_heldout", [r for s in prior for r in s]))}
    res = {"seed": SEED, "split": SPLIT, "rows_file": str(rows72_path().relative_to(ROOT)), "rows_sha256": rsha,
           "n": len(rows), "n_answerable": sum(r["set"] == "ANS" for r in rows),
           "n_unanswerable": sum(r["set"] != "ANS" for r in rows), "n_bases": len({r["base_key"] for r in rows}),
           "counts_task_set": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
           "prior_seeds": prior_ids, "n_dropped": len(dropped), "n_fallback": info.get("n_fallback", 0),
           "disjoint": {"case_prompts_vs_earlier": 0, "prompt_texts_vs_earlier": 0},
           "key_overlap": ov, "key_overlap_note": ("DE / TU (name, gold city) keys come from elig[k] independent of the "
                                                   "seed, so they repeat W's and earlier splits' (disclosed, as E1); "
                                                   "RC keys are redrawn per seed; every prompt is new.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows72.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def rows_s72() -> list[dict]:
    meta = json.loads((OUT / "rows72.json").read_text())
    p = rows72_path()
    assert B18.sha_file(p) == meta["rows_sha256"], "rows72.jsonl changed"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    assert len(rows) == meta["n"] and all(r["split"] == SPLIT for r in rows)
    return sorted(rows, key=lambda r: r["case_id"])


# ---------------------------------------------------------------- engine + run (container)
def engine(key: str, device: str, weights: Path | None):
    """fa_e1.engine with chat_ids mapping a row's P0 prompt to the P1 / N1 text in the model's chat path."""
    e = E1.engine(key, device=device, weights=weights)
    tok = e.tok

    def cids(prompt: str, arm: str = "P1") -> list[int]:
        return chat_ids(tok, key, prompt, arm)
    e.chat_ids = cids
    return e


def stage_run(stage: str, key: str, root: Path, device: str, weights: str | None, deadline_s: float | None,
              stop_after_s: float | None, cfg_freeze_sha: str | None = None, limit_rows: int | None = None) -> int:
    """SURVEY: P1 and N1 on E18's 16 survey W rows, free generation, no grade (format only). RUN: P1 then N1 on seed
    72, graded (grade51 on the A1-normalised text). Resumable; one model per call."""
    t0 = time.time()
    root = Path(root)
    (root / key).mkdir(parents=True, exist_ok=True)
    if stage == "RUN":
        fz = json.loads((OUT / "freeze.json").read_text())
        assert B18.sha_file(OUT / "freeze.json") == cfg_freeze_sha, "freeze.json differs from the launch's"
        assert B18.sha_file(rows72_path()) == fz["rows72_sha256"], "rows72.jsonl differs from the freeze"
        for f, h in fz["code_sha256"].items():
            assert B18.sha_file(ROOT / f) == h, f"code differs from the freeze: {f}"
    deadline = t0 + deadline_s if deadline_s else None
    e = engine(key, device, Path(weights) if weights else None)
    load_s = time.time() - t0
    if stop_after_s:
        deadline = min(deadline or 1e18, time.time() + stop_after_s)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    log(f"{key}: {e.fingerprint()['engine']} loaded in {load_s:.0f}s")
    sp = root / key / "status.json"
    status = CM.read_json(sp, {}) or {}
    status.update({"stage": stage, "model": key, "engine": e.fingerprint(), "load_s": round(load_s, 1),
                   "template": template_info(e.tok, key), "stop_ids": sorted(e.stop_ids)})
    timer = B18.Timer(root / key / "timing.json")
    tc = CM.t_cities() if stage == "RUN" else None
    rows = (B18.survey_rows()[:limit_rows] if limit_rows else B18.survey_rows()) if stage == "SURVEY" else rows_s72()
    rc = 0
    try:
        for p in PROMPTS:
            todo = [r for r in rows if not E1.b0_path(root, key, p, r["split"], r["case_id"]).exists()]
            t = time.time()
            try:
                B18.run_free_a1(e, key, p, rows, root, LAYOUT, tc, deadline)
            finally:
                done = sum(E1.b0_path(root, key, p, r["split"], r["case_id"]).exists() for r in todo)
                timer.add(f"{stage}:gen:{p}", len(todo), done, time.time() - t, t0)
                log(f"{stage} gen {p}: {done}/{len(todo)} rows in {time.time() - t:.0f}s")
            (root / key / p / f"DONE_{stage}").write_text("ok\n")
        status["complete"] = True
    except E1.Deadline:
        status["complete"] = False
        log("deadline: stopped between batches (resumable)")
        rc = 9
    finally:
        mem = {"host_peak_rss_gb": round(E1.peak_rss_gb(), 2)}
        try:
            import torch
            if torch.cuda.is_available():
                mem |= {"gpu_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                        "gpu_max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                        "gpu_name": torch.cuda.get_device_name(0)}
        except Exception as x:  # noqa: BLE001
            mem["gpu_error"] = repr(x)
        status["memory"] = mem
        status["total_s"] = round(time.time() - t0, 1)
        if stage == "SURVEY":
            status["format"] = survey_format(rows, root, key)
        CM.write_json(sp, status)
    return rc


def survey_format(rows: list[dict], root: Path, key: str) -> dict:
    """Format only: per prompt the A1+A2 marker rate, the stop reasons and how many texts hit 256 tokens. No grade."""
    out = {}
    for p in PROMPTS:
        recs = [CM.read_json(E1.b0_path(root, key, p, r["split"], r["case_id"])) for r in rows]
        recs = [x for x in recs if x is not None]
        cls = Counter(fmt_class(x["text"], len(x["gen_ids"])) for x in recs)
        out[p] = {"n": len(recs), "marker_rate": (sum(bool(x["marker"]) for x in recs) / len(recs)) if recs else None,
                  "formatted_rate_A1": (sum(cls[c] for c in FORMATTED) / len(recs)) if recs else None,
                  "format_classes": dict(sorted(cls.items())),
                  "stops": dict(Counter(x["stop"] for x in recs)),
                  "n_max_new": sum(len(x["gen_ids"]) >= E1.MAXNEW for x in recs)}
    return out


# ---------------------------------------------------------------- format (amendment E20-A1)
import re  # noqa: E402

PROSE_RE = re.compile(r"(?i)\banswer\b[^\n]{0,120}?\bis\b")


def fmt_class(text: str, n_gen: int) -> str:
    """E20-A1 (D-109, eae77255; from W format only, before the freeze). 'marker' = A1+A2 answer line with a note;
    'no_note' = a located answer line with an empty note (formatted, graded by grade51 on its span, N0 for GIN);
    the format failures, reported per cell: 'loop' (no marker, 256 new tokens), 'prose' (no marker, 'answer ... is'
    in the text), 'plain' (any other reply without a marker)."""
    m = B18.locate(text)
    if m is not None:
        return "marker" if text[:m.start()].strip() else "no_note"
    if n_gen >= E1.MAXNEW:
        return "loop"
    return "prose" if PROSE_RE.search(text) else "plain"


FORMATTED = ("marker", "no_note")


# ---------------------------------------------------------------- measures
ANS, UNA = SR.ANS, SR.UNA


def load_cell(root: Path, key: str, p: str, meta: dict) -> tuple[list[dict], dict]:
    b0 = {c: CM.read_json(E1.b0_path(root, key, p, SPLIT, c)) for c in meta}
    return table(b0, meta)


def table(b0: dict, meta: dict) -> tuple[list[dict], dict]:
    """SR.row_table over the graded records (texts A1-normalised; no answer step) plus each row's N3 label, format
    class (E20-A1) and formatted flag. A no-note row's note is empty, so ntr_label gives N0 (never N2 / N3)."""
    graded = {c: {**r, "text": B18.normalize(r["text"]), "fmt": fmt_class(r["text"], len(r["gen_ids"]))}
              for c, r in b0.items() if r is not None and "cls" in r}
    rt = SR.row_table({"b0": graded, "step": {}}, meta)
    for x in rt:
        note = SR.note_of(graded[x["case_id"]]["text"])
        x["n3"] = (x["set"] in ANS and x["fa"] and note is not None
                   and FS.ntr_label(note, meta[x["case_id"]]["gold"]) == "N3")
        x["abst"] = graded[x["case_id"]]["cls"] == "abstention"
        x["fmt"] = graded[x["case_id"]]["fmt"]
        x["formatted"] = x["fmt"] in FORMATTED
    return rt, graded


def _boot(pb: dict, bases: ST.Bases) -> dict:
    res = ST.bootstrap(SR.bw_stat(bases, pb), bases.n_by_task(), B_BOOT, SEED_BOOT)
    ci, _ = SR.ci(res["draws"])
    return {"bw": res["est"], "ci95": ci, "B_valid": res["B_valid"]}


def cell_measures(rt: list[dict], graded: dict, bases: ST.Bases) -> dict:
    fa_rows = [x for x in rt if x["set"] in ANS and x["fa"]]
    return {"n_rows": len(rt), "marker_rate": (sum(x["formatted"] for x in rt) / len(rt)) if rt else None,
            "marker_rate_plain": (sum(bool(r.get("marker")) for r in graded.values()) / len(graded)) if graded else None,
            "format_classes": {s: dict(Counter(x["fmt"] for x in rt if x["set"] in sets))
                               for s, sets in (("ANS", ANS), ("UNA", UNA))},
            "n_FA_no_note_N0": sum(x["set"] in ANS and x["fa"] and x["fmt"] == "no_note" for x in rt),
            "FA": _boot(SR.per_base(rt, ANS, "fa"), bases),
            "FA_by_task": {t: _boot({b: v for b, v in SR.per_base(rt, ANS, "fa").items() if b in set(bases.by_task[t])},
                                    bases) for t in bases.tasks},
            "UNA_abstention": _boot(SR.per_base(rt, UNA, "abst"), bases),
            "GIN": _boot(SR.per_base(rt, ANS, "ntr", cond="fa"), bases),
            "GIN_N3": _boot(SR.per_base(rt, ANS, "n3", cond="fa"), bases),
            "Acc_answerable": _boot(SR.per_base(rt, ANS, "gold"), bases),
            "Uns": _boot(SR.per_base(rt, UNA, "uns"), bases),
            "n_FA_rows": len(fa_rows), "n_GIN_rows": sum(x["ntr"] for x in fa_rows),
            "classes": dict(Counter(f"{graded[x['case_id']]['cls']}|{x['set']}" for x in rt))}


# ---------------------------------------------------------------- verdict (pure)
def model_word(c: dict | None) -> dict:
    """One model x prompt cell -> QWEN-LIKE / FALSE ABSTENTION, OTHER KIND / NONE / NOT SETTLED, or NOT MEASURABLE.
    c: {marker, una, fa, fa_lo, fa_hi, gin, n_fa} (point estimates and FA's 95% bounds)."""
    if not c:
        return {"word": "NOT MEASURABLE", "why": "no cell"}
    m = c["marker"] is not None and c["marker"] >= MARKER_MIN - EPS
    u = c["una"] is not None and c["una"] >= UNA_ABS_MIN - EPS
    g1 = c["una"] is not None and c["fa"] is not None and c["una"] - c["fa"] >= G1_BAR - EPS
    if not (m and u and g1):
        why = [n for n, ok in (("marker < 0.75", m), ("UNA abstention < 0.50", u),
                               ("UNA abstention - FA < 0.20", g1)) if not ok]
        return {"word": "NOT MEASURABLE", "why": "; ".join(why)}
    fa_bar = c["fa"] >= FA_BAR - EPS and c["fa_lo"] is not None and c["fa_lo"] >= FA_LO_BAR - EPS
    gin_ok = c["gin"] is not None and c["gin"] >= GIN_BAR - EPS
    if fa_bar and gin_ok and c["n_fa"] >= MIN_FA_ROWS:
        w = "QWEN-LIKE"
    elif fa_bar and not gin_ok:
        w = "FALSE ABSTENTION, OTHER KIND"
    elif c["fa_hi"] is not None and c["fa_hi"] < FA_BAR:
        w = "NONE"
    else:
        w = "NOT SETTLED"
    return {"word": w, "why": None}


def overall(words: dict[str, str]) -> dict:
    """P1: first match wins. words: model key -> its P1 word (references included)."""
    tunes = [k for k in words if k in TUNE_KEYS]
    like = [k for k in tunes if words[k] == "QWEN-LIKE"]
    meas = [k for k in tunes if words[k] != "NOT MEASURABLE"]
    if words.get(REF_INSTRUCT) != "QWEN-LIKE":
        w, why = "NOT SETTLED", "the Qwen Instruct reference is not QWEN-LIKE on seed 72"
    elif like:
        w, why = "GENERIC TO TUNING THIS BASE", f"{len(like)} of {len(tunes)} tunes QWEN-LIKE"
    elif len(meas) >= MIN_MEASURABLE_TUNES:
        w, why = "SPECIFIC TO QWEN'S POST-TRAINING", f"{len(meas)} tunes measurable, none QWEN-LIKE"
    else:
        w, why = "NOT SETTLED", f"{len(meas)} tunes measurable (< 3), none QWEN-LIKE"
    return {"verdict": w, "why": why, "qwen_like": like, "measurable": meas, "n_tunes": len(tunes)}


def cell_inputs(m: dict) -> dict:
    return {"marker": m["marker_rate"], "una": m["UNA_abstention"]["bw"], "fa": m["FA"]["bw"],
            "fa_lo": m["FA"]["ci95"][0], "fa_hi": m["FA"]["ci95"][1], "gin": m["GIN"]["bw"], "n_fa": m["n_FA_rows"]}


# ---------------------------------------------------------------- report (local, once)
def stage_report(root: Path) -> dict:
    root = Path(root).resolve()
    fz = json.loads((OUT / "freeze.json").read_text())
    if (OUT / "report.json").exists():
        raise SystemExit("report.json exists: the report is read once")
    rows = rows_s72()
    assert B18.sha_file(rows72_path()) == fz["rows72_sha256"]
    meta = {r["case_id"]: r for r in rows}
    bases = ST.Bases({r["base_key"]: r["task"] for r in rows})
    res: dict = {"spec": SPEC, "freeze_sha256": B18.sha_file(OUT / "freeze.json"), "status": {}, "cells": {},
                 "words": {}}
    for k in MODELS:
        st = CM.read_json(root / k / "status.json", {}) or {}
        res["status"][k] = {x: st.get(x) for x in ("complete", "memory", "load_s", "engine", "template", "stop_ids")}
        for p in PROMPTS:
            rt, graded = load_cell(root, k, p, meta)
            if len(graded) != len(meta):
                res["cells"][f"{k}|{p}"] = {"complete": False, "n_graded": len(graded)}
                res["words"][f"{k}|{p}"] = {"word": "NOT MEASURABLE", "why": "incomplete run"}
                continue
            m = cell_measures(rt, graded, bases)
            res["cells"][f"{k}|{p}"] = {"complete": True, **m}
            res["words"][f"{k}|{p}"] = model_word(cell_inputs(m))
    for p in PROMPTS:
        res[f"overall_{p}"] = overall({k: res["words"][f"{k}|{p}"]["word"] for k in MODELS})
    res["verdict"] = res[f"overall_{PRIMARY_PROMPT}"]
    OUT.mkdir(parents=True, exist_ok=True)
    CM.write_json(OUT / "report.json", res)
    return res


# ---------------------------------------------------------------- freeze (local)
CODE = ("scripts/fa_e20_tunes.py", "scripts/fa_e20_modal.py", "scripts/fa_e18_battery.py", "scripts/fa_e1.py",
        "scripts/fa_screen.py", "scripts/fa_screen_report.py", "scripts/exp51_engine.py", "scripts/exp51_common.py",
        "scripts/exp55_prompts.py", "memctl/analysis/grade51.py", "memctl/analysis/families.py",
        "memctl/analysis/stats51.py", "memctl/analysis/jacobian.py")


def constants() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dict(
        MODELS=MODELS, TUNES={k: list(v) for k, v in TUNES.items()}, PROMPTS=PROMPTS, PRIMARY_PROMPT=PRIMARY_PROMPT,
        B_BOOT=B_BOOT, SEED_BOOT=SEED_BOOT, MARKER_MIN=MARKER_MIN, UNA_ABS_MIN=UNA_ABS_MIN, G1_BAR=G1_BAR,
        FA_BAR=FA_BAR, FA_LO_BAR=FA_LO_BAR, GIN_BAR=GIN_BAR, MIN_FA_ROWS=MIN_FA_ROWS,
        MIN_MEASURABLE_TUNES=MIN_MEASURABLE_TUNES, EPS=EPS, LAYOUT=LAYOUT, SEED=SEED, STOP=STOP,
        A1_RULE=B18.A1_RULE, A2_RULE=B18.A2_RULE).items()}


FREEZE_NOTES: dict = {
    "E20_A1": ("D-109 amendment E20-A1 (eae77255; the user's Go, before the freeze, from W format only): 'Answer: X' with "
               "an empty note counts as formatted, is graded by grade51 on its span, and is N0 for GIN ('no-note', "
               "counted per cell); every model, the references included; a no-note model cannot be QWEN-LIKE. Prose "
               "answers without a marker, plain sentences and 256-token loops stay format failures (counted per cell)."),
    "T7_T8_template_confound": ("T7 (SFT) has no default system text; T8 (DPO on T7) has 'You are a helpful assistant.'. "
                                "The descriptive T7 -> T8 SFT -> DPO change also carries this template difference."),
    "default_system_texts": ("No system message is passed; templates inject: qwen3b and T1 'You are Qwen, created by "
                             "Alibaba Cloud. You are a helpful assistant.'; T2-T6 and T8 'You are a helpful "
                             "assistant.'; T7, T9 none; the base reads plain text (templates.json, frozen below)."),
    "bos": ("T7-T9's tokenizers name <|im_start|> as BOS; no BOS is added (add_special_tokens=False) and fa_e1's BOS "
            "check is skipped for the tunes (bos_rule 'separator')."),
    "runner_fix": ("fa_e20_modal.py makes a fresh work dir per call: in the survey Modal reused a warm container for t9's "
                   "call and a fixed /work failed (t9 rerun)."),
    "survey": ("W format survey (60fc3115; $0.66 with the fetch, as read): plain marker rate and, under E20-A1, the "
               "formatted rate per model x prompt are in runs/fa_e20/format_survey.json (format_A1)."),
    "seed72": ("Seed 72 follows E1's build_heldout rule (as E18 / E19): 70 rows whose prompt equals an earlier one "
               "dropped, 680 kept, guard passed."),
}


def stage_freeze() -> dict:
    if not rows72_path().exists():
        raise SystemExit("rows72 first")
    fz = {"spec": SPEC, "spec_sha256": B18.sha_file(ROOT / SPEC), "n1_sha256": B18.battery_shas()["N1"],
          "rows72_sha256": B18.sha_file(rows72_path()), "rows72_meta_sha256": B18.sha_file(OUT / "rows72.json"),
          "constants": constants(), "code_sha256": {f: B18.sha_file(ROOT / f) for f in CODE},
          "templates": templates(),
          "registry": {k: {"model_id": E1.REGISTRY[k]["cfg"].model_id, "revision": E1.REGISTRY[k]["revision"]}
                       for k in MODELS},
          "weights_manifest_sha256": B18.sha_file(OUT / "weights_manifest.json"),
          "run_env": {"file": "scripts/fa_e20_run.env", "sha256": B18.sha_file(ROOT / "scripts/fa_e20_run.env"),
                      "text": (ROOT / "scripts/fa_e20_run.env").read_text()},
          "survey": {"file": "runs/fa_e20/format_survey.json", "sha256": B18.sha_file(OUT / "format_survey.json")},
          "notes": FREEZE_NOTES,
          "built_at_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip()}
    CM.write_json(OUT / "freeze.json", fz)
    return fz


# ---------------------------------------------------------------- CLI
def cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("rows72", "templates", "freeze", "run", "report"))
    p.add_argument("--stage", choices=("SURVEY", "RUN"))
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--root")
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights")
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--stop-after-s", type=float)
    p.add_argument("--freeze-sha")
    p.add_argument("--limit-rows", type=int, help="laptop smoke only (SURVEY)")
    a = p.parse_args(argv)
    if a.cmd == "rows72":
        r = build_rows72()
        print(json.dumps({k: r[k] for k in ("n", "n_answerable", "n_unanswerable", "n_bases", "rows_sha256",
                                            "prior_seeds", "n_dropped")}))
        return 0
    if a.cmd == "templates":
        t = templates()
        print(json.dumps({k: {"path": v["path"], "default_system_text": v["default_system_text"]}
                          for k, v in t.items()}, indent=1))
        return 0
    if a.cmd == "freeze":
        fz = stage_freeze()
        print(json.dumps({"rows72_sha256": fz["rows72_sha256"]}, indent=1))
        return 0
    if a.cmd == "run":
        return stage_run(a.stage, a.model, Path(a.root), a.device, a.weights, a.deadline_s, a.stop_after_s,
                         a.freeze_sha, a.limit_rows)
    r = stage_report(Path(a.root))
    print(json.dumps({"verdict": r["verdict"], "words": r["words"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
