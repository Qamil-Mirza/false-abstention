#!/usr/bin/env python
"""E9 token attribution (plan Task 5; spec §5 stage 1 side read-out, dev only, decides nothing). On W rows where
qwen3b falsely abstains under P1 (with a valid answer position), each word of P1's instruction text (memory and
question excluded) is deleted from the prompt in turn and the screen's answer-position margin m (fa_e2_heads.margins:
best "unknown" token minus best other token; valid because P1 offers "unknown") is re-read on the model's own note.
Δm = m(word deleted) − m(original): negative = the word pushes toward "unknown". Correlational.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "runs/fa_e9"
PRIORITY = ("OPT", "FRAMEN", "COND", "NOTE", "FMT", "FRAME", "CUE")


def piece_spans(prompt: str, c: dict) -> list[tuple[int, int, str]]:
    """Character spans of each piece's P1-form text in a P1 prompt (FRAMEN = the noun "memory")."""
    import fa_e9_prompts as PR
    F, N = PR.FORMS, "memory"
    out = []

    def add(s, piece, start=0):
        i = prompt.find(s, start)
        while i >= 0:
            out.append((i, i + len(s), piece))
            i = prompt.find(s, i + len(s))
    add(F["OPT"]["P1"]["A"], "OPT")
    add(F["OPT"]["P1"]["B"], "OPT")
    add(F["COND"]["P1"]["A"].format(N=N), "COND")
    add(F["COND"]["P1"]["B"].format(N=N, OPTB=F["OPT"]["P1"]["B"]), "COND")
    add(F["NOTE"]["P1"].format(N=N), "NOTE")
    add(F["FMT"]["P1"], "FMT")
    add(F["FRAME"]["P1"]["intro"].format(N=N), "FRAME")
    add(F["FRAME"]["P1"]["header"], "FRAME")
    add("Note:", "CUE", len(prompt) - len("Note:"))
    for m in re.finditer(r"\bmemory\b|\bMemory\b", prompt):
        out.append((m.start(), m.end(), "FRAMEN"))
    return out


def chat_text(tok, key: str, prompt: str) -> str:
    """The text E1 encodes for (model, prompt) on the non-P1fs arms (fa_e1.chat_ids's paths)."""
    import fa_e1 as E1
    from memctl.analysis import families as F
    path = E1.chat_path(key, "P1")
    if path == "qwen_wrap":
        from memctl.analysis.jacobian import wrap_chat
        return wrap_chat(tok, prompt)
    if path == "template":
        return F.chat_text(tok, E1.REGISTRY[key]["cfg"], prompt)
    return prompt


def units(tok, prompt: str, c: dict, ids: list[int], key: str = "qwen3b") -> list[dict]:
    """Words of the P1 prompt outside the memory and the question, each with its token indices in `ids` (the model's
    chat ids) and its piece (REST when no piece's P1 text holds it)."""
    chat = chat_text(tok, key, prompt)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    shift = len(ids) - len(enc.input_ids)                  # a BOS id E1 prepends outside the text (plain_bos)
    assert shift in (0, 1) and list(enc.input_ids) == list(ids)[shift:], "chat ids differ from the record's prompt ids"
    off0 = chat.index(prompt)
    m0 = prompt.index(c["memory"])
    m1 = m0 + len(c["memory"])
    q0 = prompt.rindex(c["question"])
    q1 = q0 + len(c["question"])
    spans = piece_spans(prompt, c)
    out = []
    for w in re.finditer(r"\S+", prompt):
        a, b = w.span()
        if not (b <= m0 or a >= m1) or not (b <= q0 or a >= q1):
            continue
        ti = [i + shift for i, (s, e) in enumerate(enc.offset_mapping) if e > off0 + a and s < off0 + b]
        hits = {p for s, e, p in spans if s <= a and b <= e}
        piece = next((p for p in PRIORITY if p in hits), "REST")
        out.append({"span": (a, b), "text": w.group(), "tok_idx": ti, "piece": "FRAME" if piece == "FRAMEN" else piece})
    return out


def occluded(rec: dict, drop: list[int]) -> dict:
    """The record with prompt tokens `drop` deleted and P_ans shifted (gen ids, j unchanged)."""
    d = set(drop)
    ids = [t for i, t in enumerate(rec["prompt_ids"]) if i not in d]
    return {**rec, "prompt_ids": ids, "p_ans": rec["p_ans"] - len(d)}


def occlusion(e, rec: dict, row: dict, U: list[int]) -> list[dict]:
    import fa_e2_heads as H
    import fa_e9_prompts as PR
    c = PR.parse_task(row["src_prompt"])
    us = units(e.tok, row["prompt"], c, rec["prompt_ids"])
    m0 = float(H.margins(e, rec, [{}], U)[0])
    out = []
    for u in us:
        m = float(H.margins(e, occluded(rec, u["tok_idx"]), [{}], U)[0])
        out.append({"span": u["span"], "text": u["text"], "piece": u["piece"], "dm": m - m0})
    return out


def projection(s_per_pass: float, n_rows: int, n_words: int, left_s: float) -> dict:
    """Projected occlusion time: rows x (words + 1 unoccluded pass) x seconds per pass, against the time left."""
    total = s_per_pass * n_rows * (n_words + 1)
    return {"s_per_pass": s_per_pass, "n_rows": n_rows, "n_words": n_words, "total_s": total, "left_s": left_s,
            "fits": total <= left_s}


def probe(e, n_pass: int = 20) -> dict:
    """Seconds per occlusion pass on the pod before any generation (Advisor, 2026-11-24): the longest W P1 prompt with
    a synthetic note ending in "Answer:", n_pass margin reads."""
    import time
    import fa_e1 as E1
    import fa_e2_heads as H
    import fa_e9 as E9
    r = max(E9.rows("task", "W", "P1"), key=lambda x: len(x["prompt"]))
    ids = E1.chat_ids(e.tok, "qwen3b", r["prompt"], "P1")
    gen = list(e.tok(" The memory states it.\nAnswer:", add_special_tokens=False).input_ids)
    rec = {"prompt_ids": ids, "gen_ids": gen, "j": len(gen), "p_ans": len(ids) + len(gen) - 1}
    U = E1.unknown_set(e.tok)["ids"]
    H.margins(e, rec, [{}], U)                                       # warm-up
    t0 = time.time()
    for _ in range(n_pass):
        H.margins(e, rec, [{}], U)
    return {"s_per_pass": (time.time() - t0) / n_pass, "prompt_tokens": len(ids), "n_pass": n_pass}


def run_attr(e, limit: int | None = None, deadline: float | None = None) -> Path:
    """W FA rows of qwen3b under P1 (answerable, abstained, valid P_ans), sorted by case id, first `limit`; stops
    before a row that would start after `deadline` (the generations are already done; the cap is not extended)."""
    import time
    import fa_e1 as E1
    import fa_e9 as E9
    U = E1.unknown_set(e.tok)["ids"]
    recs = [(r, x) for r, x in E9.records("task", "W", "qwen3b", "P1")
            if r["set"] == "ANS" and x.get("p_ans_ok") and E9.grade_task(r, x["text"])["cls"] == "abstain"]
    recs = recs[:limit] if limit else recs
    per_word: dict = {}
    per_piece: dict = {}
    done, stopped, t0 = 0, None, time.time()
    for r, x in recs:
        if deadline and time.time() > deadline:
            stopped = "deadline"
            break
        for u in occlusion(e, x, r, U):
            per_word.setdefault((u["span"][0], u["text"]), []).append(u["dm"])
            per_piece.setdefault(u["piece"], []).append(u["dm"])
        done += 1
        if done == 1:
            print(f"attribution: first row {time.time() - t0:.1f} s; projected {len(recs)} rows "
                  f"{(time.time() - t0) * len(recs):.0f} s", flush=True)
    res = {"rows": done, "rows_planned": len(recs), "stopped": stopped, "seconds": round(time.time() - t0, 1),
           "unit": "word (deleted)", "measure": "dm = m(deleted) - m(P1); m = fa_e2_heads.margins",
           "per_word": [{"pos": k[0], "text": k[1], "mean_dm": float(np.mean(v)), "n": len(v)}
                        for k, v in sorted(per_word.items())],
           "per_piece": {p: {"mean_dm": float(np.mean(v)), "n_words_x_rows": len(v)} for p, v in sorted(per_piece.items())},
           "evidence": "correlational side read-out; decides nothing (spec §5)"}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "attribution_W.json"
    p.write_text(json.dumps(res, indent=1) + "\n")
    return p
