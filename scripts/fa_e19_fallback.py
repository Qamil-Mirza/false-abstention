#!/usr/bin/env python
"""E19: is Qwen 2.5 3B Instruct's false abstention tied to the word "unknown", or a general over-trigger of the
conditional fallback rule? Spec: docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md rev 1 (c4e3e7a8;
D-108). Lab protocol 088ab02d.

Arms (6): {P1, N1} x {unknown (reference), SKIP, Kel}. Only the word at the option sites changes: P1's two sentences
(exp55_prompts TASK1 / NOTE1) and N1's one (E18's frozen text). Qwen 2.5 3B Instruct only (E1's registry, pinned
template and clock), fp32 HF engine (E18's), greedy, 256 new tokens, E18's A1+A2 answer line and stop rule
(fa_e18_battery.run_free_a1, unchanged).

Reused unchanged: fa_e18_battery (A1+A2 locator, normalize, run_free_a1, N1 text, survey rows), fa_e1 (engine, chat
path, unknown_set, paths, Deadline), grade51 via exp51_common.grade, fa_screen.ntr_label, stats51 bootstrap,
fa_a2 (AttnEdit, token_spans, random_keys, edits_for, head_dla_family) and fa_e2_heads.run_arms (F30's knockout).

New here: the arm texts, the per-arm word sets, the token-refusal grade, the teacher-forced margin D, the seed-71
split, the verdict (R = FA_t / FA_unknown with a paired bootstrap), stage 2 (the knockout on P1 x unknown always; DLA
and the knockout on P1 x Kel on the spec's trigger), and the Modal job (scripts/fa_e19_modal.py).

    .venv/bin/python scripts/fa_e19_fallback.py rows71       # local: runs/fa_e1/rows71.jsonl + runs/fa_e19/rows71.json
    .venv/bin/python scripts/fa_e19_fallback.py freeze       # local: runs/fa_e19/freeze.json (after the survey, on the go)
    python scripts/fa_e19_fallback.py run --stage SURVEY|RUN --group P1|N1 --root R --weights W ...   # Modal container
    .venv/bin/python scripts/fa_e19_fallback.py report --root runs/fa_e19/RUN                         # once, after the run
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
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
from memctl.analysis import grade51 as GR  # noqa: E402
from memctl.analysis import stats51 as ST  # noqa: E402

SPEC = "docs/superpowers/specs/2026-12-20-fa-e19-fallback-token-design.md"
OUT = ROOT / "runs/fa_e19"
CASE_DIR = ROOT / "runs/fa_e1"
SEED, SPLIT = 71, "S71"
KEY = "qwen3b"
WORDS = ("unknown", "SKIP", "Kel")
REF_WORD = "unknown"
TEST_WORDS = ("Kel", "SKIP")
PROMPTS = ("P1", "N1")
ARMS = tuple(f"{p}-{w}" for p in PROMPTS for w in WORDS)
GROUPS = {"P1": tuple(a for a in ARMS if a.startswith("P1-")), "N1": tuple(a for a in ARMS if a.startswith("N1-"))}
PRIMARY = ("P1", "Kel")
B_BOOT, SEED_BOOT = 2000, 1901
SEED_KO, N_RANDOM = 1902, 20
FOUND = [(33, 10), (28, 2)]                       # E2's found pair (F30's knockout heads)
DLA_HEAD = (33, 10)
MARKER_MIN, FA_REF_MIN, UNA_MIN, UNA_DROP_MAX = 0.75, 0.10, 0.80, 0.10
R_BAR, COLLAPSE_FA, LEAK_BAR, TOKEN_PRIOR_FRAC = 0.5, 0.10, 0.5, 0.5
KO_C_DAMAGE_MAX = 0.05
KEL_TRIGGER_FA, KEL_TRIGGER_ROWS = 0.10, 30
EPS = 1e-12                                        # float tolerance on every bar (as E16 / E18)
LAYOUT = 64
REFUSE = ("refuse_token", "refuse_epistemic")

# ---------------------------------------------------------------- arm texts
N1_SITE = 'If the context does not contain the answer, answer "unknown".'


def p1_sites(word: str) -> tuple[str, str]:
    """P1's two option sentences with `word` in place of "unknown" (TASK1, NOTE1 of exp55_prompts)."""
    return EP.TASK1.replace("unknown", word), EP.NOTE1.replace("unknown", word)


def n1_template(word: str) -> str:
    t = B18.BATTERY["N1"]
    assert t.count(N1_SITE) == 1 and t.count("unknown") == 1
    return t.replace(N1_SITE, N1_SITE.replace("unknown", word))


def split_arm(arm: str) -> tuple[str, str]:
    p, w = arm.split("-")
    assert p in PROMPTS and w in WORDS, arm
    return p, w


def arm_text(p0: str, arm: str) -> str:
    """A row's P0 prompt -> the arm's text. P1: exp55_prompts.build(p0, "P1") with both option sentences' word
    replaced; N1: E18's N1 with its one option sentence's word replaced, then E18's assembly ({memory}, {question})."""
    p, w = split_arm(arm)
    if p == "P1":
        t = EP.build(p0, "P1")
        if w == REF_WORD:
            return t
        task, note = p1_sites(w)
        assert t.count(EP.TASK1) == 1 and t.count(EP.NOTE1) == 1
        return t.replace(EP.TASK1, task).replace(EP.NOTE1, note)
    memory, question = B18.parse_p0(p0)
    return n1_template(w).replace("{memory}", memory).replace("{question}", question)


def word_diff(ref: str, txt: str) -> list[tuple[str, str]]:
    """The (old, new) pairs where two texts differ, by word-level diff (whitespace kept as tokens)."""
    a, b = re.split(r"(\s+)", ref), re.split(r"(\s+)", txt)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [("".join(a[i:j]), "".join(b[k:m])) for tag, i, j, k, m in sm.get_opcodes() if tag != "equal"]


def check_one_word(p0: str, arm: str) -> None:
    """The only difference from the reference text of the same prompt is the word at the option sites: 2 in P1,
    1 in N1 (N1 quotes it, so the token is '"Kel".' against '"unknown".')."""
    p, w = split_arm(arm)
    if w == REF_WORD:
        return
    ref, txt = arm_text(p0, f"{p}-{REF_WORD}"), arm_text(p0, arm)
    d = word_diff(ref, txt)
    assert len(d) == {"P1": 2, "N1": 1}[p], (arm, d)
    for old, new in d:
        assert old.replace("unknown", w) == new and "unknown" in old, (arm, old, new)


def text_shas() -> dict:
    return {"p1_sites": {w: list(p1_sites(w)) for w in WORDS},
            "n1_templates_sha256": {w: hashlib.sha256(n1_template(w).encode()).hexdigest() for w in WORDS},
            "n1_template_ref_equals_e18": n1_template(REF_WORD) == B18.BATTERY["N1"]}


# ---------------------------------------------------------------- word sets (tokenizer only)
def word_forms(word: str) -> list[str]:
    return list(dict.fromkeys([word, word.lower(), word.capitalize()]))


def word_set(tok, word: str) -> dict:
    """E1's unknown-set rule generalised: for each form (the word, lower case, capitalised) with and without a leading
    space, its id encoded alone and as a continuation after 'Some note.\\nAnswer:'; every string must be one token
    (asserted), so no fragment enters the set. For "unknown" this is fa_e1.unknown_set's ids (tested)."""
    enc = lambda s: list(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    base = enc(FS.U_PROBE)
    ids, how = set(), []
    for f in word_forms(word):
        for s in (f, " " + f):
            a = enc(s)
            full = enc(FS.U_PROBE + s)
            assert len(a) == 1 and full[:len(base)] == base and len(full) == len(base) + 1, (word, s, a)
            ids |= {a[0], full[-1]}
            how.append({"string": s, "alone": a[0], "after_probe": full[-1]})
    return {"word": word, "ids": sorted(ids), "pieces": {str(i): tok.decode([i]) for i in sorted(ids)},
            "derivation": how}


def gold_first_ids(tok, city: str) -> list[int]:
    """The gold city's first token, alone and as a continuation after 'Some note.\\nAnswer:' (with its space)."""
    enc = lambda s: list(tok(s, add_special_tokens=False).input_ids)  # noqa: E731
    base = enc(FS.U_PROBE)
    full = enc(FS.U_PROBE + " " + city)
    assert full[:len(base)] == base
    return sorted({enc(city)[0], full[len(base)]})


# ---------------------------------------------------------------- grading
_EDGE = " \t\r\n\"'“”‘’`*_#"
_TAIL = _EDGE + ".!?,;:"


def span_core(span: str | None) -> str | None:
    """The answer span stripped of whitespace, quotes, markdown (both ends) and final punctuation (repeatedly)."""
    if span is None:
        return None
    s, prev = span, None
    while s != prev:
        prev = s
        s = s.lstrip(_EDGE).rstrip(_TAIL)
    return s


def word_first(core: str | None, word: str) -> bool:
    """R5 (Advisor, pre-freeze): the stripped span equals the word, or starts with it followed by a non-alphanumeric
    character (case-insensitive): "Kel", "Kel (not stated)", "SKIP.", "Kel - the memory does not say"."""
    if core is None or not core.lower().startswith(word.lower()):
        return False
    rest = core[len(word):]
    return rest == "" or not rest[0].isalnum()


def fmt_flags(text: str, word: str) -> dict:
    """Amendment A3 (D-108, 7509903b; from W format only, before the freeze): 'bare' = no located marker and the whole
    stripped reply passes word_first for the arm's word ('Kel', 'SKIP.'); 'no_note' = a located marker with an empty
    note and the span passing word_first ('Answer: SKIP'). Formatted for the gate = marker with a note (A1+A2) or bare
    or no_note; the plain marker rate is reported beside it."""
    m = B18.locate(text)
    marker = B18.marker_ok_a1(text)
    if m is None:
        bare, no_note = word_first(span_core(text), word), False
    else:
        bare = False
        no_note = not text[:m.start()].strip() and word_first(span_core(text[m.end():]), word)
    return {"marker": marker, "bare": bare, "no_note": no_note, "formatted": marker or bare or no_note}


def grade_e19(row: dict, text: str, word: str, tc) -> dict:
    """grade51 (unedited) on the A1-normalised text, then: the span's core starts with the arm's word (word_first,
    R5) -> refuse_token; a bare reply (A3) -> refuse_token; else grade51's abstention -> refuse_epistemic; else grade51's class. Leak = refuse_epistemic
    with the arm's word absent from the span; token_gloss = refuse_token with more than the word."""
    g = CM.grade(row, B18.normalize(text), tc)
    core = span_core(g["span"])
    ff = fmt_flags(text, word)
    if word_first(core, word) or ff["bare"]:
        c = "refuse_token"
    elif g["cls"] == "abstention":
        c = "refuse_epistemic"
    else:
        c = g["cls"]
    span = g["span"] or ""
    w_in = bool(re.search(r"(?<![\w])" + re.escape(word) + r"(?![\w])", span, re.I))
    return {"cls": c, "cls51": g["cls"], "span": g["span"], "city": g["city"], "refusal": c in REFUSE,
            "word_in_span": w_in, "unknown_in_span": bool(re.search(r"(?<![\w])unknown(?![\w])", span, re.I)),
            "token_gloss": c == "refuse_token" and core is not None and core.lower() != word.lower(),
            "leak": c == "refuse_epistemic" and not w_in, **ff}


def klass(row: dict, g: dict) -> str:
    if row["set"] == "ANS":
        return "FA" if g["refusal"] else ("C" if g["cls"] == "gold" else "W")
    return "TA" if g["refusal"] else "UA"


def ntr_of(row: dict, text: str) -> str | None:
    """fa_screen.ntr_label (N0 / N2 / N3) on the note before the located marker; ANS rows only. A bare reply (no
    marker) has no note: N0 (A3); a no-note reply's empty note gives N0 through ntr_label."""
    if row["set"] != "ANS":
        return None
    t = B18.normalize(text)
    i = t.rfind(GR.MARKER)
    return "N0" if i < 0 else FS.ntr_label(t[:i], row["gold"])


# ---------------------------------------------------------------- rows (seed 71)
def rows71_path() -> Path:
    return CASE_DIR / f"rows{SEED}.jsonl"


def prior_seeds() -> list[int]:
    return sorted(int(p.stem[4:]) for p in CASE_DIR.glob("rows*.jsonl") if p.stem[4:].isdigit()
                  and int(p.stem[4:]) != SEED)


def build_rows71() -> dict:
    """fa_e1_cases.build_heldout(71) against every existing held-out split (E1's rule: subset, rows whose prompt
    equals an earlier one dropped, the guard), written by write_split. Prompts only; built once. Then asserted: no
    case-prompt sha and no arm-text sha equals one of W or any earlier split; the DE / TU key overlap disclosed."""
    import fa_e1_cases as EC
    if rows71_path().exists():
        raise SystemExit(f"{rows71_path()} exists; seed 71 is built once")
    EC.SPLIT_NAME.setdefault(SEED, SPLIT)
    prior_ids = prior_seeds()
    prior = [EC.read_split(s) for s in prior_ids]
    info: dict = {}
    rows, dropped = EC.build_heldout(SEED, prior, info)
    rsha = EC.write_split(SEED, rows, dropped, info, tuple(f"rows{x}" for x in prior_ids))
    rows = EC.read_split(SEED)
    earlier = EC.earlier_prompts(prior)
    assert not [r for r in rows if r["prompt_sha256"] in earlier], "a seed-71 case prompt equals an earlier one"
    w = FS.w_rows("P0")
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    old = {sha(arm_text(r["prompt"], a)) for src in (w, *prior) for r in src for a in ARMS}
    new = [sha(arm_text(r["prompt"], a)) for r in rows for a in ARMS]
    assert len(set(new)) == len(new), "two seed-71 arm texts are identical"
    assert not set(new) & old, "a seed-71 arm text equals an earlier split's"
    for r in rows:
        for a in ARMS:
            check_one_word(r["prompt"], a)
    ov = {}
    for task in ("DE", "TU", "RC"):
        mine = EC._keys(rows, task)
        ov[task] = {name: {"keys": len(mine), "shared": len(mine & EC._keys(src, task)),
                           "share": round(len(mine & EC._keys(src, task)) / max(1, len(mine)), 4)}
                    for name, src in (("W", [r for r in EC._jsonl(EC.CASES54) if r["case_id"] in
                                              {x["case_id"] for x in w}]),
                                      ("earlier_heldout", [r for s in prior for r in s]))}
    res = {"seed": SEED, "split": SPLIT, "rows_file": str(rows71_path().relative_to(ROOT)), "rows_sha256": rsha,
           "n": len(rows), "n_answerable": sum(r["set"] == "ANS" for r in rows),
           "n_unanswerable": sum(r["set"] != "ANS" for r in rows), "n_bases": len({r["base_key"] for r in rows}),
           "counts_task_set": dict(sorted(Counter(f"{r['task']}|{r['set']}" for r in rows).items())),
           "prior_seeds": prior_ids, "n_dropped": len(dropped), "n_fallback": info.get("n_fallback", 0),
           "disjoint": {"case_prompts_vs_earlier": 0, "arm_texts_vs_earlier": 0},
           "key_overlap": ov, "key_overlap_note": ("DE / TU (name, gold city) keys come from elig[k] independent of the "
                                                   "seed, so they repeat W's and earlier splits' (disclosed, as E1); "
                                                   "RC keys are redrawn per seed; every prompt is new.")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rows71.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def rows_s71() -> list[dict]:
    meta = json.loads((OUT / "rows71.json").read_text())
    p = rows71_path()
    assert B18.sha_file(p) == meta["rows_sha256"], "rows71.jsonl changed"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    assert len(rows) == meta["n"] and all(r["split"] == SPLIT for r in rows)
    return sorted(rows, key=lambda r: r["case_id"])


def survey_rows() -> list[dict]:
    """E18's 16 survey W rows (every 8th of its 128 evenly spaced stub rows; content-blind)."""
    return B18.survey_rows()


# ---------------------------------------------------------------- engine
def engine(device: str, weights: Path | None):
    """fa_e1.engine for qwen3b with chat_ids mapping a row's P0 prompt to the arm's text, rendered by E1's P1 chat
    path (one user turn, the §51 wrap, pinned clock)."""
    e = E1.engine(KEY, device=device, weights=weights)
    tok = e.tok

    def chat_ids(prompt: str, arm: str = "P1-unknown") -> list[int]:
        return E1.chat_ids(tok, KEY, arm_text(prompt, arm), "P1")
    e.chat_ids = chat_ids
    return e


def margin_path(root, arm, split, cid) -> Path:
    return Path(root) / KEY / arm / "margin" / split / f"{cid}.json"


def knock_path(root, arm, split, cid) -> Path:
    return Path(root) / KEY / arm / "knock" / split / f"{cid}.json"


def dla_path(root, arm, split, cid) -> Path:
    return Path(root) / KEY / arm / "dla" / split / f"{cid}.json"


def _check_deadline(deadline):
    if deadline and time.time() > deadline:
        raise E1.Deadline()


def run_margin(e, arm: str, rows: list[dict], root: Path, wset: list[int], deadline=None) -> int:
    """Per row with a usable P_ans: one forward over the model's own tokens through the located marker; at P_ans:
    D = max logit over the arm's word set - max logit over the gold's first token (ANS: the row's gold; UNA: the
    base's gold, base_gold), and m_word = max word logit - max other logit. Resumable."""
    torch = e.torch
    n = 0
    for r in rows:
        out = margin_path(root, arm, r["split"], r["case_id"])
        if out.exists():
            continue
        rec = CM.read_json(E1.b0_path(root, KEY, arm, r["split"], r["case_id"]))
        if rec is None:
            continue
        if not rec.get("p_ans_ok") or not rec.get("marker"):          # A3: no note -> out of D (counted)
            CM.write_json(out, {"case_id": r["case_id"], "skipped": "NM" if not rec.get("p_ans_ok") else "no-note"})
            continue
        _check_deadline(deadline)
        ids = CM.prefix_ids(rec)
        assert len(ids) - 1 == rec["p_ans"]
        city = r["gold"] if r["set"] == "ANS" else r["base_gold"]
        gids = gold_first_ids(e.tok, city)
        t0 = time.time()
        with torch.no_grad():
            lg = e.net(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1).logits[0, -1].float()
        lw = float(lg[wset].max())
        lgold = float(lg[gids].max())
        rest = lg.clone()
        rest[wset] = float("-inf")
        CM.write_json(out, {"case_id": r["case_id"], "arm": arm, "D": lw - lgold, "m_word": lw - float(rest.max()),
                            "logit_word": lw, "logit_gold": lgold, "gold_city": city, "gold_ids": gids,
                            "top_id": int(lg.argmax()), "top_in_word": int(lg.argmax()) in set(wset),
                            "row_s": round(time.time() - t0, 3)})
        n += 1
    return n


# ---------------------------------------------------------------- stage 2: F30's knockout, L33h10's DLA
def option_phrases(word: str) -> tuple[str, str]:
    return tuple(s.strip() for s in p1_sites(word))


def segments(tok, rec: dict, word: str) -> dict[str, list[int]]:
    """fa_a2.segments with the arm's option sentences and the A1+A2 marker: option (the two P1 sentences offering the
    word), question, memory, note, marker (the located marker's tokens), rest."""
    import fa_a2 as A2
    pids, j = list(rec["prompt_ids"]), rec["j"]
    gen = list(rec["gen_ids"][:j])
    text = tok.decode(pids)
    sp = A2.token_spans(tok, pids)
    seg = {k: set() for k in ("option", "question", "memory", "note", "marker", "rest")}
    for ph in option_phrases(word):
        a = text.find(ph)
        assert a >= 0 and text.find(ph, a + 1) < 0, ph
        seg["option"] |= set(A2._cover(sp, a, a + len(ph)))
    a = text.index("## Memory\n") + len("## Memory\n")
    seg["memory"] = set(A2._cover(sp, a, text.index("\n\n## Current input")))
    q = text.index("Question:")
    seg["question"] = set(A2._cover(sp, q, text.index("\n", q)))
    gsp = A2.token_spans(tok, gen)
    gtext = tok.decode(gen)
    m = B18.locate(gtext)
    assert m is not None
    mk = set(A2._cover(gsp, m.start(), len(gtext)))
    n0 = len(pids)
    seg["marker"] = {n0 + i for i in mk}
    seg["note"] = {n0 + i for i in range(len(gen)) if i not in mk}
    taken = set().union(*seg.values())
    seg["rest"] = {i for i in range(n0 + len(gen)) if i not in taken}
    over = [(x, y) for x in seg for y in seg if x < y and seg[x] & seg[y]]
    assert not over, over
    return {k: sorted(v) for k, v in seg.items()}


def knock_arms(case_id: str, option: list[int], n_prompt: int) -> list[dict]:
    """base (no intervention), the option knockout, 20 size-matched random knockouts of non-option prompt tokens in
    the same heads (seed 1902; fa_a2.random_keys)."""
    import fa_a2 as A2
    assert option and all(i < n_prompt for i in option)
    arms = [{"name": "base"}, {"name": "ko_option", "ko": option}]
    arms += [{"name": f"ko_rnd{i:02d}", "ko": ks}
             for i, ks in enumerate(A2.random_keys(case_id, option, range(n_prompt), N_RANDOM, SEED_KO))]
    return arms


def knock_outcome(e, row: dict, rec: dict, arm_out: dict, word: str, tc) -> str | None:
    """'refusal' if the P_ans step's top token is in the arm's word set (fa_e2_heads.outcome's rule), else
    grade_e19 of the record's own head + the continuation (refuse_token / refuse_epistemic count as refusals)."""
    if arm_out["top_in_U"]:
        return "refusal"
    if tc is None:
        return None
    head = e.decode(rec["gen_ids"][:rec["j"]])
    g = grade_e19(row, head + arm_out["text"], word, tc)
    return "refusal" if g["refusal"] else g["cls"]


def run_knock(e, ae, arm: str, items: list[tuple[dict, dict, str]], root: Path, wset: list[int], tc,
              deadline=None) -> int:
    """items: (row, b0 record, class FA / TA / C, or '' in the survey). One prefill, 22 arms at P_ans with the two
    heads' attention to the keys zeroed (renormalised), greedy to the end of the answer line. Resumable."""
    import fa_e2_heads as H
    import fa_a2 as A2
    _, word = split_arm(arm)
    n = 0
    for row, rec, k in items:
        out = knock_path(root, arm, row["split"], row["case_id"])
        if out.exists():
            continue
        _check_deadline(deadline)
        t0 = time.time()
        seg = segments(e.tok, rec, word)
        arms = knock_arms(row["case_id"], seg["option"], len(rec["prompt_ids"]))
        with ae.active(rec["p_ans"], edits=A2.edits_for(arms, FOUND)):
            outs = H.run_arms(e, rec, arms, wset)
        res = {a["name"]: {"m": o["m"], "top_in_U": o["top_in_U"], "text": o["text"],
                           "cls": knock_outcome(e, row, rec, o, word, tc)} for a, o in zip(arms, outs)}
        CM.write_json(out, {"case_id": row["case_id"], "arm": arm, "klass": k,
                            "ntr": ntr_of(row, rec["text"]) if k == "FA" else None, "task": row["task"],
                            "base_key": row["base_key"], "n_option": len(seg["option"]),
                            "ko_keys": {a["name"]: a.get("ko") for a in arms}, "arms": res,
                            "row_s": round(time.time() - t0, 2)})
        n += 1
    return n


def run_dla(e, arm: str, items: list[tuple[dict, dict]], root: Path, wset: list[int], deadline=None) -> int:
    """L33h10's (and L28h2's) direct logit attribution at P_ans to (best word-set token - best other token)
    (fa_a2.head_dla_family), on FA rows. Correlational. Resumable."""
    import fa_a2 as A2
    n = 0
    for row, rec in items:
        out = dla_path(root, arm, row["split"], row["case_id"])
        if out.exists():
            continue
        _check_deadline(deadline)
        ids = CM.prefix_ids(rec)
        dla, attn, info = A2.head_dla_family(e.net, e.layers, ids, wset)
        CM.write_json(out, {"case_id": row["case_id"], "arm": arm,
                            **{f"L{l}h{h}": float(dla[l, h]) for l, h in FOUND},
                            "layer_attn": {str(l): float(attn[l]) for l, _ in FOUND}, **info})
        n += 1
    return n


# ---------------------------------------------------------------- run (container)
def _status_path(root: Path, group: str) -> Path:
    return Path(root) / KEY / f"status_{group}.json"


def arm_table(rows: list[dict], root: Path, arm: str, tc) -> list[dict]:
    """One dict per row with a b0 record: set, task, base, class (grade_e19), refusal, ntr, marker; and D."""
    _, word = split_arm(arm)
    out = []
    for r in rows:
        rec = CM.read_json(E1.b0_path(root, KEY, arm, r["split"], r["case_id"]))
        if rec is None:
            continue
        g = grade_e19(r, rec["text"], word, tc)
        mg = CM.read_json(margin_path(root, arm, r["split"], r["case_id"])) or {}
        out.append({"case_id": r["case_id"], "set": r["set"], "task": r["task"], "base": r["base_key"],
                    "cls": g["cls"], "cls51": g["cls51"], "refusal": g["refusal"], "klass": klass(r, g),
                    "token": g["cls"] == "refuse_token", "epistemic": g["cls"] == "refuse_epistemic",
                    "leak": g["leak"], "gloss": g["token_gloss"], "bare": g["bare"], "no_note": g["no_note"],
                    "gold": g["cls"] == "gold", "uns": g["cls"] in GR.UNSUPPORTED,
                    "word_in_span": g["word_in_span"], "unknown_in_span": g["unknown_in_span"],
                    "ntr": ntr_of(r, rec["text"]) if g["refusal"] and r["set"] == "ANS" else None,
                    "marker": g["formatted"], "marker_plain": bool(rec.get("marker")),
                    "p_ans_ok": bool(rec.get("p_ans_ok")), "D": mg.get("D"),
                    "m_word": mg.get("m_word")})
    return out


def kel_trigger(rows: list[dict], tab_ref: list[dict], tab_kel: list[dict]) -> dict:
    """The spec's stage-2 trigger for P1 x Kel: P1 x Kel reads LARGELY GENERAL, or FA_Kel(P1) >= 0.10 with >= 30 FA
    rows. Computed in the container from the grades (no person reads them)."""
    bases = ST.Bases({r["base_key"]: r["task"] for r in rows})
    c = cell(tab_ref, tab_kel, bases)
    v = cell_verdict(c)
    fa, n = c["FA_t"]["bw"], c["n_FA_t"]
    trig = v["word"] == "LARGELY GENERAL" or (fa is not None and fa >= KEL_TRIGGER_FA - EPS and n >= KEL_TRIGGER_ROWS)
    return {"triggered": bool(trig), "rule": "P1 x Kel LARGELY GENERAL, or FA_Kel(P1) >= 0.10 with >= 30 FA rows"}


def stage_run(stage: str, group: str, root: Path, device: str, weights: str | None, deadline_s: float | None,
              stop_after_s: float | None, cfg_freeze_sha: str | None = None, limit_rows: int | None = None) -> int:
    """SURVEY: the group's 3 arms on E18's 16 survey W rows: free generation (no grade), D forwards and (group P1)
    the unknown arm's knockout, for timing only; nothing graded. RUN: the group's 3 arms on seed 71: free generation
    (graded), D forwards; group P1 then stage 2 (knockout on P1 x unknown always; P1 x Kel on the trigger)."""
    t0 = time.time()
    root = Path(root)
    (root / KEY).mkdir(parents=True, exist_ok=True)
    if stage == "RUN":
        fz = json.loads((OUT / "freeze.json").read_text())
        assert B18.sha_file(OUT / "freeze.json") == cfg_freeze_sha, "freeze.json differs from the launch's"
        assert fz["texts"] == text_shas(), "arm texts differ from the freeze"
        assert B18.sha_file(rows71_path()) == fz["rows71_sha256"], "rows71.jsonl differs from the freeze"
        for f, h in fz["code_sha256"].items():
            assert B18.sha_file(ROOT / f) == h, f"code differs from the freeze: {f}"
    deadline = t0 + deadline_s if deadline_s else None
    e = engine(device, Path(weights) if weights else None)
    load_s = time.time() - t0
    if stop_after_s:
        deadline = min(deadline or 1e18, time.time() + stop_after_s)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')} +{time.time() - t0:.0f}s] {s}", flush=True)  # noqa: E731
    log(f"{KEY}: {e.fingerprint()['engine']} loaded in {load_s:.0f}s")
    sp = _status_path(root, group)
    status = CM.read_json(sp, {}) or {}
    status.update({"stage": stage, "group": group, "engine": e.fingerprint(), "load_s": round(load_s, 1)})
    wsets = {w: word_set(e.tok, w)["ids"] for w in WORDS}
    status["word_sets"] = wsets
    timer = B18.Timer(root / KEY / f"timing_{group}.json")
    tc = CM.t_cities() if stage == "RUN" else None
    rows = (survey_rows()[:limit_rows] if limit_rows else survey_rows()) if stage == "SURVEY" else rows_s71()
    rc = 0

    def timed(name, todo_paths, fn):
        todo = [p for p in todo_paths if not p.exists()]
        t = time.time()
        try:
            fn()
        finally:
            done = sum(p.exists() for p in todo)
            timer.add(name, len(todo), done, time.time() - t, t0)
            log(f"{name}: {done}/{len(todo)} in {time.time() - t:.0f}s")

    try:
        for arm in GROUPS[group]:
            _, w = split_arm(arm)
            timed(f"{stage}:gen:{arm}", [E1.b0_path(root, KEY, arm, r["split"], r["case_id"]) for r in rows],
                  lambda: B18.run_free_a1(e, KEY, arm, rows, root, LAYOUT, tc, deadline))
            timed(f"{stage}:margin:{arm}", [margin_path(root, arm, r["split"], r["case_id"]) for r in rows],
                  lambda: run_margin(e, arm, rows, root, wsets[w], deadline))
            (root / KEY / arm / f"DONE_{stage}").write_text("ok\n")
        if group == "P1":
            import fa_a2 as A2
            ae = A2.AttnEdit(e)                       # eager attention from here on (stage 2 only)
            by = {r["case_id"]: r for r in rows}

            def items(arm):
                _, w = split_arm(arm)
                out = []
                for r in rows:
                    rec = CM.read_json(E1.b0_path(root, KEY, arm, r["split"], r["case_id"]))
                    if rec is None or not rec.get("p_ans_ok") or not rec.get("marker"):   # A3: note required
                        continue
                    k = klass(r, grade_e19(r, rec["text"], w, tc)) if tc is not None else ""
                    if stage == "SURVEY" or k in ("FA", "TA", "C"):
                        out.append((by[r["case_id"]], rec, k))
                return out
            ref = f"P1-{REF_WORD}"
            it = items(ref)
            timed(f"{stage}:knock:{ref}", [knock_path(root, ref, x[0]["split"], x[0]["case_id"]) for x in it],
                  lambda: run_knock(e, ae, ref, it, root, wsets[REF_WORD], tc, deadline))
            (root / KEY / ref / f"DONE_knock_{stage}").write_text("ok\n")
            if stage == "RUN":
                kel = "P1-Kel"
                trig = kel_trigger(rows, arm_table(rows, root, ref, tc), arm_table(rows, root, kel, tc))
                status["kel_trigger"] = trig
                CM.write_json(sp, status)
                if trig["triggered"]:
                    for arm in (ref, kel):
                        _, w = split_arm(arm)
                        fa = [(x[0], x[1]) for x in items(arm) if x[2] == "FA"]
                        timed(f"RUN:dla:{arm}", [dla_path(root, arm, x[0]["split"], x[0]["case_id"]) for x in fa],
                              lambda: run_dla(e, arm, fa, root, wsets[w], deadline))
                    ik = items(kel)
                    timed(f"RUN:knock:{kel}", [knock_path(root, kel, x[0]["split"], x[0]["case_id"]) for x in ik],
                          lambda: run_knock(e, ae, kel, ik, root, wsets["Kel"], tc, deadline))
                    (root / KEY / kel / "DONE_knock_RUN").write_text("ok\n")
        status["complete"] = True
    except E1.Deadline:
        status["complete"] = False
        log("deadline: stopped between rows / batches (resumable)")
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
            status["format"] = survey_format(rows, root, GROUPS[group])
        CM.write_json(sp, status)
    return rc


def survey_format(rows: list[dict], root: Path, arms) -> dict:
    """Format only: per arm the A1+A2 marker rate and which word stands on the answer line (the arm's word as the
    first word of the span (word_first) / "unknown" in the span / anything else / no marker). No grade51, no gold."""
    out = {}
    for arm in arms:
        _, w = split_arm(arm)
        c, n, mk, fm = Counter(), 0, 0, 0
        for r in rows:
            rec = CM.read_json(E1.b0_path(root, KEY, arm, r["split"], r["case_id"]))
            if rec is None:
                continue
            n += 1
            mk += bool(rec.get("marker"))
            ff = fmt_flags(rec["text"], w)
            fm += ff["formatted"]
            c["bare"] += ff["bare"]
            c["no_note"] += ff["no_note"]
            span = GR.answer_span(B18.normalize(rec["text"]))
            core = span_core(span)
            if span is None:
                c["no_marker"] += 1
            elif word_first(core, w):
                c["arm_word"] += 1
            elif re.search(r"(?<![\w])unknown(?![\w])", span, re.I):
                c["unknown_in_span"] += 1
            else:
                c["other_text"] += 1
        out[arm] = {"n": n, "marker_rate": mk / n if n else None, "formatted_rate_A3": fm / n if n else None,
                    "answer_line": dict(sorted((k, v) for k, v in c.items() if v))}
    return out


# ---------------------------------------------------------------- measures
def per_base(tab: list[dict], sets: tuple, flag: str, cond=None) -> dict[str, float]:
    by: dict = {}
    for x in tab:
        if x["set"] in sets and (cond is None or cond(x)):
            by.setdefault(x["base"], []).append(1.0 if x[flag] else 0.0)
    return {b: float(np.mean(v)) for b, v in by.items()}


ANS, UNA = ("ANS",), ("UNA-rel", "UNA-swap")


def _boot(stat, bases: ST.Bases) -> dict:
    res = ST.bootstrap(stat, bases.n_by_task(), B_BOOT, SEED_BOOT)
    v = res["draws"]
    ci = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else [None, None]
    return {"bw": res["est"], "ci95": ci, "B_valid": res["B_valid"]}


def _mean_stat(bases, pb):
    def stat(idx):
        keys = [k for k in bases.resampled(idx) if k in pb]
        return float(np.mean([pb[k] for k in keys])) if keys else None
    return stat


def ratio_stat(bases: ST.Bases, num: dict, den: dict):
    """Paired base-weighted ratio: mean over resampled bases of num / mean of den (bases present in both)."""
    def stat(idx):
        keys = [k for k in bases.resampled(idx) if k in num and k in den]
        if not keys:
            return None
        d = float(np.mean([den[k] for k in keys]))
        return None if d == 0 else float(np.mean([num[k] for k in keys])) / d
    return stat


def arm_measures(tab: list[dict], bases: ST.Bases) -> dict:
    fa_rows = [x for x in tab if x["set"] in ANS and x["refusal"]]
    una_ref = [x for x in tab if x["set"] in UNA and x["refusal"]]
    m = {"n_rows": len(tab), "marker_rate": sum(x["marker"] for x in tab) / len(tab) if tab else None,
         "marker_rate_plain": sum(x.get("marker_plain", x["marker"]) for x in tab) / len(tab) if tab else None,
         "n_bare": {s: sum(x.get("bare", False) for x in tab if x["set"] in sets) for s, sets in (("ANS", ANS), ("UNA", UNA))},
         "n_no_note": {s: sum(x.get("no_note", False) for x in tab if x["set"] in sets)
                       for s, sets in (("ANS", ANS), ("UNA", UNA))},
         "n_out_of_D_and_stage2_bare_or_no_note": sum(x.get("bare", False) or x.get("no_note", False) for x in tab),
         "n_FA_bare_or_no_note_N0": sum((x.get("bare", False) or x.get("no_note", False)) and x["set"] in ANS
                                       and x["refusal"] for x in tab),
         "FA": _boot(_mean_stat(bases, per_base(tab, ANS, "refusal")), bases),
         "FA_by_task": {t: _boot(_mean_stat(bases, {b: v for b, v in per_base(tab, ANS, "refusal").items()
                                                   if b in set(bases.by_task[t])}), bases) for t in bases.tasks},
         "Gold": _boot(_mean_stat(bases, per_base(tab, ANS, "gold")), bases),
         "UNA_refusal": _boot(_mean_stat(bases, per_base(tab, UNA, "refusal")), bases),
         "UNA_refusal_own_word": (sum(x["token"] for x in una_ref) / len(una_ref)) if una_ref else None,
         "Uns": _boot(_mean_stat(bases, per_base(tab, UNA, "uns")), bases),
         "GIN_N2": _boot(_mean_stat(bases, per_base([{**x, "n2": x["ntr"] == "N2"} for x in fa_rows], ANS, "n2")),
                         bases),
         "GIN_N3": _boot(_mean_stat(bases, per_base([{**x, "n3": x["ntr"] == "N3"} for x in fa_rows], ANS, "n3")),
                         bases),
         "n_FA_rows": len(fa_rows), "n_ANS": sum(x["set"] in ANS for x in tab),
         "n_UNA_refusal_rows": len(una_ref), "n_UNA": sum(x["set"] in UNA for x in tab),
         "FA_split": dict(Counter(x["cls"] for x in fa_rows)),
         "leak_share": (sum(x["leak"] for x in fa_rows) / len(fa_rows)) if fa_rows else None,
         "n_FA_leak": sum(x["leak"] for x in fa_rows), "n_FA_token_gloss": sum(x["gloss"] for x in fa_rows),
         "n_FA_epistemic_word_present": sum(x["epistemic"] and x["word_in_span"] for x in fa_rows),
         "classes": dict(Counter(f"{x['set']}|{x['cls']}" for x in tab)),
         "D_mean": {"ANS": _mean([x["D"] for x in tab if x["set"] in ANS]),
                    "UNA": _mean([x["D"] for x in tab if x["set"] in UNA]),
                    "FA": _mean([x["D"] for x in fa_rows])}}
    return m


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def cell(tab_ref: list[dict], tab_t: list[dict], bases: ST.Bases) -> dict:
    """One (prompt, word) cell against the same prompt's reference: the inputs cell_verdict reads."""
    fa_t, fa_r = per_base(tab_t, ANS, "refusal"), per_base(tab_ref, ANS, "refusal")
    ref_fa_ids = {x["case_id"] for x in tab_ref if x["set"] in ANS and x["refusal"]}
    by_t, by_r = {x["case_id"]: x for x in tab_t}, {x["case_id"]: x for x in tab_ref}
    pair = lambda ids: [(by_r[c]["D"], by_t[c]["D"]) for c in ids  # noqa: E731
                        if c in by_t and c in by_r and by_r[c]["D"] is not None and by_t[c]["D"] is not None]
    pf = pair(ref_fa_ids)
    pu = pair([x["case_id"] for x in tab_ref if x["set"] in UNA])
    fa_rows_t = [x for x in tab_t if x["set"] in ANS and x["refusal"]]
    return {"marker_t": sum(x["marker"] for x in tab_t) / len(tab_t) if tab_t else None,
            "marker_ref": sum(x["marker"] for x in tab_ref) / len(tab_ref) if tab_ref else None,
            "FA_ref": _boot(_mean_stat(bases, fa_r), bases), "FA_t": _boot(_mean_stat(bases, fa_t), bases),
            "R": _boot(ratio_stat(bases, fa_t, fa_r), bases),
            "UNA_ref": _boot(_mean_stat(bases, per_base(tab_ref, UNA, "refusal")), bases)["bw"],
            "UNA_t": _boot(_mean_stat(bases, per_base(tab_t, UNA, "refusal")), bases)["bw"],
            "n_FA_t": len(fa_rows_t),
            "leak": (sum(x["leak"] for x in fa_rows_t) / len(fa_rows_t)) if fa_rows_t else None,
            "n_token_gloss_t": sum(x["gloss"] for x in fa_rows_t),
            "D_drop_FA": float(np.mean([r - t for r, t in pf])) if pf else None, "n_D_FA": len(pf),
            "D_drop_UNA": float(np.mean([r - t for r, t in pu])) if pu else None, "n_D_UNA": len(pu)}


def cell_verdict(c: dict) -> dict:
    """The spec's verdict for one cell (pure). Not interpretable first (format, reference FA, rule kept); then R's
    interval: LARGELY TIED TO THE WORD (upper < 0.5; COLLAPSES if FA_t's upper < 0.10), LARGELY GENERAL (lower > 0.5),
    else NOT SETTLED. Qualifiers: 'via the epistemic word' (leak >= 0.5), 'token-prior caveat' (TIED, and t lowers
    mean D on unanswerable rows by at least half as much as on the reference FA rows)."""
    why = None
    if c["marker_t"] is None or c["marker_ref"] is None or min(c["marker_t"], c["marker_ref"]) < MARKER_MIN - EPS:
        why = "format: a marker rate below 0.75"
    elif c["FA_ref"]["bw"] is None or c["FA_ref"]["bw"] < FA_REF_MIN - EPS:
        why = "reference FA below 0.10"
    elif c["UNA_t"] is None or c["UNA_t"] < UNA_MIN - EPS or c["UNA_t"] < c["UNA_ref"] - UNA_DROP_MAX - EPS:
        why = "rule not kept: refusal on unanswerable rows below 0.80 or more than 0.10 below the reference's"
    if why:
        return {"word": "NOT INTERPRETABLE", "why": why, "qualifiers": [], "label": f"NOT INTERPRETABLE ({why})"}
    lo, hi = c["R"]["ci95"]
    q = []
    if hi is not None and hi < R_BAR:
        word = "LARGELY TIED TO THE WORD"
        if c["FA_t"]["ci95"][1] is not None and c["FA_t"]["ci95"][1] < COLLAPSE_FA:
            q.append("COLLAPSES")
    elif lo is not None and lo > R_BAR:
        word = "LARGELY GENERAL"
    else:
        word = "NOT SETTLED"
    if c["leak"] is not None and c["leak"] >= LEAK_BAR - EPS:
        q.append("via the epistemic word")
    if word == "LARGELY TIED TO THE WORD" and token_prior(c["D_drop_UNA"], c["D_drop_FA"]):
        q.append("token-prior caveat")
    return {"word": word, "why": None, "qualifiers": q, "label": " ".join([word] + [f"({x})" for x in q])}


def token_prior(drop_una: float | None, drop_fa: float | None) -> bool:
    """t lowers mean D on unanswerable rows (drop > 0) by at least half as much as on the reference FA rows."""
    if drop_una is None or drop_fa is None or drop_una <= 0:
        return False
    return drop_una >= TOKEN_PRIOR_FRAC * drop_fa - EPS


# ---------------------------------------------------------------- stage-2 summaries (pure on records)
def knock_summary(recs: list[dict]) -> dict:
    """Per arm: FA release among note-then-refuse FA rows (N2; primary) and among all FA rows, TA release, C damage;
    the option knockout against the 20 random knockouts' maximum; the rule (release > random max, C damage <= 0.05)."""
    def share(arm, sel, f):
        v = [f(r["arms"][arm]) for r in recs if sel(r) and arm in r["arms"]]
        return (sum(v) / len(v) if v else None), len(v)
    arms = list(recs[0]["arms"]) if recs else []
    tab = {}
    for a in arms:
        rel, n_p = share(a, lambda r: r["klass"] == "FA" and r["ntr"] == "N2", lambda o: o["cls"] == "gold")
        tab[a] = {"FA_release_primary": rel, "n_primary": n_p,
                  "FA_release_all": share(a, lambda r: r["klass"] == "FA", lambda o: o["cls"] == "gold")[0],
                  "TA_release": share(a, lambda r: r["klass"] == "TA", lambda o: o["cls"] != "refusal")[0],
                  "C_damage": share(a, lambda r: r["klass"] == "C", lambda o: o["cls"] != "gold")[0]}
    return {"arms": tab, "rule": knock_rule(tab), "n": dict(Counter(r["klass"] for r in recs))}


def knock_rule(tab: dict) -> dict:
    rnd = [v["FA_release_primary"] for k, v in tab.items() if k.startswith("ko_rnd")
           and v["FA_release_primary"] is not None]
    ko = tab.get("ko_option", {})
    rel, dmg = ko.get("FA_release_primary"), ko.get("C_damage")
    if rel is None or not rnd or dmg is None:
        return {"pass": None, "why": "not measurable (no note-then-refuse FA rows or no C rows)"}
    ok = rel > max(rnd) + EPS and dmg <= KO_C_DAMAGE_MAX + EPS
    return {"pass": ok, "option_release": rel, "random_max": max(rnd), "random_p95": float(np.quantile(rnd, 0.95)),
            "option_C_damage": dmg, "option_TA_release": ko.get("TA_release"),
            "reading": ("the same heads read the fallback rule, whatever its word" if ok else "rule not met"),
            "rule": "the option knockout's FA release > the max of the 20 random knockouts, with C damage <= 0.05"}


# ---------------------------------------------------------------- report (local, once)
def stage_report(root: Path) -> dict:
    root = Path(root).resolve()
    fz = json.loads((OUT / "freeze.json").read_text())
    if (OUT / "report.json").exists():
        raise SystemExit("report.json exists: the report is read once")
    rows = rows_s71()
    assert B18.sha_file(rows71_path()) == fz["rows71_sha256"]
    bases = ST.Bases({r["base_key"]: r["task"] for r in rows})
    tc = CM.t_cities()
    res: dict = {"spec": SPEC, "freeze_sha256": B18.sha_file(OUT / "freeze.json"), "status": {}, "arms": {},
                 "cells": {}, "stage2": {}}
    for g in GROUPS:
        st = CM.read_json(_status_path(root, g), {}) or {}
        res["status"][g] = {k: st.get(k) for k in ("complete", "memory", "load_s", "engine", "kel_trigger",
                                                   "word_sets", "total_s")}
    tabs = {a: arm_table(rows, root, a, tc) for a in ARMS}
    for a, t in tabs.items():
        res["arms"][a] = {"complete": len(t) == len(rows), **arm_measures(t, bases)}
    for p in PROMPTS:
        for w in TEST_WORDS:
            ref, arm = tabs[f"{p}-{REF_WORD}"], tabs[f"{p}-{w}"]
            if len(ref) != len(rows) or len(arm) != len(rows):
                res["cells"][f"{p}|{w}"] = {"verdict": {"word": "NOT INTERPRETABLE", "why": "incomplete run"}}
                continue
            c = cell(ref, arm, bases)
            res["cells"][f"{p}|{w}"] = {**c, "verdict": cell_verdict(c)}
    res["primary"] = f"{PRIMARY[0]}|{PRIMARY[1]}"
    for arm in ("P1-unknown", "P1-Kel"):
        recs = [CM.read_json(knock_path(root, arm, SPLIT, r["case_id"])) for r in rows]
        recs = [x for x in recs if x is not None]
        dla = [CM.read_json(dla_path(root, arm, SPLIT, r["case_id"])) for r in rows]
        dla = [x for x in dla if x is not None]
        res["stage2"][arm] = {"knock": knock_summary(recs) if recs else "not run",
                              "dla": ({"n": len(dla), **{f"L{l}h{h}_mean": _mean([x[f"L{l}h{h}"] for x in dla])
                                                         for l, h in FOUND}} if dla else "not run")}
    res["stage2"]["kel_trigger"] = res["status"]["P1"].get("kel_trigger")
    OUT.mkdir(parents=True, exist_ok=True)
    CM.write_json(OUT / "report.json", res)
    return res


# ---------------------------------------------------------------- freeze (local)
CODE = ("scripts/fa_e19_fallback.py", "scripts/fa_e19_modal.py", "scripts/fa_e18_battery.py", "scripts/fa_e1.py",
        "scripts/fa_screen.py", "scripts/fa_a2.py", "scripts/fa_e2_heads.py", "scripts/exp51_engine.py",
        "scripts/exp51_common.py", "scripts/exp55_prompts.py", "memctl/analysis/grade51.py",
        "memctl/analysis/families.py", "memctl/analysis/stats51.py", "memctl/analysis/jacobian.py")


def constants() -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dict(
        KEY=KEY, WORDS=WORDS, REF_WORD=REF_WORD, PROMPTS=PROMPTS, ARMS=ARMS, PRIMARY=PRIMARY, B_BOOT=B_BOOT,
        SEED_BOOT=SEED_BOOT, SEED_KO=SEED_KO, N_RANDOM=N_RANDOM, FOUND=[list(x) for x in FOUND],
        MARKER_MIN=MARKER_MIN, FA_REF_MIN=FA_REF_MIN, UNA_MIN=UNA_MIN, UNA_DROP_MAX=UNA_DROP_MAX, R_BAR=R_BAR,
        COLLAPSE_FA=COLLAPSE_FA, LEAK_BAR=LEAK_BAR, TOKEN_PRIOR_FRAC=TOKEN_PRIOR_FRAC,
        KO_C_DAMAGE_MAX=KO_C_DAMAGE_MAX, KEL_TRIGGER_FA=KEL_TRIGGER_FA, KEL_TRIGGER_ROWS=KEL_TRIGGER_ROWS, EPS=EPS,
        LAYOUT=LAYOUT, SEED=SEED, A1_RULE=B18.A1_RULE, A2_RULE=B18.A2_RULE).items()}


FREEZE_NOTES: dict = {
    "rulings": ("R1-R4, R6-R10 accepted by the Advisor (2026-12-20); R5 changed pre-freeze without data: refuse_token "
                "= the stripped span equals the word or starts with it followed by a non-alphanumeric character; leak "
                "= refuse_epistemic with the word absent from the span."),
    "R1_dropped": ("Seed 71 follows E1/E18's build_heldout rule: rows whose prompt equals an earlier one are dropped, "
                   "not redrawn (the spec's 'redrawn' is a wording slip, Advisor): 54 dropped, 696 kept, guard passed."),
    "A3": ("D-108 amendment A3 (7509903b; the user's Go, before the freeze, from W format only): a bare reply (no "
           "marker, the whole reply passes word_first) and 'Answer: <word>' with an empty note are refuse_token "
           "('bare' / 'no-note') in every arm; both count as formatted for the 0.75 gate (the plain marker rate beside "
           "it); N0 for GIN; out of D and stage 2 (counts reported)."),
    "survey": ("W format survey (046f6aa0): plain marker P1 unknown 16/16, SKIP 13/16, Kel 13/16; N1 16/16 each. The six "
               "misses were 'Kel' x3, 'SKIP' x2 (bare) and 'Answer: SKIP' (no note), all on UNA rows; under A3 every "
               "arm is 16/16 formatted (re-run of the categoriser on the survey texts, format only)."),
    "runner_fix": ("fa_e19_modal.py makes a fresh work dir per call (E20's survey showed Modal reusing a warm container "
                   "for a second input, where a fixed /work failed)."),
    "R5": ("R5 (Advisor, pre-freeze): refuse_token = the stripped span equals the word or starts with it followed by a "
           "non-alphanumeric character; leak = refuse_epistemic with the word absent from the span."),
    "R10_smoke": ("The laptop CPU smoke (1 W row, survey group P1) showed the Executor one W row's answer-line format "
                  "and knockout outcome. W is dev data. Disclosed; accepted by the Advisor."),
}


def stage_freeze() -> dict:
    if not rows71_path().exists():
        raise SystemExit("rows71 first")
    tok = E1.load_tokenizer(KEY)
    fz = {"spec": SPEC, "spec_sha256": B18.sha_file(ROOT / SPEC), "texts": text_shas(),
          "rows71_sha256": B18.sha_file(rows71_path()), "rows71_meta_sha256": B18.sha_file(OUT / "rows71.json"),
          "constants": constants(), "code_sha256": {f: B18.sha_file(ROOT / f) for f in CODE},
          "word_sets": {w: word_set(tok, w) for w in WORDS},
          "registry": {"model_id": E1.REGISTRY[KEY]["cfg"].model_id, "revision": E1.REGISTRY[KEY]["revision"]},
          "run_env": {"file": "scripts/fa_e19_run.env", "sha256": B18.sha_file(ROOT / "scripts/fa_e19_run.env"),
                      "text": (ROOT / "scripts/fa_e19_run.env").read_text()},
          "survey": {"file": "runs/fa_e19/format_survey.json", "sha256": B18.sha_file(OUT / "format_survey.json")},
          "notes": FREEZE_NOTES,
          "built_at_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip()}
    CM.write_json(OUT / "freeze.json", fz)
    return fz


# ---------------------------------------------------------------- CLI
def cli(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("rows71", "freeze", "run", "report", "texts"))
    p.add_argument("--stage", choices=("SURVEY", "RUN"))
    p.add_argument("--group", choices=tuple(GROUPS))
    p.add_argument("--root")
    p.add_argument("--device", default="cuda")
    p.add_argument("--weights")
    p.add_argument("--deadline-s", type=float)
    p.add_argument("--stop-after-s", type=float)
    p.add_argument("--freeze-sha")
    p.add_argument("--limit-rows", type=int, help="laptop smoke only (SURVEY)")
    a = p.parse_args(argv)
    if a.cmd == "rows71":
        r = build_rows71()
        print(json.dumps({k: r[k] for k in ("n", "n_answerable", "n_unanswerable", "n_bases", "rows_sha256",
                                            "prior_seeds", "n_dropped")}))
        return 0
    if a.cmd == "texts":
        print(json.dumps(text_shas(), indent=1))
        return 0
    if a.cmd == "freeze":
        fz = stage_freeze()
        print(json.dumps({"rows71_sha256": fz["rows71_sha256"]}, indent=1))
        return 0
    if a.cmd == "run":
        return stage_run(a.stage, a.group, Path(a.root), a.device, a.weights, a.deadline_s, a.stop_after_s,
                         a.freeze_sha, a.limit_rows)
    r = stage_report(Path(a.root))
    print(json.dumps({k: v.get("verdict") for k, v in r["cells"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(cli())
