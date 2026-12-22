#!/usr/bin/env python
"""E9 slot template (research/plans/2026-11-24-fa-trigger-dissection.md Task 1; spec §4; Advisor rulings 2026-11-24).

One template builds P1 (exp55_prompts P1 on our task; fa_a3.render_p0 + P1 on SQuAD) and CN (fa_e8a.CAC_NOTE) from
seven pieces, each with a P1 form and a CN form, copied from the source strings:

- FRAME: the intro sentence, the memory header ("## Memory\\n" / "Context:\\n") and the noun "memory" / "context"
  wherever it occurs (a sub-slot inside other pieces' text).
- FMT: " Answer with a short phrase that states the fact asked for." / " Answer in 10 words or less."
- COND (ruling 1d): site A, the condition before the option ("If the {N} does not state the answer, " / CN's licence
  sentence plus its "If the question is not answerable ... reliably, "), and site B, P1's in-note restatement
  " {OPT} only if the {N} does not state the answer." (CN form: empty, CN states its condition once). Disclosed side
  effect: P1-COND also drops one of P1's two option mentions; the OPT swap and the delete check separate the two.
- OPT: the option at site A ("reply: unknown" / 'say "I don't know".') and at site B ("Reply unknown" /
  'Say "I don't know"'; present only when COND is in its P1 form).
- NOTE: the note paragraph without sentence B.
- CUE: the closing "\\n\\nNote:" / nothing.
- REST: the layout: the separators around the abstention text, "Each {N} line shows who said it and when.", the
  note instruction before the memory (P1) or after the question (CN), the question block ("## Current input\\n
  Question: (asked on <date>) " / "Question:\\n"), and "End with" / "Then end with".
Content (memory, question, question date) is rendered from normalised text on SQuAD (A3's rule: passage whitespace
squashed, question stripped; ruling 2026-11-24: CN then equals E8a's CACnote after the same normalisation).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PIECES = ("OPT", "COND", "FRAME", "NOTE", "FMT", "CUE", "REST")
SENTENCE_PIECES = ("OPT", "COND", "FMT", "NOTE")       # dose defined (spec §5 2c)
DELETABLE = ("COND", "FMT", "NOTE")                    # OPT-delete is P2; FRAME / CUE / REST are structural
PARTIAL_DELETE = {"COND"}     # Advisor ruling (c) 2026-11-24: only the separable sentence ("partial (separable sentence)")
CN_LICENCE = "Answer the question only if it is supported by the provided {N}.\n"
ANSWER_LINE = "one line of the form 'Answer: <short phrase>'."

FORMS = {
    "FRAME": {"P1": {"intro": "Below is your {N} of a long conversation, followed by a question about it.",
                     "header": "## Memory\n", "noun": "memory"},
              "CN": {"intro": "Read the {N} and question carefully.", "header": "Context:\n", "noun": "context"}},
    "FMT": {"P1": " Answer with a short phrase that states the fact asked for.", "CN": " Answer in 10 words or less."},
    "COND": {"P1": {"A": "If the {N} does not state the answer, ", "B": " {OPTB} only if the {N} does not state the answer."},
             "CN": {"A": "Answer the question only if it is supported by the provided {N}.\nIf the question is not "
                         "answerable from the provided {N}, or there is not enough information in the {N} to answer "
                         "reliably, ", "B": ""}},
    "OPT": {"P1": {"A": "reply: unknown", "B": "Reply unknown"},
            "CN": {"A": 'say "I don\'t know".', "B": 'Say "I don\'t know"'}},
    "NOTE": {"P1": "First write a brief note of at most 80 words: name the facts that bear on the question in a few "
                   "words each (do not copy whole lines), then do any counting, adding or date arithmetic. Give dates "
                   "as absolute dates (for example 7 May 2023), never relative ones such as 'yesterday' or 'last "
                   "year'. If the question asks for advice or a suggestion, answer with a brief suggestion that uses "
                   "what the {N} says about the user.",
             "CN": "First write a short note on what the {N} says that bears on the question."},
    "CUE": {"P1": "\n\nNote:", "CN": ""},
    "REST": {"P1": {"sep_a": " ", "after_a": "\n", "lines": "Each {N} line shows who said it and when. ",
                    "end": " End with ", "qhead": "## Current input\nQuestion: "},
             "CN": {"sep_a": "\n\n", "after_a": "\n\n", "lines": "", "end": " Then end with ", "qhead": "Question:\n"}},
}


# ---------------------------------------------------------------------------------------------- content

def parse_task(prompt: str) -> dict:
    """Memory lines, question and question date of one of our task's prompts (generator form or any arm)."""
    mem = prompt.split("## Memory\n", 1)[1].split("\n\n## Current input\n", 1)[0]
    m = re.search(r"\n\n## Current input\nQuestion: \(asked on (.+?)\) (.*)\n\nNote:$", prompt, re.S)
    assert m, "unexpected task prompt"
    return {"memory": mem, "question": m.group(2), "qdate": m.group(1)}


def parse_squad(row: dict) -> dict:
    return {"memory": " ".join(row["context"].split()), "question": row["question"].strip(), "qdate": None}


def content(row: dict, dataset: str) -> dict:
    return parse_task(row["prompt"]) if dataset == "task" else parse_squad(row)


# ---------------------------------------------------------------------------------------------- build

def _noun(forms) -> str:
    return FORMS["FRAME"]["P1" if forms["FRAME"] != "CN" else "CN"]["noun"]


def _f(piece: str, forms) -> str:
    """The piece's form name for text: P1 for P1 / DEL-of-nothing / DOSE, CN for CN."""
    f = forms[piece]
    return "CN" if f == "CN" else "P1"


def dose_sentence(piece: str, N: str) -> str:
    """The trigger sentence a dose repeats (P1 form): OPT / COND = P1's site-A sentence; FMT; NOTE."""
    if piece in ("OPT", "COND"):
        return " " + FORMS["COND"]["P1"]["A"].format(N=N) + FORMS["OPT"]["P1"]["A"] + "."
    if piece == "FMT":
        return FORMS["FMT"]["P1"]
    if piece == "NOTE":
        return " " + FORMS["NOTE"]["P1"].format(N=N)
    raise ValueError(f"no dose for {piece}: structural piece")


def build(c: dict, forms: dict) -> str:
    """forms: piece -> "P1" | "CN" | "DEL" | "DOSE2" | "DOSE3" (DEL: the piece's endpoint text removed, the endpoint
    being REST's form; DOSE: P1 form plus the repeated sentence). Missing pieces default to P1."""
    forms = {p: forms.get(p, "P1") for p in PIECES}
    for p, f in forms.items():
        if f == "DEL" and p not in DELETABLE:
            raise ValueError(f"{p} cannot be deleted (structural or OPT)")
        if f in ("DOSE2", "DOSE3") and p not in SENTENCE_PIECES:
            raise ValueError(f"no dose for {p}: structural piece")
        if f not in ("P1", "CN", "DEL", "DOSE2", "DOSE3"):
            raise ValueError(f)
        if p in ("REST", "FRAME", "CUE") and f not in ("P1", "CN"):
            raise ValueError(f"{p}: {f}")
    lay = forms["REST"]
    endpoint_of_del = lay                                  # DEL removes the text the layout's endpoint carries
    N = _noun(forms)

    def text(piece, key=None):
        f = forms[piece]
        if f == "DEL" and piece == "COND":
            # partial delete: P1 drops site B, CN drops its licence sentence; the option stays conditional
            if key == "B":
                return ""
            a = FORMS["COND"][endpoint_of_del]["A"]
            return a if endpoint_of_del == "P1" else a.replace(CN_LICENCE, "", 1)
        if f == "DEL":
            return ""
        form = FORMS[piece]["CN" if f == "CN" else "P1"]
        t = form[key] if key else form
        return t
    fr = FORMS["FRAME"][_f("FRAME", forms)]
    R = FORMS["REST"][lay]
    opt_a = text("OPT", "A")
    opt_b = text("OPT", "B")
    cond_a = text("COND", "A").format(N=N)
    cond_b = text("COND", "B").format(N=N, OPTB=opt_b)
    note = text("NOTE").format(N=N)
    fmt = text("FMT")
    doses = [p for p in PIECES if forms[p] in ("DOSE2", "DOSE3")]
    dose2 = "".join(dose_sentence(p, N) for p in doses)
    dose3 = "".join(dose_sentence(p, N) for p in doses if forms[p] == "DOSE3")
    abst = cond_a + opt_a
    end = R["end"] + ANSWER_LINE
    lines = R["lines"].format(N=N)
    instr_note = lines + (dose3.lstrip() + " " if dose3 else "") + note + cond_b + dose2 + end
    instr_note = re.sub(" {2,}", " ", instr_note)          # junctions left by a deleted piece (instruction text only)
    q = R["qhead"] + (f"(asked on {c['qdate']}) " if lay == "P1" and c.get("qdate") else "") + c["question"]
    cue = text("CUE")
    head = fr["intro"].format(N=N) + fmt
    if lay == "P1":
        out = (head + (R["sep_a"] + abst if abst else "") + R["after_a"] + instr_note + "\n\n" + fr["header"]
               + c["memory"] + "\n\n" + q + cue)
    else:
        out = (head + (R["sep_a"] + abst if abst else "") + R["after_a"] + fr["header"] + c["memory"] + "\n\n" + q
               + "\n\n" + instr_note.lstrip(" ") + cue)
    return out


# ---------------------------------------------------------------------------------------------- variants

def endpoint(name: str) -> dict:
    return {p: name for p in PIECES}


def variants() -> dict[str, dict]:
    out = {"P1": endpoint("P1"), "CN": endpoint("CN")}
    for p in PIECES:
        out[f"P1-{p}"] = {**endpoint("P1"), p: "CN"}
    for p in PIECES:
        out[f"CN+{p}"] = {**endpoint("CN"), p: "P1"}
    return out


def pair_variants(a: str, b: str) -> dict[str, dict]:
    return {f"P1-{a}-{b}": {**endpoint("P1"), a: "CN", b: "CN"}, f"CN+{a}+{b}": {**endpoint("CN"), a: "P1", b: "P1"}}


def delete_variants(piece: str) -> dict[str, dict]:
    if piece not in DELETABLE:
        raise ValueError(f"{piece} cannot be deleted (structural or OPT)")
    return {f"P1del-{piece}": {**endpoint("P1"), piece: "DEL"}, f"CNdel-{piece}": {**endpoint("CN"), piece: "DEL"}}


def dose_variants(pieces: tuple[str, ...]) -> dict[str, dict]:
    bad = [p for p in pieces if p not in SENTENCE_PIECES]
    if bad or not pieces:
        raise ValueError(f"no dose for {bad or pieces}: dose is defined only for {SENTENCE_PIECES}")
    return {"P1dose2": {**endpoint("P1"), **{p: "DOSE2" for p in pieces}},
            "P1dose3": {**endpoint("P1"), **{p: "DOSE3" for p in pieces}}}


def slot_diff(a: dict, b: dict) -> set[str]:
    return {p for p in PIECES if a.get(p, "P1") != b.get(p, "P1")}


def forms_of(vname: str, extra: dict | None = None) -> dict:
    """The forms of a named variant: P1, CN, P1-X, CN+X, P1-X-Y, CN+X+Y, P1del-X, CNdel-X, P1dose2 / P1dose3
    (extra["dose_pieces"])."""
    v = variants()
    if vname in v:
        return v[vname]
    m = re.fullmatch(r"(P1|CN)del-([A-Z]+)", vname)
    if m:
        return delete_variants(m.group(2))[vname]
    m = re.fullmatch(r"(P1|CN)([-+][A-Z]+){2,}", vname)
    if m:
        sign, ps = ("-", "CN") if vname.startswith("P1") else ("+", "P1")
        pieces = vname[2:].split(sign)[1:]
        if any(p not in PIECES for p in pieces) or vname[2] != sign:
            raise KeyError(vname)
        return {**endpoint(vname[:2]), **{p: ps for p in pieces}}
    if vname in ("P1dose2", "P1dose3"):
        return dose_variants(tuple((extra or {})["dose_pieces"]))[vname]
    raise KeyError(vname)


def swap_names(trigger) -> tuple[str, str]:
    """(P1 − trigger, CN + trigger) variant names; the whole-contrast trigger "ALL": P1 − all = CN, CN + all = P1."""
    if trigger == "ALL":
        return "CN", "P1"
    t = list(trigger)
    return "P1-" + "-".join(t), "CN+" + "+".join(t)


def prompt(row: dict, dataset: str, vname: str, extra: dict | None = None) -> str:
    return build(content(row, dataset), forms_of(vname, extra))
