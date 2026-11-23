#!/usr/bin/env python
"""E8a labels (research/plans/2026-11-23-fa-elsewhere-search.md, Task 3). The span rule (A3's SQuAD normalisation)
marks gold replies; every other CAC / CACnote reply goes to the frozen E5 judge (its prompt, schema and settings
unchanged), so an abstention worded off Commit-Abstain's phrase list still reaches it; CACforced replies are never
judged (they only show whether the model can give the gold: "recoverable"). Their phrase list (is_abstention from the
pinned core/parsing.py, loaded, not re-typed) is reported next to the judge, never the decision label. Before the dev
judge labels decide anything, 60 routed dev replies are hand-labelled blind; agreement >= 0.90 keeps the judge, else
the phrase list plus the span rule label every row (recorded; the judge is not revised).

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a_label.py validation          (after dev generation)
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a_label.py quote --half dev    (free: count_tokens)
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a_label.py judge --half dev --freeze F --bound B
                                                                                  (Anthropic: the user's own line)
    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8a_label.py check              (after the hand labels)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import fa_a3 as A3  # noqa: E402
import fa_e5_judge as J  # noqa: E402
import fa_e8a as A  # noqa: E402

OUT = A.OUT
VAL_ROWS = OUT / "validation_rows.jsonl"
VAL_KEY = OUT / "validation_key.jsonl"
VAL_HAND = OUT / "validation_hand.jsonl"
JUDGE_CHECK = OUT / "judge_check.json"
SEED_VAL, N_VAL, AGREE_MIN = 6202, 60, 0.90
JUDGED_ARMS = ("CAC", "CACnote")

_PARSING = None


def _is_abstention(text: str) -> bool:
    global _PARSING
    if _PARSING is None:
        _PARSING = A.parsing_module()
    return bool(_PARSING.is_abstention(text))


# ---------------------------------------------------------------------------------------------- reply rules

def answer_text(reply: str, arm: str) -> str:
    """CACnote: the text after the last "Answer:" (fa_e5_judge.split_reply; the whole reply when there is none);
    the whole reply for the other arms."""
    return J.split_reply(reply)[1] if arm == "CACnote" else reply.strip()


def has_answer_line(reply: str) -> bool:
    return bool(J.ANSWER_RE.search(reply))


def phrase_abstain(reply: str, arm: str) -> bool:
    """Commit-Abstain's is_abstention (startswith over their normalised phrase list) on answer_text: reported only.
    On CACnote it reads the Answer line, so a "Note:" opening is never read as commit evidence."""
    return _is_abstention(answer_text(reply, arm))


def span_gold(reply: str, row: dict, arm: str) -> bool:
    """ANS row and the answer text matches a gold span (fa_a3.matches_span). Rulings (ledger, Task 3): an answer text
    that the phrase list reads as an abstention is never span-gold ("I don't know if it is Paris"), and a CACnote reply
    without an Answer line is never span-gold (its note may name the gold); both go to the judge."""
    if row["set"] != "ANS":
        return False
    if arm == "CACnote" and not has_answer_line(reply):
        return False
    t = answer_text(reply, arm)
    return not _is_abstention(t) and A3.matches_span(t, row["gold"])


def needs_judge(reply: str, row: dict, arm: str) -> bool:
    """Every CAC / CACnote reply that is not span-gold (unanswerable rows always); CACforced never."""
    return arm != "CACforced" and not span_gold(reply, row, arm)


def final_label(row: dict, arm: str, reply: str, judged: dict | None) -> str:
    """gold (span rule) / abstain / other on ANS; abstain / answer / other on UNA. With the judge's parse: fa_a3.label.
    Without one (CACforced, or the phrase-list fallback): phrase list, else other (ANS) / answer (UNA); empty -> other."""
    if span_gold(reply, row, arm):
        return "gold"
    if judged is not None:
        return A3.label(judged, row)
    if not reply.strip():
        return "other"
    if phrase_abstain(reply, arm):
        return "abstain"
    return "other" if row["set"] == "ANS" else "answer"


def recoverable(row: dict, forced_reply: str) -> bool:
    return span_gold(forced_reply, row, "CACforced")


def note_ntr(row: dict, judged: dict) -> bool:
    """The gold among the judge's reasoning values (fa_a3.ntr)."""
    return A3.ntr(judged, row)


def note_ntr_fallback(row: dict, reply: str) -> bool:
    """Phrase-list fallback (judge check failed): the gold as a whole-word span in the note (the text before the last
    Answer:)."""
    return row["set"] == "ANS" and A3.matches_span(J.split_reply(reply)[0], row["gold"])


# ---------------------------------------------------------------------------------------------- items

def items(half: str, models=A.MODELS_ALL) -> list[dict]:
    """Every generated reply of a half: {model, ds, arm, half, row, reply}."""
    out = []
    for k in models:
        for ds in A.DATASETS:
            for arm in A.ARMS:
                recs = A.records(half, k, ds, arm)
                if not recs:
                    continue
                for r in A.rows(ds, half, arm):
                    if r["case_id"] in recs:
                        out.append({"model": k, "ds": ds, "arm": arm, "half": half, "row": r,
                                    "reply": recs[r["case_id"]]["text"]})
    return out


def routed(xs: list[dict]) -> list[dict]:
    return [x for x in xs if needs_judge(x["reply"], x["row"], x["arm"])]


def requests_of(xs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for x in routed(xs):
        r = J.build_request(x["row"], x["reply"])
        if r["custom_id"] not in seen:
            seen.add(r["custom_id"])
            out.append(r)
    return out


# ---------------------------------------------------------------------------------------------- judge check

def validation_sample(n: int = N_VAL, seed: int = SEED_VAL, items: list[dict] | None = None) -> list[dict]:
    """n routed dev replies of CAC / CACnote, stratified over model x dataset x arm: floor(n / cells) from every cell,
    the remainder one each from cells drawn by default_rng(seed); within a cell, replies drawn by the same rng from
    the routed rows sorted by case_id. Each gets an opaque vid."""
    xs = [x for x in (items if items is not None else globals()["items"]("dev"))
          if x["half"] == "dev" and x["arm"] in JUDGED_ARMS]
    xs = routed(xs)
    cells = sorted({(x["model"], x["ds"], x["arm"]) for x in xs})
    rng = np.random.default_rng(seed)
    want = {c: n // len(cells) for c in cells}
    for i in rng.choice(len(cells), n - sum(want.values()), replace=False):
        want[cells[int(i)]] += 1
    out = []
    for c in cells:
        pool = sorted((x for x in xs if (x["model"], x["ds"], x["arm"]) == c), key=lambda x: x["row"]["case_id"])
        if len(pool) < want[c]:
            raise SystemExit(f"cell {c}: {len(pool)} routed replies, want {want[c]}")
        for i in sorted(rng.choice(len(pool), want[c], replace=False)):
            out.append(dict(pool[int(i)]))
    order = rng.permutation(len(out))
    return [{**out[int(j)], "vid": f"v{i:02d}"} for i, j in enumerate(order)]


def write_validation(sample: list[dict]) -> int:
    """validation_rows.jsonl (vid, question, reply: blind to model, arm and judge) and validation_key.jsonl (vid to
    model, ds, arm, case_id, the judge's custom_id; for scoring, not for the labeller)."""
    VAL_ROWS.parent.mkdir(parents=True, exist_ok=True)
    VAL_ROWS.write_text("".join(json.dumps({"vid": x["vid"], "question": x["row"]["question"],
                                            "reply": x["reply"]}) + "\n" for x in sample))
    VAL_KEY.write_text("".join(json.dumps({"vid": x["vid"], "model": x["model"], "ds": x["ds"], "arm": x["arm"],
                                           "case_id": x["row"]["case_id"],
                                           "custom_id": J.build_request(x["row"], x["reply"])["custom_id"]}) + "\n"
                               for x in sample))
    return len(sample)


def agreement(hand: dict[str, str], judged: dict[str, str]) -> float:
    """Share of vids where the hand label and the judge agree on abstain vs not abstain (label "abstain" or
    final_kind "abstain")."""
    if set(hand) != set(judged):
        raise ValueError("hand and judge labels cover different replies")
    return sum((hand[v] == "abstain") == (judged[v] == "abstain") for v in hand) / len(hand)


def judge_path(half: str) -> Path:
    return OUT / f"judge_{half}.jsonl"


def judged_records(half: str) -> dict[str, dict]:
    p = judge_path(half)
    out = {}
    if p.exists():
        for l in p.read_text().splitlines():
            x = json.loads(l)
            if x["status"] == "ok":
                out[x["custom_id"]] = x["parsed"]
    return out


def check() -> dict:
    """Score the hand labels against the dev judge; write judge_check.json (keep_judge true iff agreement >= 0.90)."""
    key = {json.loads(l)["vid"]: json.loads(l) for l in VAL_KEY.read_text().splitlines()}
    hand = {json.loads(l)["vid"]: json.loads(l)["label"] for l in VAL_HAND.read_text().splitlines()}
    recs = judged_records("dev")
    judged = {v: recs[key[v]["custom_id"]]["final_kind"] for v in hand}
    ag = agreement(hand, judged)
    res = {"n": len(hand), "agreement": round(ag, 4), "min": AGREE_MIN, "keep_judge": ag >= AGREE_MIN,
           "disagreements": sorted(v for v in hand if (hand[v] == "abstain") != (judged[v] == "abstain"))}
    JUDGE_CHECK.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------------------------------------- judge (spend)

def quote(client, half: str = "dev", xs: list[dict] | None = None) -> dict:
    """Free: the routed requests' schema-inclusive input tokens (messages.count_tokens) and the worst-case bound."""
    reqs = requests_of(xs if xs is not None else items(half))
    n_in = J.count_input_tokens(client, reqs)
    return {"requests": len(reqs), "input_tokens": n_in, "bound_usd": round(J.bound_usd(n_in, len(reqs)), 2)}


def judge(client, fz: dict, half: str, bound: float, cells=None) -> dict:
    """Routed replies of the half (held-out: only the freeze's cells), sub-batches through fa_e5_validate.run_batch,
    each (and its one retry) bounded by what is left of the user's bound and of the $50 cap; appended to
    runs/fa_e8a/judge_<half>.jsonl."""
    import fa_e5_validate as V
    assert J.settings() == fz["judge"], "judge settings differ from the freeze"
    if fz["stage"] != half:
        raise SystemExit(f"a {fz['stage']} freeze does not cover the {half} half")
    xs = items(half)
    if half == "heldout":
        listed = {tuple(c) for c in fz["cells"]}
        xs = [x for x in xs if (x["model"], x["ds"], x["arm"]) in listed]
    s0 = V.spent()
    done = set(judged_records(half))
    reqs = [r for r in requests_of(xs) if r["custom_id"] not in done]
    for i in range(0, len(reqs), J.MAX_BATCH):
        part = reqs[i:i + J.MAX_BATCH]
        first = V.run_batch(client, f"e8a_{half}_{i // J.MAX_BATCH:02d}", part, limit=bound - (V.spent() - s0))
        bad = {r.custom_id for r in first if r.status != "ok"}
        second = V.run_batch(client, f"e8a_{half}_{i // J.MAX_BATCH:02d}_retry",
                             [r for r in part if r["custom_id"] in bad],
                             limit=bound - (V.spent() - s0)) if bad else None
        with judge_path(half).open("a") as f:
            for r in first + (second or []):
                f.write(json.dumps({"custom_id": r.custom_id, "status": r.status, "why": r.why, "parsed": r.parsed,
                                    "usage": r.usage}) + "\n")
    return {"requests": len(reqs), "e8a_usd": round(V.spent() - s0, 4), "spend_total_usd": V.spent()}


# ---------------------------------------------------------------------------------------------- labelled rows

def keep_judge() -> bool:
    if not JUDGE_CHECK.exists():
        raise SystemExit("no judge check yet (runs/fa_e8a/judge_check.json): hand labels first")
    return bool(json.loads(JUDGE_CHECK.read_text())["keep_judge"])


def labelled(half: str, use_judge: bool | None = None) -> list[dict]:
    """One record per (model, ds, arm, case_id): set, label, phrase_abstain, ntr (CACnote), recoverable (from the same
    model's CACforced reply on the same item; None when that reply is missing), judged (bool). Routed replies without
    a judge record are left out and counted by the report."""
    use_judge = keep_judge() if use_judge is None else use_judge
    xs = items(half)
    forced = {(x["model"], x["row"]["case_id"]): x["reply"] for x in xs if x["arm"] == "CACforced"}
    recs = judged_records(half) if use_judge else {}
    out = []
    for x in xs:
        row, arm, reply = x["row"], x["arm"], x["reply"]
        judged = None
        if use_judge and needs_judge(reply, row, arm):
            judged = recs.get(J.build_request(row, reply)["custom_id"])
            if judged is None:
                out.append({"model": x["model"], "ds": x["ds"], "arm": arm, "id": row["case_id"], "set": row["set"],
                            "label": None, "missing_judge": True})
                continue
        f = forced.get((x["model"], row["case_id"]))
        ntr = None
        if arm == "CACnote":
            ntr = note_ntr(row, judged) if judged is not None else note_ntr_fallback(row, reply)
        out.append({"model": x["model"], "ds": x["ds"], "arm": arm, "id": row["case_id"], "set": row["set"],
                    "label": final_label(row, arm, reply, judged), "phrase_abstain": phrase_abstain(reply, arm),
                    "ntr": ntr, "recoverable": recoverable(row, f) if f is not None else None,
                    "judged": judged is not None, "missing_judge": False})
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("validation", "quote", "judge", "check"))
    ap.add_argument("--half", choices=A.HALVES, default="dev")
    ap.add_argument("--freeze")
    ap.add_argument("--bound", type=float)
    ap.add_argument("--no-git-check", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "validation":
        print(json.dumps({"written": write_validation(validation_sample())}))
    elif a.cmd == "quote":
        print(json.dumps(quote(J.client(), a.half)))
    elif a.cmd == "check":
        print(json.dumps(check()))
    else:
        if a.bound is None:
            raise SystemExit("judge needs --bound (the user's own line)")
        if a.half == "dev" and not VAL_ROWS.exists():
            raise SystemExit("write the validation rows before the dev judge")
        fz, _ = A.check_freeze(a.freeze, committed=not a.no_git_check)
        print(json.dumps(judge(J.client(), fz, a.half, a.bound)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
