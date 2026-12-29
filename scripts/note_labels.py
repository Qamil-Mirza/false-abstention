#!/usr/bin/env python
"""Label the notes of false abstentions for Figure 3a, with a wider denial check than the saved label.

The saved label (`fa_screen.ntr_label`) misses "does not mention", "do not have enough information" and similar. NEGATION is
the check behind the correction in EXPERIMENTS.md section 71. A note that names the answer counts as "gold + denial" if
either check fires.

    .venv/bin/python scripts/note_labels.py            # needs the E12 and E18 raw replies unpacked (archive/README.md)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "results/note_labels.json"
NEGATION = re.compile(r"\bnot\b|n't\b|\bno\b|without|lack|insufficient|unclear", re.I)
SAVED = {"N2": "strict", "N3": "gold_denial", "N0": "not_in_note"}
CLASSES = ("strict", "gold_denial", "not_in_note")
E7_NOTES = "runs/fa_e18/posthoc/e7_notes.json"
E18_REPORT = "runs/fa_e18/report.json"
E12_REPORT = "runs/fa_e12/S66/report.json"
SECTION_71 = {"qwen3b|N1": (49, 57), "qwen3b|N2": (0, 20), "qwen3b|N3": (32, 40), "qwen3b|N4": (79, 79)}


def corrected(saved: str, note: str) -> str:
    """The saved class, with "strict" moved to "gold_denial" when the note holds a negation."""
    return "gold_denial" if saved == "strict" and NEGATION.search(note) else saved


def e7_notes() -> dict[str, list[tuple[str, str, str]]]:
    """Seed 60, P1, judge labels: cell -> (case id, saved class, note)."""
    out: dict = {}
    for key, rows in json.loads((ROOT / E7_NOTES).read_text())["rows"].items():
        model, _, label = key.split("|")
        if label == "abstain":
            out.setdefault(f"{model}|P1", []).extend((r["case"], SAVED[r["ntr"]], r["note"]) for r in rows)
    return out


def e18_notes(raw: Path) -> dict[str, list[tuple[str, str, str]]]:
    """Seed 70, neutral prompts N1-N4, Qwen and Llama."""
    import fa_e18_battery as D
    import fa_screen as FS
    from fa_screen_report import note_of
    out: dict = {}
    for model in ("qwen3b", "llama3b"):
        for prompt in D.PROMPTS:
            for r in D.rows_s70():
                if r["set"] != "ANS":
                    continue
                b = D.CM.read_json(D.E1.b0_path(raw / "runs/fa_e18/RUN", model, prompt, "S70", r["case_id"]))
                if b is None:
                    raise SystemExit(f"E18 raw reply missing: {model} {prompt} {r['case_id']} (archive/README.md)")
                if b["cls"] == "abstention":
                    note = note_of(D.normalize(b["text"])) or ""
                    out.setdefault(f"{model}|{prompt}", []).append(
                        (r["case_id"], SAVED[FS.ntr_label(note, r["gold"])], note))
    return out


def e12_notes(raw: Path) -> dict[str, list[tuple[str, str, str]]]:
    """Seed 66, Llama under P1-NOTE, direct lookups and updates."""
    import fa_e12_heads as H
    import fa_screen as FS
    from fa_screen_report import note_of
    out = []
    for r in H.rows("S66", "pn"):
        if not r["set"].startswith("ANS"):
            continue
        p = raw / f"runs/fa_e12/S66/gen/llama3b/PN/b0/S66/{r['case_id']}.json"
        if not p.exists():
            raise SystemExit(f"E12 raw reply missing: {p} (archive/README.md)")
        b = json.loads(p.read_text())
        if b["cls"] == "abstention":
            note = note_of(b["text"]) or ""
            out.append((r["case_id"], SAVED[FS.ntr_label(note, r["gold"])], note))
    return {"llama3b|P1-NOTE": out}


def tally(rows: list[tuple[str, str, str]], source: str) -> dict:
    s = Counter(c for _, c, _ in rows)
    k = Counter(corrected(c, note) for _, c, note in rows)
    return {"source": source, "n": len(rows), "saved": {c: s[c] for c in CLASSES}, "corrected": {c: k[c] for c in CLASSES},
            "moved_to_gold_denial": sorted(i for i, c, note in rows if corrected(c, note) != c)}


def problems(doc: dict) -> list[str]:
    """Disagreements with the committed reports and with the counts recorded in EXPERIMENTS.md section 71."""
    bad, cells = [], doc["cells"]
    e18 = json.loads((ROOT / E18_REPORT).read_text())["cells"]
    e12 = json.loads((ROOT / E12_REPORT).read_text())["populations"]
    want = {"llama3b|P1-NOTE": (e12["FA"], e12["FA_ntr"])}
    for name in cells:
        if name in e18:
            m = e18[name]["measures"]
            want[name] = (m["n_FA_rows"], m["counts"]["NtR_rows"][0])
    e7: dict = {}
    for key, v in json.loads((ROOT / E7_NOTES).read_text())["summary"].items():
        model, _, label = key.split("|")
        if label == "abstain":
            n, strict = e7.get(f"{model}|P1", (0, 0))
            e7[f"{model}|P1"] = (n + v["n"], strict + v["ntr"].get("N2", 0))
    want |= e7
    for name, c in cells.items():
        got = (c["n"], c["saved"]["strict"])
        if got != want[name]:
            bad.append(f"{name}: (n, saved strict) {got}, report has {want[name]}")
        for part in ("saved", "corrected"):
            if sum(c[part].values()) != c["n"]:
                bad.append(f"{name}: {part} counts do not add up to {c['n']}")
        if c["saved"]["strict"] - c["corrected"]["strict"] != len(c["moved_to_gold_denial"]):
            bad.append(f"{name}: moved rows do not explain the correction")
    for name, (moved, strict) in SECTION_71.items():
        got = (len(cells[name]["moved_to_gold_denial"]), cells[name]["saved"]["strict"])
        if got != (moved, strict):
            bad.append(f"{name}: {got} moved of strict, section 71 has {(moved, strict)}")
    if doc["check"]["negation_regex"] != NEGATION.pattern:
        bad.append("negation_regex differs from scripts/note_labels.py")
    return bad


def build(raw: Path) -> dict:
    import fa_screen as FS
    cells = {}
    for source, notes in ((E7_NOTES, e7_notes()), ("runs/fa_e18/RUN", e18_notes(raw)),
                          ("runs/fa_e12/S66/gen", e12_notes(raw))):
        cells |= {name: tally(rows, source) for name, rows in notes.items()}
    return {"what": "Notes of false abstentions (answerable question, answer 'unknown'), row counts, post hoc",
            "check": {
                "strict": "the note names the gold city and neither regex matches",
                "gold_denial": "the note names the gold city and either regex matches",
                "not_in_note": "the note does not name the gold city",
                "saved_denial_regex": FS.NTR_DEN.pattern, "negation_regex": NEGATION.pattern, "flags": "IGNORECASE",
                "limits": "The negation can be about something else (all 5 rows it moves on qwen3b|P1), and 'cannot' is "
                          "not matched (all 8 rows left as strict on qwen3b|N1 say 'cannot determine')."},
            "cells": cells}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT, help="folder that holds the unpacked runs/")
    doc = build(ap.parse_args(argv).raw.resolve())
    if bad := problems(doc):
        raise SystemExit("\n".join(bad))
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    for name, c in doc["cells"].items():
        print(f"{name:18s} n {c['n']:3d}  saved {tuple(c['saved'].values())}  corrected {tuple(c['corrected'].values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
