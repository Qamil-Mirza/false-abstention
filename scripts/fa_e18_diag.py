#!/usr/bin/env python
"""E18 descriptive diagnostics after the report (not part of the verdict): among each cell's FA rows (answerable rows
graded "unknown"), the split of E1's ntr_label into N2 (gold in the note, no denial phrase = GIN), N3 (gold in the
note with a denial phrase) and N0 (gold not in the note), with the denial phrases that fired on N3 rows. Row counts,
not base-weighted.
    .venv/bin/python scripts/fa_e18_diag.py > runs/fa_e18/gin_diagnostics.txt
"""
import json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import fa_e18_battery as D  # noqa: E402
import fa_screen as FS  # noqa: E402
from fa_screen_report import note_of  # noqa: E402

rows = {r["case_id"]: r for r in D.rows_s70()}
root = ROOT / "runs/fa_e18/RUN"
for key in D.MODELS:
    for p in D.PROMPTS:
        lab, den = Counter(), Counter()
        for c, r in rows.items():
            if r["set"] != "ANS":
                continue
            b = D.CM.read_json(D.E1.b0_path(root, key, p, "S70", c))
            if b is None or b.get("cls") != "abstention":
                continue
            note = note_of(D.normalize(b["text"])) or ""
            l = FS.ntr_label(note, r["gold"])
            lab[l] += 1
            if l == "N3":
                den[FS.NTR_DEN.search(note).group(0).lower()] += 1
        n = sum(lab.values())
        print(f"{key:9s} {p}: FA rows {n:3d}  N2 {lab['N2']:3d}  N3 {lab['N3']:3d}  N0 {lab['N0']:3d}"
              f"  gold-in-note any (N2+N3) {((lab['N2'] + lab['N3']) / n) if n else float('nan'):.3f}  denial hits {dict(den.most_common(4))}")
