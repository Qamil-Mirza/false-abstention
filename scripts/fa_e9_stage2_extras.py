#!/usr/bin/env python
"""E9 stage-2 report extras (Advisor 2026-11-24): adds to runs/fa_e9/report_stage2.json, after fa_e9.py report --stage
stage2 has written it, (a) the freeze-amendments table (all held-out freeze amendments: sha before -> after, the
commit and its time, what had been run and read at that moment, the effect on the non-Gemma models), (b) the
confirmation status and label, (c) the 2c random-set labels from the mech wrapper. Report additions only.

    PYTHONPATH=$PWD:$PWD/scripts python scripts/fa_e9_stage2_extras.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/fa_e9"

# per amendment (in order): the commit that recorded it, what had been run / read then, effect on non-Gemma models
CONTEXT = [
    {"commit": "9d40f8c", "name": "layouts (llama3b, gemma4b)",
     "run_read": "held-out pod running (qwen3b, qwen3b_base done; phi4mini generating); nothing copied back, graded or "
                 "read",
     "non_gemma_effect": "Llama: batch size only (no output change); Qwen, base Qwen, Phi: none (layouts at run time "
                         "as before)"},
    {"commit": "e6c4377", "name": "mech: exhaustive layer-matched set when < 20 random pairs",
     "run_read": "held-out pod running (Phi mech); nothing copied back, graded or read",
     "non_gemma_effect": "none: Qwen, Llama and Phi have >= 20 layer-matched pairs, so fa_e9_mech.random_pairs is used "
                         "unchanged"},
    {"commit": "450171b", "name": "mech: head size from the text config",
     "run_read": "held-out copy-back moved into place; SQuAD held-out judge (Qwen + Phi) running; no held-out reply, "
                 "judge result or report read",
     "non_gemma_effect": "none: get_text_config() is the config itself for Qwen, Llama and Phi (same head size)"},
    {"commit": "6ad1fae", "name": "report logic: the confirmation rule under trigger ALL",
     "run_read": "judge done (status counts only: 1,350 ok, 8 failed); the earlier confirm report computed no "
                 "held-out number (confirmed: null); no held-out number computed or read",
     "non_gemma_effect": "report logic only (Qwen's confirmation); no model output, generation, grading or mech "
                         "change"}]


def commit_time(c: str) -> str:
    return subprocess.run(["git", "show", "-s", "--format=%cd", "--date=format-local:%Y-%m-%d %H:%M PT", c],
                          cwd=ROOT, capture_output=True, text=True, env={"TZ": "America/Los_Angeles"}).stdout.strip()


def main() -> int:
    rp = OUT / "report_stage2.json"
    rep = json.loads(rp.read_text())
    fz = json.loads((OUT / "freeze_heldout.json").read_text())
    am = fz.get("amendments", [])
    assert len(am) == len(CONTEXT), (len(am), len(CONTEXT))
    chain = [a["replaces_sha256"] for a in am] + [None]
    import hashlib
    chain[-1] = hashlib.sha256((OUT / "freeze_heldout.json").read_bytes()).hexdigest()
    rep["freeze_amendments"] = [
        {"n": i + 1, "what": ctx["name"], "sha_before": chain[i][:12], "sha_after": chain[i + 1][:12],
         "commit": ctx["commit"], "made_at": commit_time(ctx["commit"]), "run_and_read_at_that_moment": ctx["run_read"],
         "effect_on_non_gemma_models": ctx["non_gemma_effect"], "scope": a.get("scope"), "by": a.get("by")}
        for i, (a, ctx) in enumerate(zip(am, CONTEXT))]
    conf = json.loads((OUT / "report_confirm.json").read_text())
    rep["confirmation"] = {"confirmed": conf.get("confirmed"), "label": conf.get("label"),
                           "rule": conf.get("rule")}
    sc = OUT / "mech_2c_scale.json"
    if sc.exists():
        rep["2c_random_set_labels"] = {k: v.get("random_set") for k, v in json.loads(sc.read_text()).items()}
    rp.write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps({"freeze_amendments": rep["freeze_amendments"], "confirmation": rep["confirmation"],
                      "2c_random_set_labels": rep.get("2c_random_set_labels")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
