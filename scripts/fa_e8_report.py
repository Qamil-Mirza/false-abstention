#!/usr/bin/env python
"""E8 shared gate, stop rule and reports (research/plans/2026-11-23-fa-elsewhere-search.md, Task 4; spec §4, §7).

E8a gate per model x dataset x arm (CAC, CACnote): FA >= 0.10 with 95% lower bound >= 0.05; share of FA rows that had
the answer >= 0.50 (CAC: recoverable, the same model's CACforced reply on the item is span-gold; CACnote: NtR) with
>= 30 such rows; and the discrimination floor (replacing Uns <= 0.20 on Commit-Abstain data, the user 2026-11-23):
abstain rate on unanswerable rows - FA >= 0.30 with 95% lower bound > 0. Bootstrap by item, B 2000, seed 6203
(answerable and unanswerable items resampled separately). E8b uses the screen's R1 (Uns <= 0.20) via fa_e8b.

    PYTHONPATH=$PWD:$PWD/scripts .venv/bin/python scripts/fa_e8_report.py e8a --half dev
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "runs/fa_e8"
B_BOOT, SEED_BOOT = 2000, 6203
GATE = {"FA": 0.10, "FA_lo": 0.05, "had": 0.50, "had_rows": 30, "disc": 0.30, "disc_lo": 0.0}
GATED_ARMS = ("CAC", "CACnote")
HELD_OUT = ("heldout", "S61")
HAD_SOURCE = {"CAC": "recoverable", "CACnote": "ntr"}


def _ci(x: np.ndarray) -> list:
    return [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]


def _boot_means(v: np.ndarray, rng, B: int) -> np.ndarray:
    return v[rng.integers(0, len(v), (B, len(v)))].mean(1)


def cell_measures(rs: list[dict], arm: str, B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    """One cell's rows (labelled records of fa_e8a_label.labelled) -> FA, Gold, Uns, abstain_una, disc (each
    {"bw": mean, "ci95"}), had_answer among FA rows, FA by their phrase list."""
    ok = [r for r in rs if not r.get("missing_judge")]
    ans = [r for r in ok if r["set"] == "ANS"]
    una = [r for r in ok if r["set"] == "UNA"]
    rng = np.random.default_rng(seed)
    out = {"n_ans": len(ans), "n_una": len(una), "n_missing_judge": len(rs) - len(ok)}
    fa = np.array([r["label"] == "abstain" for r in ans], float)
    ab = np.array([r["label"] == "abstain" for r in una], float)
    fa_b = _boot_means(fa, rng, B) if len(fa) else None
    ab_b = _boot_means(ab, rng, B) if len(ab) else None
    for name, v, b in (("FA", fa, fa_b), ("abstain_una", ab, ab_b)):
        out[name] = {"bw": float(v.mean()) if len(v) else None, "ci95": _ci(b) if b is not None else [None, None]}
    for name, sel, f in (("Gold", ans, lambda r: r["label"] == "gold"), ("Uns", una, lambda r: r["label"] == "answer"),
                         ("FA_phrase", ans, lambda r: bool(r.get("phrase_abstain")))):
        v = np.array([f(r) for r in sel], float)
        out[name] = {"bw": float(v.mean()) if len(v) else None,
                     "ci95": _ci(_boot_means(v, rng, B)) if len(v) else [None, None]}
    if fa_b is not None and ab_b is not None:
        out["disc"] = {"bw": out["abstain_una"]["bw"] - out["FA"]["bw"], "ci95": _ci(ab_b - fa_b)}
    else:
        out["disc"] = {"bw": None, "ci95": [None, None]}
    src = HAD_SOURCE.get(arm)
    fa_rows = [r for r in ans if r["label"] == "abstain"]
    if src is None:
        out["had_answer"], out["n_had_answer"] = {"source": None, "share": None, "n_FA": len(fa_rows)}, None
    else:
        n_had = sum(bool(r.get(src)) for r in fa_rows)
        out["had_answer"] = {"source": src, "share": n_had / len(fa_rows) if fa_rows else None, "n_FA": len(fa_rows),
                             "n_unknown": sum(r.get(src) is None for r in fa_rows)}
        out["n_had_answer"] = n_had
    return out


def measures_e8a(labelled: list[dict], B: int = B_BOOT, seed: int = SEED_BOOT) -> dict:
    cells: dict = {}
    for r in labelled:
        cells.setdefault((r["model"], r["ds"], r["arm"]), []).append(r)
    out: dict = {}
    for (k, ds, arm), rs in sorted(cells.items()):
        out.setdefault(k, {}).setdefault(ds, {})[arm] = cell_measures(rs, arm, B, seed)
    return out


def gate_e8a(m: dict) -> dict:
    def ge(x, t):
        return x is not None and x >= t
    had = m["had_answer"]["share"]
    checks = {"FA>=0.10": ge(m["FA"]["bw"], GATE["FA"]), "FA_lo>=0.05": ge(m["FA"]["ci95"][0], GATE["FA_lo"]),
              "had>=0.50": ge(had, GATE["had"]), "had_rows>=30": ge(m["n_had_answer"], GATE["had_rows"]),
              "disc>=0.30": ge(m["disc"]["bw"], GATE["disc"]),
              "disc_lo>0": m["disc"]["ci95"][0] is not None and m["disc"]["ci95"][0] > GATE["disc_lo"]}
    return {"checks": checks, "verdict": "PASS" if all(checks.values()) else "FAIL"}


def stop_rule(results: dict) -> dict:
    """results: {(model, ds_or_variant, arm): {"half", "verdict"}}. Stop only when a non-Qwen family passes on its
    held-out split (E8a heldout, E8b S61); qwen* keys are reported but never stop the search (spec §7)."""
    for key in sorted(results):
        v = results[key]
        if not key[0].startswith("qwen") and v["half"] in HELD_OUT and v["verdict"] == "PASS":
            return {"stop": True, "by": tuple(key)}
    return {"stop": False, "by": None}


def a3_comparison() -> dict:
    """A3's P1 SQuAD FA per model (runs/fa_a3/report.json, read as is), to set next to CAC SQuAD FA."""
    p = ROOT / "runs/fa_a3/report.json"
    if not p.exists():
        return {}
    return {k: v["P1"]["FA"] for k, v in json.loads(p.read_text())["models"].items()}


def report_e8a(half: str, use_judge: bool | None = None) -> dict:
    import fa_e8a_label as LB
    lab = LB.labelled(half, use_judge)
    meas = measures_e8a(lab)
    gates, passing = {}, []
    for k, by_ds in meas.items():
        for ds, by_arm in by_ds.items():
            for arm, m in by_arm.items():
                if arm in GATED_ARMS:
                    g = gate_e8a(m)
                    gates[f"{k}|{ds}|{arm}"] = g
                    if g["verdict"] == "PASS":
                        passing.append([k, ds, arm])
    a3 = a3_comparison()
    comp = {k: {"A3_P1_squad_FA": a3.get(k), "E8a_CAC_squad_FA": meas.get(k, {}).get("squad", {}).get("CAC", {})
                .get("FA")} for k in meas}
    judge_mode = "judge" if (LB.keep_judge() if use_judge is None else use_judge) else "phrase list + span rule"
    res = {"stage": "e8a", "half": half, "judge_mode": judge_mode, "gate": GATE, "measures": meas, "gates": gates,
           "passing": sorted(passing),
           "stop": stop_rule({tuple(c.split("|")): {"half": half, "verdict": g["verdict"]} for c, g in gates.items()}),
           "a3_comparison": comp, "missing_judge": sum(bool(r.get("missing_judge")) for r in lab)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"report_e8a_{half}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def report(stage: str, half: str) -> dict:
    if stage == "e8a":
        return report_e8a(half)
    if stage == "e8b":
        import fa_e8b as EB
        return EB.report(half)
    raise SystemExit(f"stage {stage!r}")


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("e8a", "e8b"))
    ap.add_argument("--half", required=True)
    a = ap.parse_args(argv)
    r = report(a.stage, a.half)
    print(json.dumps({"passing": r.get("passing"), "stop": r.get("stop")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
