#!/usr/bin/env python
"""Export the paper's summary JSONs as CSV tables, one per experiment.

Each row's `source` is `<summary path>#<JSON pointer>`. Series over 50 values, strings and SKIP sections are left out.

    .venv/bin/python scripts/export_tables.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

SUMMARIES = {
    "e1": "results/fa_e1/report.json",
    "e2": "results/fa_e2/report.json",
    "e3": "results/fa_e3/report.json",
    "e5": "runs/fa_e5/report.json",
    "e7": "runs/fa_e7/report.json",
    "e8a": "runs/fa_e8/report_e8a_dev.json",
    "e8b": "runs/fa_e8/report_e8b_W.json",
    "e9_devA": "runs/fa_e9/report_devA.json",
    "e9_devB": "runs/fa_e9/report_devB.json",
    "e9_confirm": "runs/fa_e9/report_confirm.json",
    "e9_stage2": "runs/fa_e9/report_stage2.json",
    "e9_a5": "runs/fa_e9_a5/pod/report.json",
    "e9_a6": "runs/fa_e9_a6/pod/report.json",
    "e9_a7": "runs/fa_e9_a7/pod/report.json",
    "e10": "runs/fa_e10/report.json",
    "e11": "runs/fa_e11/report.json",
    "e12": "runs/fa_e12/S66/report.json",
    "e13": "runs/fa_e13/S63/report.json",
    "e13_W": "runs/fa_e13/W/report.json",
    "e14": "runs/fa_e14/W/report.json",
    "e15": "runs/fa_e15/W/report.json",
    "e16": "runs/fa_e16/S67_fp32/report.json",
    "e17": "runs/fa_e17/report.json",
    "e18": "runs/fa_e18/report.json",
    "e19": "runs/fa_e19/report.json",
    "e20": "runs/fa_e20/report.json",
    "a1": "runs/fa_a1/a1.json",
    "a2": "runs/fa_a24/pod/a2/a2.json",
    "a3": "runs/fa_a3/report.json",
    "a4": "runs/fa_a24/pod/a4/a4.json",
    "edit51": "runs/exp51/gpu_podHT/h_report.json",
    "edit53": "runs/exp53/gpu_pod/runs/exp53/pod/report.json",
}
SKIP = {"e6", "notes", "definitions", "freeze_sha256", "plan", "data", "evidence", "rule", "limits", "case_ids"}
EST = ("bw", "est", "rate", "share")
MAX_LIST = 50
PROMPTS = {"P0", "P1", "P2", "P1fs", "Pconf", "Pstrict", "W", "S56", "S57", "S58", "S59", "S60"}
MODELS = {"qwen3b", "qwen3b_base", "qwen3b_nosys", "qwen05b", "qwen15b", "qwen7b", "qwen7b_base", "qwen3_17b",
          "qwen3_8b", "llama3b", "llama3b_base", "llama8b", "llama1b", "gemma4b", "gemma1b", "phi4mini", "granite2b",
          "smol3b", "olmo1b", "falcon3b"}
COLS = ("model", "prompt", "arm", "metric", "value", "ci_lo", "ci_hi", "n", "source")


def esc(seg) -> str:
    return str(seg).replace("~", "~0").replace("/", "~1")


def pointer_get(doc, ptr: str):
    x = doc
    for seg in ptr.lstrip("/").split("/") if ptr else []:
        seg = seg.replace("~1", "/").replace("~0", "~")
        x = x[int(seg)] if isinstance(x, list) else x[seg]
    return x


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def rows_of(doc, src: str) -> list[dict]:
    out = []

    def emit(path, metric, value, ptr, ci=None, n=None):
        model = next((p for p in path if p in MODELS), "")
        prompt = next((p for p in path if p in PROMPTS), "")
        arm = "/".join(str(p) for p in path if p not in (model, prompt))
        out.append({"model": model, "prompt": prompt, "arm": arm, "metric": metric, "value": value,
                    "ci_lo": "" if not ci else ci[0], "ci_hi": "" if not ci else ci[1], "n": "" if n is None else n,
                    "source": f"{src}#{ptr}"})

    def walk(x, path, ptr):
        if isinstance(x, dict):
            est = next((k for k in EST if _num(x.get(k))), None)
            ci = x.get("ci95")
            if est is not None and isinstance(ci, list) and len(ci) == 2:
                emit(path[:-1], str(path[-1]) if path else est, x[est], f"{ptr}/{esc(est)}", ci,
                     x.get("n") if _num(x.get("n")) else None)
                return
            for k, v in x.items():
                if k in SKIP:
                    continue
                walk(v, path + [k], f"{ptr}/{esc(k)}")
        elif isinstance(x, list):
            if len(x) > MAX_LIST and all(_num(v) for v in x):
                return                          # long numeric series (curves, draws) stay in the JSON only
            for i, v in enumerate(x):
                walk(v, path + [i], f"{ptr}/{i}")
        elif _num(x) and path:
            emit(path[:-1], str(path[-1]), x, ptr)
    walk(doc, [], "")
    return out


def export_tables(root: Path, out: Path) -> list[Path]:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, rel in SUMMARIES.items():
        p = root / rel
        if not p.exists():
            continue
        rows = rows_of(json.loads(p.read_text()), rel)
        f = out / f"{name}.csv"
        with f.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        written.append(f)
    return written


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    for f in export_tables(root, root / "results/tables"):
        print(f.relative_to(root), sum(1 for _ in f.open()) - 1, "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
