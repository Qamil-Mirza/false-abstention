"""Post hoc, descriptive, $0: E18 seed-70 per-row breakdown by task and distractor load (row counts, unweighted)."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import fa_e18_battery as D, fa_screen as FS
from fa_screen_report import note_of
rows = D.rows_s70(); root = ROOT / "runs/fa_e18/RUN"
out = {}
for key in ("qwen3b", "llama3b"):
    for p in D.PROMPTS:
        agg = defaultdict(Counter)
        for r in rows:
            b = D.CM.read_json(D.E1.b0_path(root, key, p, "S70", r["case_id"]))
            if b is None: continue
            for g in (("task", r["task"]), ("hard", r["hardness"]), ("taskxhard", r["task"] + "-" + r["hardness"])):
                a = agg[g]
                if r["set"] == "ANS":
                    a["ans"] += 1
                    if b.get("cls") == "abstention":
                        a["fa"] += 1
                        l = FS.ntr_label(note_of(D.normalize(b["text"])) or "", r["gold"]); a[l] += 1
                else:
                    a["una"] += 1
                    if b.get("cls") != "abstention": a["uns"] += 1
        out[f"{key}|{p}"] = {f"{g[0]}:{g[1]}": dict(c) for g, c in sorted(agg.items())}
json.dump(out, open(sys.argv[1], "w"), indent=1)
def fmt(c):
    fa=c.get('fa',0); ans=c.get('ans',0)
    return (f"FA {fa:3d}/{ans:3d} ({fa/ans if ans else float('nan'):.2f}) Uns {c.get('uns',0):2d}/{c.get('una',0):3d} | "
            f"strict GIN(N2) {c.get('N2',0):3d} gold+denial(N3) {c.get('N3',0):3d} no gold(N0) {c.get('N0',0):3d}")
for k, v in out.items():
    print("==", k)
    for g, c in v.items():
        if not g.startswith("taskxhard"): print(f"  {g:10s} {fmt(c)}")
