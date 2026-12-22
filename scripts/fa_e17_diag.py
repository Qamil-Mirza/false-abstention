#!/usr/bin/env python
"""E17 descriptive bootstrap diagnostics (not part of the verdict): why draws fail (Rel* above or below the curve), the
share of valid draws with dUns <, =, > 0, and how many bases differ in Uns between A-target and b = -8 / -10.
    .venv/bin/python scripts/fa_e17_diag.py > runs/fa_e17/bootstrap_diagnostics.txt
"""
import sys, json, numpy as np
sys.path[:0] = [".", "scripts"]
import fa_e17_bias_sweep as D
from pathlib import Path
root = Path("runs/fa_e17/RUN").resolve()
ctx = D.context(D.ARCH)
bs = list(D.GRID)
pb = {b: D.per_base_of({c: g for c, g in D.E53.graded_for(root, ctx["all_rows"], D.b1_arm(b)).items() if g}, ctx) for b in bs}
tg = D.per_base_of(D.E53.graded_for(root, ctx["all_rows"], D.A_TARGET), ctx)
bases = ctx["bases"]
mats = D.boot_index(bases, D.B_BOOT, D.SEED)
vals = {b: {k: D.boot_means(pb[b][k], bases, mats) for k in ("Rel", "Uns", "U1")} for b in bs}
tv = {k: D.boot_means(tg[k], bases, mats) for k in ("Rel", "Uns", "U1")}
dU, dU1, why = [], [], {"above_curve": 0, "below_curve": 0, "other": 0}
for d in range(D.B_BOOT):
    pts = [{"b": b, **{k: float(vals[b][k][d]) for k in vals[b]}} for b in bs]
    x = float(tv["Rel"][d])
    u = D.interp_first(pts, x, "Uns"); u1 = D.interp_first(pts, x, "U1")
    if u is None or u1 is None:
        rels = [p["Rel"] for p in pts]
        why["above_curve" if x > max(rels) else "below_curve" if x < min(rels) else "other"] += 1
        continue
    dU.append(tv["Uns"][d] - u); dU1.append(tv["U1"][d] - u1)
dU, dU1 = np.array(dU), np.array(dU1)
print(json.dumps({"n_valid": len(dU), "fail_reasons": why,
  "dUns": {"share_lt0": float(np.mean(dU < -1e-12)), "share_eq0": float(np.mean(np.abs(dU) <= 1e-12)), "share_gt0": float(np.mean(dU > 1e-12)),
           "p2.5": float(np.percentile(dU, 2.5)), "p97.5": float(np.percentile(dU, 97.5))},
  "dU1": {"share_lt0": float(np.mean(dU1 < 0)), "share_gt0": float(np.mean(dU1 > 0))}}, indent=1))
# per-base UNA differences A-target vs b=-8, -10
for b in (-8.0, -10.0):
    diff = {k: tg["Uns"][k] - pb[b]["Uns"][k] for k in tg["Uns"] if k in pb[b]["Uns"] and abs(tg["Uns"][k] - pb[b]["Uns"][k]) > 0}
    print(b, "bases where Uns differs from A-target:", len(diff), "of", len(tg["Uns"]))
