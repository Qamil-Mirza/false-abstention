# E13 spend drafts (Modal; estimates from Modal's published per-second rates, the dashboard is the source of truth)

| Date (PT) | Run | GPU | Billed s (approx.) | Rate $/s (GPU + 4 cores + 48 GiB) | Est. $ | Approval |
|---|---|---|---|---|---|---|
| 2026-12-03 | stub part 1 (model tests + device; stub cut by the env ';' bug) | L40S | ~100 | 0.000712 | ~0.07 | user "Go E13 stub: cap $1.77" |
| 2026-12-03 | stub part 2 (stub only) | L40S | ~160 | 0.000712 | ~0.11 | same |
| 2026-12-03 | stub (model tests + device + stub) | A100-40GB | ~260 | 0.000767 | ~0.20 | same |
| 2026-12-03 | image builds (CPU) | - | ~95 | - | <0.01 | same |
| 2026-12-03 | W run (model tests + device + base + 120 arms + readout) | L40S | ~4100 | 0.000712 | ~2.92 | user "Go E13 W: cap $3.63" |
| 2026-12-03 | seed 63 (model tests + gen63 + prep + run) | L40S | ~1170 | 0.000712 | ~0.83 | user "Go E13 S63: cap $1.28" |
| | **Total E13** | | | | **~4.14** | of $20 |
