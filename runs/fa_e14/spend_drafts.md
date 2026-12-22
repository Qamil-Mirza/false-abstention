# E14 spend drafts (Modal; estimates from published per-second rates, the dashboard is the source of truth)

| Date (PT) | Run | Billed s (approx.) | Rate $/s | Est. $ | Approval |
|---|---|---|---|---|---|
| 2026-12-03 | weights fetch (CPU 2 cores, 4 GiB) | ~600 | 0.000035 | ~0.02 | user "Go E14 stub: cap $1.30" |
| 2026-12-03 | stub attempt 1 (failed: transformers 5.x) | ~100 | 0.000676 | ~0.07 | same |
| 2026-12-03 | stub attempt 2 | ~480 | 0.000676 | ~0.32 | same |
| 2026-12-03 | image builds (CPU) | - | - | ~0.02 | same |
| 2026-12-03 | re-stub L attempt 1 (stopped at load: 300 s margin > 400 s cap room) | ~135 | 0.000676 | ~0.09 | user "Go E14 re-stub: cap $0.27" |
| 2026-12-03 | re-stub L attempt 2 | ~135 | 0.000676 | ~0.09 | same |
| 2026-12-03 | W run (750 rows x 8 model-arms) | ~650 | 0.000676 | ~0.44 | user "Go E14 W: cap $1.69" |
| 2026-12-03 | W N400 (750 rows, Qwen 2.5 only) | ~150 | 0.000676 | ~0.10 | user "Go E14 N400: cap $0.20" |
| | **Total so far (Modal)** | | | **~1.15** | |

## Anthropic (E5's frozen judge; measured usage, logged in runs/fa_e5/anthropic_spend.json)

| Date (PT) | Batch | Requests | $ | Approval |
|---|---|---|---|---|
| 2026-12-03 | judge stub STUB (Qwen 2.5) | 60 | 0.0623 | user "Go E14 judge stub: cap $0.30" |
| 2026-12-03 | judge stub STUB_L (Qwen 2.5) | 100 | 0.1051 | same |
| 2026-12-03 | judge W (6 Qwen 2.5 arms x 750) | 4500 | 4.807 | user "Go E14 judge W: cap $7.00" |
| | **Total (Anthropic)** | | **4.974** | |
