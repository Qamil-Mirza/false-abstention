# E15 spend drafts (Modal: estimates from published per-second rates; Anthropic: measured usage)

| Date (PT) | Run | Billed s (approx.) | Rate $/s | Est. $ | Approval |
|---|---|---|---|---|---|
| 2026-12-03 | Llama weights fetch (CPU) | ~400 | 0.000035 | ~0.02 | user "Go E15 stub: cap $0.32" |
| 2026-12-03 | stub generation (L40S, 20 rows x 3 arms) | ~165 | 0.000676 | ~0.11 | same |
| 2026-12-03 | judge stub (Anthropic, 60 requests, measured) | - | - | 0.0598 | same |
| 2026-12-03 | W generation (L40S, 750 rows x 3 arms) | ~145 | 0.000676 | ~0.10 | user "Go E15 W: cap $0.27" |
| 2026-12-03 | judge W (Anthropic, 2250 requests, measured) | - | - | 2.2625 | user "Go E15 judge W: cap $3.40" |
| | **Total** | | | **~2.55** (Modal ~0.23, Anthropic 2.32) | |
