# E16 spend drafts (Modal: estimates from published per-second rates; Anthropic: measured usage)

| Date (PT) | Run | Billed s (approx.) | Rate $/s | Est. $ | Approval |
|---|---|---|---|---|---|
| 2026-12-03 | S67 generation (L40S, canary 50 + 691 rows x 3 arms) | ~175 | 0.000676 | ~0.12 | user "Go E16 S67: cap $0.27" |
| 2026-12-03 | judge S67 (Anthropic, 2073 requests, measured) | - | - | 2.1895 | user "Go E16 judge: cap $3.20" |
| | **Subtotal rev 1 (sealed)** | | | **~2.31** (Modal ~0.12, Anthropic 2.19) | |
| 2026-12-04 | rev 2 fp32 stub job A (L40S) | ~85 | 0.000712 | ~0.06 | user "Go E16 fp32 stub: cap $0.68" |
| 2026-12-04 | rev 2 fp32 stub job B (L40S) | ~90 | 0.000712 | ~0.06 | same |
| 2026-12-04 | rev 2 S67 fp32 generation (L40S, canary + 691 x 3) | ~1100 | 0.000712 | ~0.78 | user "Go E16 S67 fp32: cap $1.71" |
| 2026-12-04 | rev 2 judge S67 fp32 (Anthropic, 2073 requests, measured) | - | - | 2.1857 | user "Go E16 fp32 judge: cap $3.20" |
| | **Total E16** | | | **~5.40** (Modal ~1.02, Anthropic 4.38) | |
