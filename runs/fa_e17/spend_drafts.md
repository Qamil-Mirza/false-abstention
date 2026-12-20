# E17 spend (Modal, cap $5 per the plan; times PT)

| Step | Approval | Modal app | Billed |
|---|---|---|---|
| Stub launch 1 (failed at container start: driver imported in the container) | Go E17 stub: cap $0.68 | ap-NPovBUBHBMSitxZY0AjKYN | $0.00 |
| Stub a (A-target 320/450 rows, stopped on purpose; 117.5 s) | same | ap-2f5mrFmOTEXwYkQN9SMkW6 | $0.0855 |
| Stub b (new container, resumed 130 rows; 64 s) | same | ap-DAngDEMaEDdHSuGDh8hJJt | $0.0299 |
| Stub total | | | $0.115 of $0.68 |
| Full run (A-target + 10 bias points, no extension; 816 s) | Go E17 run: cap $1.71 | ap-6M3o1JRlCG6Kf0i8AoxIbB | $0.587 |
| E17 total | | | $0.702 of the plan's $5 |

Billed figures from `modal billing report --for today -r h` on 2026-12-20 (may still settle by a cent).
