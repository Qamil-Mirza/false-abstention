# SPEND drafts (gmail pods, E10 and E11): not in selfdoubt/SPEND.md, which has been frozen since 141a1dc

Drafted 2026-12-01 14:20 PT. Where the live FA ledger goes is the user's call (the Advisor will raise it).

| exp | account | window (PT) | what | pod | approval | lifetime | cost | balance |
|---|---|---|---|---|---|---|---|---|
| E10 | gmail | 2026-11-26 14:01:54–14:57:34 | Llama 3.2 3B second-family gate (freeze 523a96c1, fresh seed 64): W 4 arms + S64 6 arms, all rc 0; plan scripts/fa_e10_plan.env | xlsh1zekwqxwhw (A40, $0.59/h) | the user's "Go" (reply to the $0.69 quote), 2026-11-26; HARD_S 4,200 s = $0.69 max | 3,340 s | ≈ $0.547 (3,340 s × $0.59/h) | $2.0637 before launch |
| E11 | gmail | 2026-12-01 13:52:46–14:15:43 | Llama 3.2 3B note trigger, P1-NOTE (freeze 60e23ff1, fresh seed 65): W 5 arms + S65 6 arms, all rc 0; plan scripts/fa_e11_plan.env | 7uma9wcl1qm6uf (A40, $0.59/h) | the user's "Go E11: pod cap $0.54", 2026-12-01; HARD_S 3,300 s = $0.54 max | 1,377 s | ≈ $0.226 (1,377 s × $0.59/h) | $1.5093 before launch; ≈ $1.28 after |

Not listed here (all earlier gmail pods since the freeze): E9 held-out (eczdtyitqtdque, 5,853 s, ≈ $0.96),
E9 A5 (p7wnlp3ei1r3k1, 1,675 s, ≈ $0.27), E9 heldout2 (4fom6wcql6eg7i, 4,729 s, ≈ $0.78),
E9 A6 (ggoaz20rgl0dzt, 1,483 s, ≈ $0.24), E9 A7 (j03560ccshqriw, 591 s, ≈ $0.10). Lifetimes are from each
runs/*/pod_launch/wait.log.
