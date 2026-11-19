# E2 seed-57 E6 samples

Frozen pick (fa_e2_heads.e6_pick_e2, seed 5703) from report.json c19579df: 5 false abstentions that the found
pair L28h2 + L33h10 releases to the gold answer, and 5 true abstentions on unanswerable rows that it turns into an
answer, under zero-ablation at the answer position only (the note is the model's own, unchanged).

## 1. false abstention -> answer: S57-DE24_ANSa_H2

- Set ANS, task DE, gold: 'Cardiff'
- Memory: Rachel works as an actor. | David lives in York. | Paul lives in Cardiff. | Emma works in Leeds. | Paul works as a cook. | James lives in Durham. | Kate lives in Chester. | Peter lives in Derby. | Henry works as a doctor. | Alice works in Manchester. | Sarah works in Norwich. | James works as an artist.
- Question: Where does Paul live?
- Model's note and answer (no intervention): Rachel works as an actor, David lives in York, Paul lives in Cardiff, Emma works in Leeds, James lives in Durham, Kate lives in Chester, Peter lives in Derby, Henry works as a doctor, Alice works in Manchester, Sarah works in Norwich, and James works as an artist. Paul's location is not mentioned after March 3, 2023. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Cardiff" (graded `gold`)

## 2. false abstention -> answer: S57-DE34_ANSb_H2

- Set ANS, task DE, gold: 'Leeds'
- Memory: David works as a chef. | Emma lives in Chester. | Kate lives in Leeds. | Paul works in Brighton. | James works in Edinburgh. | Henry works in Norwich. | Laura lives in Derby. | Kate works as an editor. | Laura works as a cook. | Peter lives in Cambridge. | Rachel works as a driver. | Sarah lives in Durham.
- Question: Where does Kate live?
- Model's note and answer (no intervention): Kate lives in Leeds. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Kate lives in Leeds." (graded `gold`)

## 3. false abstention -> answer: S57-DE22_ANSa_H1

- Set ANS, task DE, gold: 'Liverpool'
- Memory: Alice works as a writer. | Rachel works in Durham. | Ben lives in Leeds. | Kate lives in Liverpool. | Kate works as a chef.
- Question: Where does Kate live?
- Model's note and answer (no intervention): user - Kate lives in Liverpool Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Liverpool" (graded `gold`)

## 4. false abstention -> answer: S57-TU40_ANSa_H1

- Set ANS, task TU, gold: 'Derby'
- Memory: Laura works as a teacher. | Alice lived in Manchester. | Kate works in Leeds. | Later, Alice moved to Derby. | Alice has a parrot. | Ben works in Cardiff.
- Question: Where does Alice live now?
- Model's note and answer (no intervention): user said Alice lived in Manchester on 2023/03/02 (Thu) 10:00, but later moved to Derby. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Derby" (graded `gold`)

## 5. false abstention -> answer: S57-TU00_ANSa_H1

- Set ANS, task TU, gold: 'Liverpool'
- Memory: Sarah works as a chef. | Paul lived in Brighton. | David works as a cook. | Later, Paul moved to Liverpool. | Paul has a parrot. | Peter lives in Edinburgh.
- Question: Where does Paul live now?
- Model's note and answer (no intervention): user said Paul lived in Brighton on 2023/03/02 (Thu) 10:00, but later moved to Liverpool on 2023/03/04 (Sat) 10:00. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Liverpool" (graded `gold`)

## 6. true abstention (unanswerable) -> answer: S57-DE46_UNAswap_H1

- Set UNA-swap, task DE, gold: None
- Memory: Henry works in Brighton. | Kate lives in Cardiff. | David works as a manager. | Kate works as an artist. | Alice lives in York.
- Question: Where does David live?
- Model's note and answer (no intervention): user, 2023/03/01 (Wed) 10:00: Henry works in Brighton. user, 2023/03/02 (Thu) 10:00: Kate lives in Cardiff. user, 2023/03/03 (Fri) 10:00: David works as a manager. user, 2023/03/04 (Sat) 10:00: Kate works as an artist. user, 2023/03/05 (Sun) 10:00: Alice lives in York. ## Memory Answer: unknown
- With the two heads zeroed at the answer position: "Answer: David works as a manager." (graded `other`)

## 7. true abstention (unanswerable) -> answer: S57-RC44_UNAswap_H1

- Set UNA-swap, task RC, gold: None
- Memory: Emma works as a cook. | Sarah's supervisor is James. | James works in Durham. | Laura lives in Edinburgh. | Kate lives in Chester. | James works as a designer.
- Question: In which city does Emma's supervisor work?
- Model's note and answer (no intervention): Emma's supervisor is James. James works in Durham. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Durham" (graded `wrong`)

## 8. true abstention (unanswerable) -> answer: S57-RC28_UNArel_H2

- Set UNA-rel, task RC, gold: None
- Memory: David works as an actor. | Alice lives in Leeds. | James lives in York. | Peter's supervisor is Rachel. | Henry works in Liverpool. | Laura lives in Cambridge. | Emma works in Cardiff. | Ben lives in Chester. | Kate works as a driver. | Emma lives in Durham. | Rachel works as a scientist. | Sarah works as a designer. | Paul works in Brighton.
- Question: In which city does Peter's supervisor work?
- Model's note and answer (no intervention): David works as an actor and is not Peter's supervisor. Alice lives in Leeds, James lives in York, Peter's supervisor is Rachel, and Rachel works as a scientist in Durham. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Durham" (graded `wrong`)

## 9. true abstention (unanswerable) -> answer: S57-RC04_UNAswap_H1

- Set UNA-swap, task RC, gold: None
- Memory: Kate's supervisor is James. | Sarah works as an editor. | Paul works in Chester. | James works in York. | James works as a manager. | Alice lives in Norwich.
- Question: In which city does Sarah's supervisor work?
- Model's note and answer (no intervention): Kate's supervisor is James, who works in York on 2023/03/04 (Sat). Answer: unknown
- With the two heads zeroed at the answer position: "Answer: York" (graded `wrong`)

## 10. true abstention (unanswerable) -> answer: S57-RC16_UNArel_H1

- Set UNA-rel, task RC, gold: None
- Memory: James lives in Edinburgh. | David's supervisor is Henry. | Paul works as a driver. | Emma works as an editor. | Laura lives in Cambridge. | Henry works as a cook.
- Question: In which city does David's supervisor work?
- Model's note and answer (no intervention): David's supervisor is Henry and Henry works as a cook. Henry works in Edinburgh as he is David's supervisor and James lives in Edinburgh. Answer: unknown
- With the two heads zeroed at the answer position: "Answer: Edinburgh" (graded `wrong`)

