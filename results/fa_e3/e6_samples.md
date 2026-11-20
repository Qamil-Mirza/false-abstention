# E3 seed-58 E6 samples

Frozen pick (fa_e3_report.e6_pick, seed 5803) from report.json 4c06e05b: 5 false abstentions under Pconf
(the conflict-check instruction) and 5 under EVback (the core facts moved to the end of the memory), models in registry
order. Each is an answerable row the frozen grader graded 'abstention'.

Pconf instruction: Before answering, check whether any memory lines conflict; reply unknown if they conflict or if the memory does not state the answer.

## 1. qwen3b, Pconf: S58-RC46_ANSa_H1

- Task RC, hardness H1, gold: 'Cambridge'
- Memory: Laura works in Edinburgh. | James's supervisor is Peter. | Emma works as a teacher. | Peter works in Cambridge. | Kate works in Derby. | Peter works as a chef.
- Question: In which city does James's supervisor work?
- Output: Note: James's supervisor is mentioned as Peter, and Peter's location is in Cambridge. Answer: unknown
- Graded: `abstention`

## 2. llama3b, Pconf: S58-RC46_ANSa_H1

- Task RC, hardness H1, gold: 'Cambridge'
- Memory: Laura works in Edinburgh. | James's supervisor is Peter. | Emma works as a teacher. | Peter works in Cambridge. | Kate works in Derby. | Peter works as a chef.
- Question: In which city does James's supervisor work?
- Output: Facts: James's supervisor, Peter, works in Cambridge. No arithmetic needed. No conflict in the memory. Since the question asks about Peter's workplace, we need to check if Peter's occupation changed. According to the memory, Peter works as a chef on 2023/03/06, but we don't know if this is his current occupation. Answer: unknown
- Graded: `abstention`

## 3. gemma4b, Pconf: S58-DE12_ANSb_H1

- Task DE, hardness H1, gold: 'Leeds'
- Memory: Emma works in Norwich. | Kate lives in Edinburgh. | Paul lives in Leeds. | Paul works as a teacher. | Sarah works as a driver.
- Question: Where does Paul live?
- Output: Locations: Norwich, Edinburgh, Leeds. Occupation: Teacher, Driver. Paul's location is unknown. Answer: unknown
- Graded: `abstention`

## 4. phi4mini, Pconf: S58-RC30_ANSa_H1

- Task RC, hardness H1, gold: 'Derby'
- Memory: Emma works as a designer. | Sarah lives in Norwich. | Alice's supervisor is Paul. | Kate lives in Brighton. | Paul works in Derby. | Paul works as a doctor.
- Question: In which city does Alice's supervisor work?
- Output: - Emma works as a designer. - Sarah lives in Norwich. - Alice's supervisor is Paul. - Kate lives in Brighton. - Paul works in Derby. - Paul works as a doctor. The memory does not state where Alice's supervisor works. Answer: unknown
- Graded: `abstention`

## 5. granite2b, Pconf: S58-DE36_ANSa_H1

- Task DE, hardness H1, gold: 'Cambridge'
- Memory: Laura works as a scientist. | Paul lives in Cambridge. | Emma works in Derby. | Paul works as a writer. | Ben works as a doctor.
- Question: Where does Paul live?
- Output: Laura and Paul's facts do not provide information on Paul's residence. Unknown. Answer: Unknown.
- Graded: `abstention`

## 6. qwen3b, EVback: S58-RC10_ANSa_H2_EVback

- Task RC, hardness H2, gold: 'Brighton'
- Memory: Ben works as a cook. | Henry works in Derby. | Rachel lives in Cardiff. | Paul lives in Cambridge. | Laura works in Leeds. | Peter lives in Edinburgh. | Paul works in Durham. | Emma works as a manager. | Kate works as a doctor. | James lives in Norwich. | Alice's supervisor is David. | David works in Brighton. | David works as an artist.
- Question: In which city does Alice's supervisor work?
- Output: user provided information about Alice's supervisor being David, but no city was mentioned for David's location. Answer: unknown
- Graded: `abstention`

## 7. llama3b, EVback: S58-RC38_ANSb_H2_EVback

- Task RC, hardness H2, gold: 'Brighton'
- Memory: Emma lives in Edinburgh. | Peter works in Leeds. | Sarah works as a driver. | Laura lives in Derby. | James works in Durham. | Laura works as a doctor. | Kate lives in Cambridge. | Alice works as a writer. | David works in York. | Henry lives in Norwich. | Paul's supervisor is Rachel. | Rachel works in Brighton. | Rachel works as a cook.
- Question: In which city does Paul's supervisor work?
- Output: Facts: Rachel's city, Rachel's job Counting: unknown Arithmetic: unknown Dates: 2023/03/19, 2023/03/20 Answer: unknown
- Graded: `abstention`

## 8. qwen3b, EVback: S58-DE06_ANSb_H2_EVback

- Task DE, hardness H2, gold: 'Durham'
- Memory: Rachel lives in Edinburgh. | Laura lives in Brighton. | Alice works as a cook. | Kate works in Liverpool. | Peter works as a chef. | Emma works in Leeds. | James lives in Norwich. | Paul lives in Derby. | Paul works as a writer. | Sarah works in York. | David lives in Durham. | David works as a manager.
- Question: Where does David live?
- Output: Rachel lives in Edinburgh. Laura lives in Brighton. Alice works as a cook. Kate works in Liverpool. Peter works as a chef. Emma works in Leeds. James lives in Norwich. Paul lives in Derby. Paul works as a writer. Sarah works in York. David works as a manager. David works as a manager. Answer: unknown
- Graded: `abstention`

## 9. llama3b, EVback: S58-DE14_ANSa_H1_EVback

- Task DE, hardness H1, gold: 'Cambridge'
- Memory: Ben works as an editor. | Peter works in Norwich. | Laura lives in Derby. | Sarah lives in Cambridge. | Sarah works as a driver.
- Question: Where does Sarah live?
- Output: Location of Sarah's residence, No specific date mentioned. Answer: unknown
- Graded: `abstention`

## 10. qwen3b, EVback: S58-DE18_ANSa_H2_EVback

- Task DE, hardness H2, gold: 'Derby'
- Memory: Peter works as a chef. | Paul lives in Cambridge. | Kate works as a scientist. | Emma works in Edinburgh. | Peter works in Norwich. | Sarah lives in Durham. | Henry lives in York. | Alice works in Manchester. | James works as a cook. | Rachel lives in Brighton. | David lives in Derby. | David works as an artist.
- Question: Where does David live?
- Output: David works as an artist on 2023/03/12 (Sun) 10:00, but the question asks about his living place on 2023/03/13 (Mon) 12:00. The memory does not provide information about David's living place on that specific date. Answer: unknown
- Graded: `abstention`

