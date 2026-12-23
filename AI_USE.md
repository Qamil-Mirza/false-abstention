# AI use disclosure

**My contributions**
- Set the research direction and the key research questions.
- Designed and planned the experiments that answer them, including reviewing the experiment designs Claude suggested.
- Hand-labelled model outputs to check the automatic grader.
- Analyzed the data and interpreted the results.
- Read the 20 most relevant prior papers, chosen from a larger literature scan Claude ran.
- Wrote all of the text in the workshop paper.

**What AI tools did** (Claude Code with Claude Opus 5.5, unless noted)
- Wrote the experiment code and tests.
- Suggested experiments, which I reviewed before any of them ran.
- Wrote the code that generates the synthetic city task (names, cities and facts drawn from fixed lists by a seeded
  random generator; no language model writes task text).
- Rented and ran GPUs for the experiments.
- Graded free-form answers as an LLM judge (Claude Sonnet 5.5), checked against my hand labels.
- Proposed the weight edit to Qwen 2.5 3B that the paper evaluates; the evaluation design and analysis are mine.
- Reviewed plans, code and results for errors before any result was recorded (a second Claude Code instance).
- Ran the literature scan from which I chose the papers to read.
