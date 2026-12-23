"""The original note-then-answer instruction and the parser for its answer line."""

from __future__ import annotations

REASONING_INSTRUCTIONS = (
    "Each memory line shows who said it and when. First write a brief note of at most 80 words: name the "
    "facts that bear on the question in a few words each (do not copy whole lines), then do any counting, "
    "adding or date arithmetic. Give dates as absolute dates (for example 7 May 2023), never relative ones "
    "such as 'yesterday' or 'last year'. If the question asks for advice or a suggestion, answer with a "
    "brief suggestion that uses what the memory says about the user. Reply unknown only if the memory has "
    "nothing at all on the topic. End with one line of the form 'Answer: <short phrase>'."
)


def final_answer(output: str) -> str | None:
    """The text after the last 'Answer:' marker, or None when there is no marker."""
    marker = output.lower().rfind("answer:")
    if marker < 0:
        return None
    rest = output[marker + len("answer:"):].strip()
    return rest.splitlines()[0].strip() if rest else ""
