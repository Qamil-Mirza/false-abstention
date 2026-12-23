"""§45: pinned tokens and answer outcomes for the controlled tasks."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np

from memctl.agents.llm import final_answer
from memctl.analysis.jacobian import _ids
from memctl.metrics import contains_answer, is_refusal, score_answer, token_f1

DETERMINERS = ("the", "a", "an")
FORMS = ("sp", "bare")
K = 10
MAX_NEW = 16                 # F1 (rev 1 ruling 2)
ANSWER_MARKER = "answer:"


def strip_determiner(text: str) -> str:
    """Drop one leading determiner word when more words follow ("The Song of Achilles" -> "Song of Achilles")."""
    words = text.strip().split(None, 1)
    if len(words) == 2 and words[0].lower() in DETERMINERS:
        return words[1]
    return text.strip()


def first_content_token(tokenizer, text: str, form: str = "sp") -> tuple[int, str]:
    """(id, text) of the first token of `text` that is not a determiner or whitespace."""
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, not {form!r}")
    body = strip_determiner(text)
    if not body:
        raise ValueError(f"no content in {text!r}")
    ids = _ids(tokenizer, (" " if form == "sp" else "") + body)
    for token in ids:
        piece = tokenizer.decode([token])
        if piece.strip():
            return int(token), piece
    raise ValueError(f"no content token in {text!r}")


def pin_tokens(tokenizer, entities: Sequence[tuple[str, str]], unknown: bool = True,
               fixed: dict[tuple[str, str], int] | None = None, strict: bool = True,
               dropped: list | None = None) -> list[dict]:
    """Pinned ids for each surface in both forms, plus "unknown".

    Two surfaces sharing an id raise ValueError when `strict`; otherwise the later one goes to `dropped`.
    """
    pairs = list(entities) + ([("unknown", "unknown")] if unknown else [])
    by_id: dict[int, dict] = {}
    for role, surface in pairs:
        for form in FORMS:
            if fixed and (surface, form) in fixed:
                token = int(fixed[(surface, form)])
                piece = tokenizer.decode([token])
            else:
                token, piece = first_content_token(tokenizer, surface, form)
            entry = by_id.get(token)
            if entry is None:
                by_id[token] = {"id": token, "text": piece, "surface": surface, "forms": [form], "roles": [role]}
                continue
            if entry["surface"] != surface:
                if not strict:
                    if dropped is not None:
                        dropped.append({"surface": surface, "form": form, "id": token, "kept": entry["surface"]})
                    continue
                raise ValueError(f"pinned token {piece!r} ({token}) is the first content token of both "
                                 f"{entry['surface']!r} and {surface!r}")
            if form not in entry["forms"]:
                entry["forms"].append(form)
            if role not in entry["roles"]:
                entry["roles"].append(role)
    return list(by_id.values())


def answer_text(output: str) -> tuple[str, bool]:
    """(the graded text, whether an `Answer:` marker was present)."""
    parsed = final_answer(output or "")
    return (output or "", False) if parsed is None else (parsed, True)


def _hit(answer: str, target: str) -> bool:
    return bool(target) and (contains_answer(answer, target) or token_f1(answer, target) >= 0.5)


def classify(output: str, gold: str, competitors: Sequence[str] = ()) -> dict:
    """The §23 normalised match on one output: {"outcome", "ambiguous", "answer", "answer_marker", "hits"}."""
    answer, marked = answer_text(output)
    gold_hit = bool(score_answer(answer, gold)["correct"]) if answer.strip() else False
    comp_hits = [c for c in competitors if c != gold and _hit(answer, c)]
    refusal = is_refusal(answer)
    if gold_hit and not comp_hits and not refusal:
        outcome = "gold"
    elif comp_hits and not gold_hit and not refusal:
        outcome = "competitor"
    elif refusal and not gold_hit and not comp_hits:
        outcome = "abstain"
    else:
        outcome = "other"
    ambiguous = (gold_hit and bool(comp_hits)) or (refusal and (gold_hit or bool(comp_hits)))
    return {"outcome": outcome, "ambiguous": bool(ambiguous), "answer": answer, "answer_marker": marked,
            "hits": {"gold": gold_hit, "competitors": comp_hits, "refusal": refusal}}


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None, float | None]:
    """(share, lower, upper) Wilson score interval; (None, None, None) for n = 0."""
    if n <= 0:
        return None, None, None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rank correlation with average ranks for ties; None when either side is constant or n < 3."""
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if len(a) != len(b) or len(a) < 3:
        return None
    ra, rb = _average_ranks(a), _average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def answer_line_done(text: str) -> bool:
    """True once the text holds an "Answer:" marker followed by a non-empty answer and the end of that line."""
    marker = text.lower().rfind(ANSWER_MARKER)
    if marker < 0:
        return False
    lines = text[marker + len(ANSWER_MARKER):].split("\n")
    return any(line.strip() for line in lines[:-1])          # a non-empty answer line that has been terminated


