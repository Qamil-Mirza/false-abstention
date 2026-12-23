"""§45: pinned tokens and rank correlation for the controlled tasks."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from analysis.prompt_gradients import _ids

DETERMINERS = ("the", "a", "an")
FORMS = ("sp", "bare")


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
