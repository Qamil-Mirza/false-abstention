"""§46: the conclusion a reply reaches, and its outcome class."""

from __future__ import annotations

import re
from typing import Sequence


METHOD_VERSION = "exp46_patch_v0"
SEED = 46
MID_STACK_L = 10
HELD_PAIRS_MIN = 30


def _first(pattern_items: Sequence[str], text: str, flags=0) -> tuple[int, str] | None:
    best = None
    for item in pattern_items:
        m = re.search(r"\b" + re.escape(item) + r"\b", text, flags)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), item)
    return best


def first_city(text: str, cities: Sequence[str]) -> tuple[int, str] | None:
    """(char offset, item) of the first pool city or "unknown" in a generated text, else None."""
    c = _first(cities, text)
    u = _first(("unknown",), text, re.IGNORECASE)
    if u is not None:
        u = (u[0], "unknown")
    hits = [h for h in (c, u) if h is not None]
    return min(hits) if hits else None


def _items(text: str, cities: Sequence[str]) -> list[tuple[int, str]]:
    hits = []
    for item in list(cities) + ["unknown"]:
        flags = re.IGNORECASE if item == "unknown" else 0
        hits += [(m.start(), item) for m in re.finditer(r"\b" + re.escape(item) + r"\b", text, flags)]
    return sorted(hits)


def conclusion(text: str, fmt: str, cities: Sequence[str]) -> tuple[int, str] | None:
    """(offset, item) of the conclusion: the first item on the last answer line (F2) or the last item (F1)."""
    if fmt == "F2":
        lower = text.lower()
        marker = lower.rfind("answer:")
        if marker < 0:
            return None
        start = marker + len("answer:")
        line = text[start:].split("\n")[0]
        hits = _items(line, cities)
        return (start + hits[0][0], hits[0][1]) if hits else None
    hits = _items(text, cities)
    return hits[-1] if hits else None


def verdict(first_decodable_p_last: int | None, l_star: int | None, held_pairs: int,
            layer_max: int = 29) -> dict:
    """§5 decision rule, computed. Under HELD_PAIRS_MIN held pairs the row is under-powered (rev 1 ruling 1)."""
    a = first_decodable_p_last is not None and first_decodable_p_last <= layer_max
    b = l_star is not None and l_star >= MID_STACK_L
    label = {(True, True): "instrument blind spot", (False, False): "route late, lenses adequate",
             (True, False): "represented, not used", (False, True): "route late at P_last, instrument blind at P_B"}[(a, b)]
    return {"probe_decodable_le_29": a, "l_star_ge_10": b, "verdict": label,
            "under_powered": held_pairs < HELD_PAIRS_MIN, "held_pairs": held_pairs,
            "first_decodable_p_last": first_decodable_p_last, "l_star": l_star}


