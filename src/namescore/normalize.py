"""Name normalization: raw name columns -> lookup keys for the name tables.

The name tables store names uppercase with no spaces or punctuation
("O'BRIEN" -> OBRIEN, "DE LA ROSA" -> DELAROSA). Each name gets several keys
to try, in order, so compound names still find a match:

- surname: the whole name joined ("DE LA ROSA" -> DELAROSA), then its first
  word that isn't a particle ("GARCIA LOPEZ" -> GARCIA), then its last word.
- first / middle name: its first word ("MARY ANN" -> MARY), then the whole
  name joined (MARYANN). Single letters (initials) are skipped: "J ROBERT"
  looks up ROBERT, and a bare initial gives no key.

Trailing suffixes (JR, SR, II, ...) are dropped from surnames.
"""

from __future__ import annotations

SUFFIXES = ["JR", "SR", "II", "III", "IV", "V", "VI", "2ND", "3RD"]
PARTICLES = ["DE", "DEL", "DELA", "LA", "LAS", "LOS", "DA", "DAS", "DO", "DOS", "DI", "DU", "VAN", "VON", "DER", "DEN"]


def _list(xs: list[str]) -> str:
    return "[" + ", ".join(f"'{x}'" for x in xs) + "]"


def tokens_sql(col: str) -> str:
    """Uppercase, accent-free word list. Apostrophes and periods join their
    neighbors (O'BRIEN -> OBRIEN); other punctuation splits words."""
    clean = f"regexp_replace(upper(strip_accents(COALESCE(CAST({col} AS VARCHAR), ''))), '[''`’.]', '', 'g')"
    return f"list_filter(regexp_split_to_array({clean}, '[^A-Z]+'), lambda t: length(t) > 0)"


def surname_keys_sql(col: str) -> dict[str, str]:
    """SQL expressions for the surname lookup keys (in priority order), given
    a column *col* that already holds `tokens_sql` output."""
    words = (
        f"CASE WHEN len({col}) > 1 AND list_contains({_list(SUFFIXES)}, {col}[-1])"
        f" THEN list_slice({col}, 1, len({col}) - 1) ELSE {col} END"
    )
    return {
        "joined": f"nullif(array_to_string({words}, ''), '')",
        "first": f"list_filter({words}, lambda t: NOT list_contains({_list(PARTICLES)}, t))[1]",
        "last": f"({words})[-1]",
    }


def firstname_keys_sql(col: str) -> dict[str, str]:
    """Lookup keys for first or middle names, given `tokens_sql` output in
    *col*. Single letters (initials) are dropped first, so "J ROBERT" looks
    up ROBERT and a bare "J" or "J. R." gives no key at all."""
    words = f"list_filter({col}, lambda t: length(t) > 1)"
    return {
        "first": f"({words})[1]",
        "joined": f"nullif(array_to_string({words}, ''), '')",
    }
