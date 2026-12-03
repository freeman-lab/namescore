"""Build the name tables.

- **Surnames** -> P(group | surname), from the Census 2010 surname list
  (national, six groups).
- **First and middle names** -> P(name | group), from Rosenman, Olivella &
  Imai (2023): names on the voter files of AL, FL, GA, LA, NC and SC (via L2,
  dated Oct 2020 - Feb 2021).
- **Asian detailed groups** -> P(surname | group) and P(first name | group)
  for Chinese, South Asian, Korean, Vietnamese, Filipino and Japanese, from
  Lin et al. (2025): ~300k Wikidata people. Their "Asian Indian" group is our
  South Asian (it also holds Bangladeshi and Pakistani names).

Census suppresses small cells as "(S)"; as is standard (wru, surgeo), each
suppressed cell gets an equal share of what's left of 100%. Rosenman and Lin
publish probabilities, not counts, but the two directions each publishes
(P(group | name) and P(name | group)) pin down each name's counts up to one
overall scale, which is set by the smallest count a listed name can have:
Rosenman's inclusion threshold (25 voters), and 1 person for Lin.

Every name's shares are then smoothed toward the source's overall
composition, as if `PSEUDO_COUNT` more bearers were added with that
composition, so no group is ever exactly impossible.

Groups (`GROUPS`) are the 2024 federal minimum categories as far as the
sources allow: white (incl. Middle Eastern / North African), black, hispanic,
asian (incl. Native Hawaiian / Pacific Islander), native (American Indian /
Alaska Native) and other. Rosenman has one "other" group that includes Native
American; its P(name | other) is used for both our native and other groups.
"""

from __future__ import annotations

import csv
import io
import logging
import statistics
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from namescore.data.sources import (
    CENSUS_SURNAMES_2010,
    LIN_FIRSTNAME_GIVEN_SUBGROUP,
    LIN_SUBGROUP_GIVEN_FIRSTNAME,
    LIN_SUBGROUP_GIVEN_SURNAME,
    LIN_SURNAME_GIVEN_SUBGROUP,
    ROSENMAN_FIRST_NAME_GIVEN_RACE,
    ROSENMAN_FIRST_RACE_GIVEN_NAME,
    ROSENMAN_MIDDLE_NAME_GIVEN_RACE,
    ROSENMAN_MIDDLE_RACE_GIVEN_NAME,
    Source,
)
from namescore.data.store import DataStore, fingerprint

log = logging.getLogger("namescore")

GROUPS = ["white", "black", "hispanic", "asian", "native", "other"]
# Census percent column -> group
_PCT_COLUMNS = {
    "pctwhite": "white",
    "pctblack": "black",
    "pcthispanic": "hispanic",
    "pctapi": "asian",
    "pctaian": "native",
    "pct2prace": "other",
}
# Rosenman column -> group; their "oth" (other + Native American) feeds both
# our native and other groups.
_ROSENMAN = {"whi": "white", "bla": "black", "his": "hispanic", "asi": "asian", "oth": "other"}
ROSENMAN_THRESHOLD = 25
# Asian detailed groups (the race score's second level, within "asian").
# "other_asian" has no name table: names are only evidence among the others.
ASIAN_DETAIL = ["chinese", "south_asian", "korean", "vietnamese", "filipino", "japanese", "other_asian"]
_LIN = {
    "chinese": "chinese",
    "asian_indian": "south_asian",
    "korean": "korean",
    "vietnamese": "vietnamese",
    "filipino": "filipino",
    "japanese": "japanese",
}

STEP_VERSIONS = {"surnames": 2, "firstnames": 3, "middlenames": 1, "asian_surnames": 1, "asian_firstnames": 1}
PSEUDO_COUNT = 1.0

SURNAMES_OTHER = "ALL OTHER NAMES"
GIVEN_NAMES_OTHER = "ALL OTHER NAMES"  # Rosenman's row for names under the threshold


def surnames_path(store: DataStore) -> Path:
    return store.built_path("names", "census2010_surnames.parquet")


def firstnames_path(store: DataStore) -> Path:
    return store.built_path("names", "rosenman2023_firstnames.parquet")


def middlenames_path(store: DataStore) -> Path:
    return store.built_path("names", "rosenman2023_middlenames.parquet")


def asian_surnames_path(store: DataStore) -> Path:
    return store.built_path("names", "lin2025_asian_surnames.parquet")


def asian_firstnames_path(store: DataStore) -> Path:
    return store.built_path("names", "lin2025_asian_firstnames.parquet")


def _census_shares(row: dict[str, str]) -> dict[str, float]:
    """Census percent columns -> group shares summing to 1, filling suppressed cells."""
    values: dict[str, float | None] = {}
    for col, group in _PCT_COLUMNS.items():
        v = row[col]
        values[group] = None if v in (None, "", "(S)") else float(v)
    known = sum(v for v in values.values() if v is not None)
    missing = [g for g, v in values.items() if v is None]
    fill = max(0.0, 100.0 - known) / len(missing) if missing else 0.0
    filled = {g: (fill if v is None else v) for g, v in values.items()}
    total = sum(filled.values()) or 1.0
    return {g: filled[g] / total for g in GROUPS}


def _smooth(rows: list[tuple[float, dict[str, float]]]) -> list[dict[str, float]]:
    """Shrink each name's shares toward the count-weighted overall shares."""
    groups = list(rows[0][1])
    total = sum(n for n, _ in rows)
    overall = {g: sum(n * sh[g] for n, sh in rows) / total for g in groups}
    k = PSEUDO_COUNT
    return [{g: (n * sh[g] + k * overall[g]) / (n + k) for g in groups} for n, sh in rows]


def build_surnames(store: DataStore) -> Path:
    src = CENSUS_SURNAMES_2010
    zpath = store.fetch(src.url, sha256=src.sha256)
    out = surnames_path(store)
    fp = fingerprint({"sha256": src.sha256, "v": STEP_VERSIONS["surnames"]})
    if store.is_fresh(out, fp):
        return out
    with zipfile.ZipFile(zpath) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open(member), encoding="utf-8")))
    cols: dict[str, list] = {"name": [], "count": [], **{f"p_{g}": [] for g in GROUPS}}
    smoothed = _smooth([(int(r["count"]), _census_shares(r)) for r in rows])
    for r, shares in zip(rows, smoothed, strict=True):
        cols["name"].append(r["name"].strip().upper())
        cols["count"].append(int(r["count"]))
        for g, v in shares.items():
            cols[f"p_{g}"].append(v)
    if SURNAMES_OTHER not in cols["name"]:
        raise ValueError(f"surname file has no {SURNAMES_OTHER!r} row")
    return _write(store, out, fp, pa.table(cols), src.url)


def _read_probs(path: Path, columns: list[str]) -> dict[str, dict[str, float]]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["name"]: {c: float(r[c]) for c in columns} for r in csv.DictReader(f)}


def _recover_counts(
    group_given_name: dict[str, dict[str, float]],
    name_given_group: dict[str, dict[str, float]],
    smallest_count: float,
) -> dict[str, dict[str, float]]:
    """Recover per-name counts by group from the two published directions.

    P(group | name) / P(name | group) = N_group / n_name, so its ratio across
    groups is N_group / N_reference for every name; take the median over names.
    Counts are then P(name | group) * N_group, scaled so the smallest listed
    name (excluding any "all other names" row) has *smallest_count*.
    """
    columns = list(next(iter(name_given_group.values())))
    ref = columns[0]
    rel: dict[str, float] = {ref: 1.0}
    for c in columns[1:]:
        ratios = [
            (group_given_name[n][c] / p[c]) / (group_given_name[n][ref] / p[ref])
            for n, p in name_given_group.items()
            if n in group_given_name and p[c] > 0 and p[ref] > 0 and group_given_name[n][ref] > 0
        ]
        rel[c] = statistics.median(ratios)
    raw = {n: {c: p[c] * rel[c] for c in columns} for n, p in name_given_group.items()}
    smallest = min(sum(v.values()) for n, v in raw.items() if n != GIVEN_NAMES_OTHER and sum(v.values()) > 0)
    scale = smallest_count / smallest
    return {n: {c: x * scale for c, x in v.items()} for n, v in raw.items()}


def _build_given_names(store: DataStore, kind: str, race_given: Source, name_given: Source, out: Path) -> Path:
    """P(name | group) for first or middle names, smoothed, in our six groups."""
    fp = fingerprint({"sha256": [race_given.sha256, name_given.sha256], "v": STEP_VERSIONS[kind]})
    if store.is_fresh(out, fp):
        return out
    cols = list(_ROSENMAN)
    counts = _recover_counts(
        _read_probs(store.fetch(race_given.url, sha256=race_given.sha256), cols),
        _read_probs(store.fetch(name_given.url, sha256=name_given.sha256), cols),
        ROSENMAN_THRESHOLD,
    )
    if GIVEN_NAMES_OTHER not in counts:
        raise ValueError(f"{kind} file has no {GIVEN_NAMES_OTHER!r} row")
    names = [n for n, v in counts.items() if n and sum(v.values()) > 0]
    rows = []
    for n in names:
        total = sum(counts[n].values())
        rows.append((total, {c: counts[n][c] / total for c in _ROSENMAN}))
    smoothed = _smooth(rows)
    by_group = {c: [total * sh[c] for (total, _), sh in zip(rows, smoothed, strict=True)] for c in _ROSENMAN}
    cols: dict[str, list] = {"name": names, "count": [round(t) for t, _ in rows]}
    for c, g in _ROSENMAN.items():
        group_total = sum(by_group[c])
        cols[f"p_name_given_{g}"] = [x / group_total for x in by_group[c]]
    cols["p_name_given_native"] = cols["p_name_given_other"]
    cols = {k: cols[k] for k in ["name", "count", *(f"p_name_given_{g}" for g in GROUPS)]}
    return _write(store, out, fp, pa.table(cols), name_given.url)


def build_firstnames(store: DataStore) -> Path:
    return _build_given_names(
        store, "firstnames", ROSENMAN_FIRST_RACE_GIVEN_NAME, ROSENMAN_FIRST_NAME_GIVEN_RACE, firstnames_path(store)
    )


def build_middlenames(store: DataStore) -> Path:
    return _build_given_names(
        store, "middlenames", ROSENMAN_MIDDLE_RACE_GIVEN_NAME, ROSENMAN_MIDDLE_NAME_GIVEN_RACE, middlenames_path(store)
    )


def _build_asian_names(store: DataStore, kind: str, group_given: Source, name_given: Source, out: Path) -> Path:
    """P(name | detailed Asian group) from Lin et al., smoothed. The tables
    are built from counts of Wikidata people, so the smallest listed name
    stands for 1 person."""
    fp = fingerprint({"sha256": [group_given.sha256, name_given.sha256], "v": STEP_VERSIONS[kind]})
    if store.is_fresh(out, fp):
        return out
    cols = list(_LIN)
    counts = _recover_counts(
        _read_probs(store.fetch(group_given.url, sha256=group_given.sha256), cols),
        _read_probs(store.fetch(name_given.url, sha256=name_given.sha256), cols),
        1.0,
    )
    names = [n for n, v in counts.items() if n and sum(v.values()) > 0]
    rows = [(sum(counts[n].values()), {c: counts[n][c] / sum(counts[n].values()) for c in cols}) for n in names]
    smoothed = _smooth(rows)
    table: dict[str, list] = {"name": names, "count": [round(t) for t, _ in rows]}
    for c, d in _LIN.items():
        by = [total * sh[c] for (total, _), sh in zip(rows, smoothed, strict=True)]
        group_total = sum(by)
        table[f"p_name_given_{d}"] = [x / group_total for x in by]
    return _write(store, out, fp, pa.table(table), name_given.url)


def build_asian_surnames(store: DataStore) -> Path:
    return _build_asian_names(
        store, "asian_surnames", LIN_SUBGROUP_GIVEN_SURNAME, LIN_SURNAME_GIVEN_SUBGROUP, asian_surnames_path(store)
    )


def build_asian_firstnames(store: DataStore) -> Path:
    return _build_asian_names(
        store,
        "asian_firstnames",
        LIN_SUBGROUP_GIVEN_FIRSTNAME,
        LIN_FIRSTNAME_GIVEN_SUBGROUP,
        asian_firstnames_path(store),
    )


def _write(store: DataStore, out: Path, fp: str, table: pa.Table, source: str) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    store.mark_built(out, fp, rows=table.num_rows, source=source)
    log.info("built %s (%d names)", out, table.num_rows)
    return out
