"""Language score: the probability that a person speaks each language at home.

    P(language | names, place, age) = Σ_group  P(group | names, place) × P(language | group, age band, PUMA)

- P(group | names, place) is the race score's group probabilities, at the
  most detailed level available: the five non-Asian groups, plus the
  detailed Asian groups (Chinese, South Asian, Korean, ...) in place of
  "asian".
- P(language | group, age band, PUMA) comes from ACS microdata for adult
  citizens (see `data/pums.py`). A row's PUMA comes from its tract (block,
  block group or tract geography) or its ZCTA; rows without either use their
  state's table. Rows without an age use the all-ages table.

Languages (`LANGUAGES`): english (speaks only English), spanish, chinese,
south_asian, other.

What it can't do: within a group (e.g. Hispanic voters of a given age and
place, or South Asian ones) everyone gets the same language mix; names don't
say which members of a group speak the language at home.

Output: ``language_p_<language>`` (summing to 1), ``language_label`` and
``language_tier`` (same cut-offs as the race score).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb

from namescore import engine
from namescore.data.names import ASIAN_DETAIL, GROUPS
from namescore.data.pums import AGE_BANDS, ALL_AGES, LANGUAGES
from namescore.scores.race import LOWEST_TIER, TIERS

COLUMNS = [f"language_p_{lang}" for lang in LANGUAGES] + ["language_label", "language_tier"]


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _files(paths: Sequence[Path]) -> str:
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def age_sql(age: str | None, birth_date: str | None) -> str:
    """Age in years from an age column, or from a birth-date column in any of
    the common voter-file formats (YYYYMMDD, YYYY-MM-DD, MM/DD/YYYY, or a
    real date)."""
    if age:
        return f"TRY_CAST(TRY_CAST({_q(age)} AS DOUBLE) AS INTEGER)"
    if birth_date:
        text = f"trim(CAST({_q(birth_date)} AS VARCHAR))"
        parsed = (
            f"COALESCE(TRY_CAST({text} AS DATE), TRY_STRPTIME({text}, '%Y%m%d')::DATE, "
            f"TRY_STRPTIME({text}, '%m/%d/%Y')::DATE)"
        )
        # Whole years: subtract one if this year's birthday hasn't come yet.
        not_yet = f"(strftime({parsed}, '%m%d') > strftime(current_date, '%m%d'))::INT"
        return f"date_diff('year', {parsed}, current_date) - {not_yet}"
    return "NULL::INTEGER"


def score(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    located: str,
    race: str,
    race_detail: str,
    *,
    age: str | None,
    birth_date: str | None,
    language_prior: Sequence[Path],
    puma_map: Sequence[Path],
    default_state: str,
) -> str:
    """Score *source* rows given their geography (*located*) and race
    probabilities (*race*). Returns a temp table of ``_ns_row`` + `COLUMNS`."""
    conn.execute(
        f"CREATE OR REPLACE TEMP TABLE _ns_language_prior AS SELECT * FROM read_parquet({_files(language_prior)})"
    )
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_puma_map AS SELECT * FROM read_parquet({_files(puma_map)})")
    a = age_sql(age, birth_date)
    cases = " ".join(f"WHEN age <= {hi} THEN '{name}'" for _lo, hi, name in AGE_BANDS)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_language_keys AS
        WITH k AS (
            SELECT l._ns_row, {a} AS age,
                   CASE WHEN l.geo_level IN ('block', 'block_group', 'tract') THEN left(l.geoid, 11) END AS tract,
                   l.zcta, CASE WHEN l.geoid IS NOT NULL THEN left(l.geoid, 2) END AS geoid_state
            FROM {located} l JOIN {source} s USING (_ns_row)
        )
        SELECT k._ns_row,
               CASE WHEN k.age IS NULL OR k.age < 0 OR k.age > 120 THEN '{ALL_AGES}' {cases} END AS band,
               COALESCE(pt.state_fips, pz.state_fips, k.geoid_state, '{default_state}') AS state_fips,
               COALESCE(pt.puma, pz.puma, 'state') AS puma
        FROM k
        LEFT JOIN _ns_puma_map pt ON pt.geo_level = 'tract' AND pt.geoid = k.tract
        LEFT JOIN _ns_puma_map pz ON pz.geo_level = 'zcta' AND pz.geoid = k.zcta
    """)

    def p(g: str, lang: str) -> str:
        # PUMA row, else the state's row, else the default state's row (a
        # GEOID from a state that wasn't built).
        return f"COALESCE(pp.p_{g}_{lang}, ps.p_{g}_{lang}, pd.p_{g}_{lang})"

    terms = {
        lang: [f"r.race_p_{g} * {p(g, lang)}" for g in GROUPS if g != "asian"]
        + [f"rd.race_detail_p_{d} * {p(f'asian_{d}', lang)}" for d in ASIAN_DETAIL]
        for lang in LANGUAGES
    }
    mix = {lang: " + ".join(t) for lang, t in terms.items()}
    total = " + ".join(f"({m})" for m in mix.values())
    probs = ", ".join(f"({mix[lang]}) / ({total}) AS language_p_{lang}" for lang in LANGUAGES)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_language_raw AS
        SELECT k._ns_row, {probs}
        FROM _ns_language_keys k
        JOIN {race} r USING (_ns_row)
        JOIN {race_detail} rd USING (_ns_row)
        LEFT JOIN _ns_language_prior pp ON pp.state_fips = k.state_fips AND pp.puma = k.puma AND pp.band = k.band
        LEFT JOIN _ns_language_prior ps ON ps.state_fips = k.state_fips AND ps.puma = 'state' AND ps.band = k.band
        LEFT JOIN _ns_language_prior pd ON pd.state_fips = '{default_state}' AND pd.puma = 'state' AND pd.band = k.band
    """)
    best = "greatest(" + ", ".join(f"language_p_{lang}" for lang in LANGUAGES) + ")"
    label = "CASE " + " ".join(f"WHEN language_p_{lang} = {best} THEN '{lang}'" for lang in LANGUAGES) + " END"
    cuts = " ".join(f"WHEN {best} >= {cut} THEN '{name}'" for name, cut in TIERS)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_language AS
        SELECT _ns_row, {", ".join(f"language_p_{lang}" for lang in LANGUAGES)},
               {label} AS language_label, CASE {cuts} ELSE '{LOWEST_TIER}' END AS language_tier
        FROM _ns_language_raw
        ORDER BY _ns_row
    """)
    engine.drop(conn, "_ns_language_keys", "_ns_language_raw", "_ns_language_prior", "_ns_puma_map")
    return "_ns_language"
