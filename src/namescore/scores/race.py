"""Race/ethnicity score: Bayesian Improved (First name and) Surname
Geocoding, BISG / BIFSG.

For each person and group r::

    P(r | surname, first, middle, place)
        ∝  P(r | surname) × P(first | r) × P(middle | r) × ratio_r(place)

- P(r | surname): Census 2010 surname list; unlisted surnames use its "all
  other names" row (Elliott et al. 2009; Imai & Khanna 2016).
- P(first | r), P(middle | r): Rosenman, Olivella & Imai (2023), names on six
  Southern states' voter files (Voicu 2018; Imai et al. 2022). A name that
  isn't listed uses the list's "all other names" row (names under 25 voters).
  A missing name or a bare initial counts as no evidence (factor 1).
- ratio_r(place): the place's (shrunken) share of adults in r over the
  state's share, i.e. P(place | r) / P(place). See `data/census.py`. No
  geography -> factor 1.

Output: ``race_p_<group>`` for the six groups (summing to 1), plus
``race_label`` (most likely group) and ``race_tier``.

Optionally (`detail`), a second level within "asian": Chinese, South Asian,
Korean, Vietnamese, Filipino, Japanese and other Asian (see `_detail`),
as ``race_detail_p_<group>`` columns that sum to ``race_p_asian``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import duckdb

from namescore import engine, normalize
from namescore.data.names import ASIAN_DETAIL, GIVEN_NAMES_OTHER, GROUPS, SURNAMES_OTHER

# Tiers are plain cut-offs on the label's probability, the same for every
# group: "High" means the model puts the label at 90% or more. Whether those
# probabilities are accurate is a separate question, measured against
# self-reported race, not tuned here.
TIERS: list[tuple[str, float]] = [("High", 0.90), ("Medium", 0.75), ("Low", 0.50)]
LOWEST_TIER = "Very Low"

COLUMNS = [f"race_p_{g}" for g in GROUPS] + ["race_label", "race_tier"]
# The detailed level within "asian": joint probabilities that sum to race_p_asian.
DETAIL_COLUMNS = [f"race_detail_p_{d}" for d in ASIAN_DETAIL]
DETAIL_TABLE = "_ns_race_detail"
_NAMED = [d for d in ASIAN_DETAIL if d != "other_asian"]


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _files(paths: Sequence[Path]) -> str:
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


def _lit(p: Path) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def score(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    located: str,
    *,
    last: str,
    first: str | None,
    middle: str | None,
    surnames: Path,
    firstnames: Path,
    middlenames: Path,
    geo_prior: Sequence[Path],
    detail: bool = False,
    asian_surnames: Path | None = None,
    asian_firstnames: Path | None = None,
    asian_detail: Sequence[Path] = (),
    default_state: str | None = None,
) -> str:
    """Score *source* rows (keyed by ``_ns_row``; *located* holds their
    geography). Returns a temp table of ``_ns_row`` + `COLUMNS`. With
    *detail*, also builds `DETAIL_TABLE` (``_ns_row`` + `DETAIL_COLUMNS`)."""
    s_keys = normalize.surname_keys_sql("s_tok")
    f_keys = normalize.firstname_keys_sql("f_tok")
    first_tok = normalize.tokens_sql(_q(first)) if first else "[]::VARCHAR[]"
    middle_tok = normalize.tokens_sql(_q(middle)) if middle else "[]::VARCHAR[]"
    m_keys = normalize.firstname_keys_sql("m_tok")
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_name_keys AS
        WITH t AS (
            SELECT _ns_row, {normalize.tokens_sql(_q(last))} AS s_tok, {first_tok} AS f_tok, {middle_tok} AS m_tok
            FROM {source}
        )
        SELECT _ns_row,
               {s_keys["joined"]} AS s_joined, {s_keys["first"]} AS s_first, {s_keys["last"]} AS s_last,
               {f_keys["first"]} AS f_first, {f_keys["joined"]} AS f_joined,
               {m_keys["first"]} AS m_first, {m_keys["joined"]} AS m_joined
        FROM t
    """)
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_surnames AS SELECT * FROM read_parquet({_lit(surnames)})")
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_firstnames AS SELECT * FROM read_parquet({_lit(firstnames)})")
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_middlenames AS SELECT * FROM read_parquet({_lit(middlenames)})")
    # A ZCTA crossing a state line appears in each state's table; keep the
    # part with the most adults.
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_geo_prior AS
        SELECT * FROM read_parquet({_files(geo_prior)})
        QUALIFY row_number() OVER (PARTITION BY geo_level, geoid ORDER BY adults DESC) = 1
    """)

    surname_p = ", ".join(f"COALESCE(s1.p_{g}, s2.p_{g}, s3.p_{g}, so.p_{g}) AS sp_{g}" for g in GROUPS)

    def given_name_p(t: str, other: str, keys: str, out: str) -> str:
        """Listed name -> its P(name | group); unlisted -> the "all other names"
        row; no usable name (missing, an initial) -> 1."""
        return ", ".join(
            f"CASE WHEN k.{keys}_first IS NULL AND k.{keys}_joined IS NULL THEN 1.0 "
            f"ELSE COALESCE({t}1.p_name_given_{g}, {t}2.p_name_given_{g}, {other}.p_name_given_{g}) END AS {out}_{g}"
            for g in GROUPS
        )

    first_p = given_name_p("f", "fo", "f", "fp")
    middle_p = given_name_p("m", "mo", "m", "mp")
    geo_r = ", ".join(f"COALESCE(gp.ratio_{g}, 1.0) AS gr_{g}" for g in GROUPS)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_race_terms AS
        SELECT k._ns_row, {surname_p}, {first_p}, {middle_p}, {geo_r}
        FROM _ns_name_keys k
        LEFT JOIN _ns_surnames s1 ON s1.name = k.s_joined
        LEFT JOIN _ns_surnames s2 ON s2.name = k.s_first AND s1.name IS NULL
        LEFT JOIN _ns_surnames s3 ON s3.name = k.s_last AND s1.name IS NULL AND s2.name IS NULL
        CROSS JOIN (SELECT * FROM _ns_surnames WHERE name = '{SURNAMES_OTHER}') so
        LEFT JOIN _ns_firstnames f1 ON f1.name = k.f_first
        LEFT JOIN _ns_firstnames f2 ON f2.name = k.f_joined AND f1.name IS NULL
        CROSS JOIN (SELECT * FROM _ns_firstnames WHERE name = '{GIVEN_NAMES_OTHER}') fo
        LEFT JOIN _ns_middlenames m1 ON m1.name = k.m_first
        LEFT JOIN _ns_middlenames m2 ON m2.name = k.m_joined AND m1.name IS NULL
        CROSS JOIN (SELECT * FROM _ns_middlenames WHERE name = '{GIVEN_NAMES_OTHER}') mo
        JOIN {located} l ON l._ns_row = k._ns_row
        LEFT JOIN _ns_geo_prior gp ON gp.geo_level = l.geo_level AND gp.geoid = COALESCE(l.geoid, l.zcta)
    """)

    unnorm = {g: f"(sp_{g} * fp_{g} * mp_{g} * gr_{g})" for g in GROUPS}
    total = " + ".join(unnorm.values())
    probs = ", ".join(f"{unnorm[g]} / ({total}) AS race_p_{g}" for g in GROUPS)
    best = "greatest(" + ", ".join(f"race_p_{g}" for g in GROUPS) + ")"
    label = "CASE " + " ".join(f"WHEN race_p_{g} = {best} THEN '{g}'" for g in GROUPS) + " END"
    tier = (
        "CASE " + " ".join(f"WHEN {best} >= {cut} THEN '{name}'" for name, cut in TIERS) + f" ELSE '{LOWEST_TIER}' END"
    )
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_race AS
        WITH p AS (SELECT _ns_row, {probs} FROM _ns_race_terms)
        SELECT _ns_row, {", ".join(f"race_p_{g}" for g in GROUPS)}, {label} AS race_label, {tier} AS race_tier
        FROM p
        ORDER BY _ns_row
    """)
    if detail:
        _detail(conn, located, asian_surnames, asian_firstnames, asian_detail, default_state)
    engine.drop(
        conn, "_ns_name_keys", "_ns_race_terms", "_ns_surnames", "_ns_firstnames", "_ns_middlenames", "_ns_geo_prior"
    )
    return "_ns_race"


def _detail(
    conn: duckdb.DuckDBPyConnection,
    located: str,
    asian_surnames: Path | None,
    asian_firstnames: Path | None,
    asian_detail: Sequence[Path],
    default_state: str | None,
) -> None:
    """The detailed level within "asian".

        P(detailed group | Asian, names, place)  ∝  P(surname | d) × P(first name | d) × share_d(place)

    - P(name | d): Lin et al. (2025) for Chinese, South Asian, Korean,
      Vietnamese, Filipino and Japanese. "other_asian" has no table, so a
      listed name counts the average of the six for it; an unlisted name is
      no evidence for any group.
    - share_d(place): the share of the area's Asian residents in each group
      (ACS B02015), from the tract, else county, else ZCTA, else state.

    Multiplied by race_p_asian, so the detailed columns sum to it.
    """
    if not (asian_surnames and asian_firstnames and asian_detail and default_state):
        raise ValueError("the detailed race level needs the Asian name and place tables")
    conn.execute(
        f"CREATE OR REPLACE TEMP TABLE _ns_asian_surnames AS SELECT * FROM read_parquet({_lit(asian_surnames)})"
    )
    conn.execute(
        f"CREATE OR REPLACE TEMP TABLE _ns_asian_firstnames AS SELECT * FROM read_parquet({_lit(asian_firstnames)})"
    )
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_asian_detail AS SELECT * FROM read_parquet({_files(asian_detail)})")

    def name_factor(t: str, keys: list[str], out: str) -> str:
        """P(name | d) for the first key found; other_asian gets the mean of
        the named groups; no match -> 1 for every group."""
        found = " OR ".join(f"{t}{i}.name IS NOT NULL" for i in range(len(keys)))
        cols = []
        for d in _NAMED:
            v = "COALESCE(" + ", ".join(f"{t}{i}.p_name_given_{d}" for i in range(len(keys))) + ")"
            cols.append(f"CASE WHEN {found} THEN {v} ELSE 1.0 END AS {out}_{d}")
        mean = " + ".join(
            f"COALESCE({', '.join(f'{t}{i}.p_name_given_{d}' for i in range(len(keys)))})" for d in _NAMED
        )
        cols.append(f"CASE WHEN {found} THEN ({mean}) / {len(_NAMED)} ELSE 1.0 END AS {out}_other_asian")
        return ", ".join(cols)

    def joins(t: str, table: str, keys: list[str]) -> str:
        out = []
        for i, key in enumerate(keys):
            earlier = "".join(f" AND {t}{j}.name IS NULL" for j in range(i))
            out.append(f"LEFT JOIN {table} {t}{i} ON {t}{i}.name = k.{key}{earlier}")
        return "\n".join(out)

    s_keys, f_keys = ["s_joined", "s_first", "s_last"], ["f_first", "f_joined"]
    place = ", ".join(
        f"COALESCE(pt.share_{d}, pc.share_{d}, pz.share_{d}, ps.share_{d}, pd.share_{d}) AS place_{d}"
        for d in ASIAN_DETAIL
    )
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_race_detail_terms AS
        SELECT k._ns_row, {name_factor("as", s_keys, "sf")}, {name_factor("af", f_keys, "ff")}, {place}
        FROM _ns_name_keys k
        JOIN {located} l ON l._ns_row = k._ns_row
        {joins("as", "_ns_asian_surnames", s_keys)}
        {joins("af", "_ns_asian_firstnames", f_keys)}
        LEFT JOIN _ns_asian_detail pt ON pt.geo_level = 'tract'
             AND l.geo_level IN ('block', 'block_group', 'tract') AND pt.geoid = left(l.geoid, 11)
        LEFT JOIN _ns_asian_detail pc ON pc.geo_level = 'county' AND pc.geoid = left(l.geoid, 5)
        LEFT JOIN _ns_asian_detail pz ON pz.geo_level = 'zcta' AND pz.geoid = l.zcta
        LEFT JOIN _ns_asian_detail ps ON ps.geo_level = 'state' AND ps.geoid = left(l.geoid, 2)
        LEFT JOIN _ns_asian_detail pd ON pd.geo_level = 'state' AND pd.geoid = '{default_state}'
    """)
    unnorm = {d: f"(t.sf_{d} * t.ff_{d} * t.place_{d})" for d in ASIAN_DETAIL}
    total = " + ".join(unnorm.values())
    cols = ", ".join(f"r.race_p_asian * {unnorm[d]} / nullif({total}, 0) AS race_detail_p_{d}" for d in ASIAN_DETAIL)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE {DETAIL_TABLE} AS
        SELECT r._ns_row, {cols}
        FROM _ns_race r JOIN _ns_race_detail_terms t USING (_ns_row)
        ORDER BY r._ns_row
    """)
    engine.drop(conn, "_ns_race_detail_terms", "_ns_asian_surnames", "_ns_asian_firstnames", "_ns_asian_detail")
