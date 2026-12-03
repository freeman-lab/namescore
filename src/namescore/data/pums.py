"""Build the language table: P(language spoken at home | group, age band,
place), from ACS microdata (PUMS), for adult citizens, the people who can be
voters.

Each PUMS person record has the language spoken at home (LANP / LANX),
Hispanic origin and race (HISP / RAC1P), age, citizenship, a person weight
and a PUMA (an area of 100k+ people; NYC has ~55). Groups are the race
score's six top-level groups plus its detailed Asian groups (from detailed
race, RAC2P); languages are grouped into `LANGUAGES`.

Cells get sparse (few Asian respondents aged 18-29 in a given PUMA), so each
cell is shrunk toward its parent, as if `SHRINKAGE_K` respondents with the
parent's mix were added:

    PUMA x group x age band  ->  state x group x age band  ->  state x group  ->  state

Also built: a place -> PUMA lookup (tracts from the Census relationship file,
ZCTAs by where most of their adults live), so located rows can find their
PUMA.

Output (one row per state / PUMA / age band; PUMA "state" holds the state-wide
rows used when a row's PUMA is unknown): ``p_<group>_<language>`` for every
group and language, where groups are the six top-level groups plus one per
detailed Asian group (``asian_chinese``, ``asian_south_asian``, ...). Detailed
Asian cells shrink toward the state's Asian group.
"""

from __future__ import annotations

import logging
import tempfile
import zipfile
from pathlib import Path

from namescore import engine
from namescore.data import census, tiger
from namescore.data.names import ASIAN_DETAIL, GROUPS
from namescore.data.store import DataStore, fingerprint

log = logging.getLogger("namescore")

PUMS_YEAR = "2024"  # the 2020-2024 5-year file
PUMS_BASE = "https://www2.census.gov/programs-surveys/acs/data/pums"
TRACT_PUMA_URL = "https://www2.census.gov/geo/docs/maps-data/data/rel2020/2020_Census_Tract_to_2020_PUMA.txt"

LANGUAGES = ["english", "spanish", "chinese", "south_asian", "other"]
# PUMS LANP codes (2020-2024 data dictionary).
SPANISH = ["1200"]
CHINESE = ["1970", "2000", "2030", "2050"]  # Chinese, Mandarin, Min Nan, Cantonese
SOUTH_ASIAN = [
    "1340",  # India N.E.C.
    "1350",  # Hindi
    "1360",  # Urdu
    "1380",  # Bengali
    "1420",  # Punjabi
    "1435",  # Konkani
    "1440",  # Marathi
    "1450",  # Gujarati
    "1500",  # Nepali
    "1530",  # Sinhala
    "1730",  # Telugu
    "1737",  # Kannada
    "1750",  # Malayalam
    "1765",  # Tamil
]
AGE_BANDS = [(18, 29, "18-29"), (30, 44, "30-44"), (45, 64, "45-64"), (65, 200, "65+")]
ALL_AGES = "all"
SHRINKAGE_K = 20.0
STEP_VERSIONS = {"language_prior": 2, "puma_map": 2}

# Detailed Asian groups from PUMS detailed race. The 2020-2024 file codes
# 2020-2022 records in RAC2P19 and 2023-2024 records in RAC2P24.
_RAC2P19 = {
    "south_asian": [38, 39, 40, 53, 54, 55],  # Asian Indian, Bangladeshi, Bhutanese, Nepalese, Pakistani, Sri Lankan
    "chinese": [43, 44],  # Chinese except Taiwanese, Taiwanese
    "filipino": [45],
    "japanese": [48],
    "korean": [49],
    "vietnamese": [57],
}
_RAC2P24 = {
    "south_asian": [4015, 4016, 4017, 4018, 4019, 4021],
    "chinese": [4000, 4005],
    "filipino": [4008],
    "japanese": [4002],
    "korean": [4003],
    "vietnamese": [4014],
}
# Groups in the language table: the six top-level groups, plus one per
# detailed Asian group ("asian_chinese", ...), which the language score uses
# for the Asian part of each person's probability.
DETAIL_GROUPS = [f"asian_{d}" for d in ASIAN_DETAIL]
ALL_GROUPS = GROUPS + DETAIL_GROUPS


def _detail_sql() -> str:
    def cases(col: str, mapping: dict[str, list[int]]) -> str:
        return " ".join(
            f"WHEN TRY_CAST({col} AS INT) IN ({', '.join(map(str, codes))}) THEN '{d}'" for d, codes in mapping.items()
        )

    return (
        f"CASE WHEN TRY_CAST(RAC2P24 AS INT) > 0 THEN CASE {cases('RAC2P24', _RAC2P24)} ELSE 'other_asian' END "
        f"ELSE CASE {cases('RAC2P19', _RAC2P19)} ELSE 'other_asian' END END"
    )


def _abbr(state: str) -> str:
    fips = tiger.state_fips(state)
    return next(a for a, f in tiger.STATE_FIPS.items() if f == fips)


def pums_url(state: str, year: str = PUMS_YEAR) -> str:
    return f"{PUMS_BASE}/{year}/5-Year/csv_p{_abbr(state).lower()}.zip"


def language_prior_path(store: DataStore, state: str, year: str = PUMS_YEAR) -> Path:
    return store.built_path("pums", year, "language_prior", f"{tiger.state_fips(state)}.parquet")


def puma_map_path(store: DataStore, state: str, year: str = PUMS_YEAR) -> Path:
    return store.built_path("pums", year, "puma_map", f"{tiger.state_fips(state)}.parquet")


def _esc(p: Path | str) -> str:
    return str(p).replace("'", "''")


def _codes(codes: list[str]) -> str:
    return ", ".join(f"'{c}'" for c in codes)


def build_language_prior(store: DataStore, state: str, year: str = PUMS_YEAR) -> Path:
    url = pums_url(state, year)
    zpath = store.fetch(url)
    out = language_prior_path(store, state, year)
    fp = fingerprint(
        {"url": url, "sha256": store.recorded_hash(url), "k": SHRINKAGE_K, "v": STEP_VERSIONS["language_prior"]}
    )
    if store.is_fresh(out, fp):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    fips = tiger.state_fips(state)
    k = SHRINKAGE_K
    bands = " ".join(f"WHEN AGEP::INT BETWEEN {lo} AND {hi} THEN '{name}'" for lo, hi, name in AGE_BANDS)
    shares = ", ".join(f"sum(w * (lang = '{lang}')::INT) / sum(w) AS s_{lang}" for lang in LANGUAGES)
    s_cols = ", ".join(f"s_{lang}" for lang in LANGUAGES)
    filled = ", ".join(f"COALESCE(r.s_{lang}, 0) AS s_{lang}" for lang in LANGUAGES)

    def shrink(child: str, parent: str, on: str) -> str:
        cols = ", ".join(f"(c.n * c.s_{lang} + {k} * p.s_{lang}) / (c.n + {k}) AS s_{lang}" for lang in LANGUAGES)
        return f"SELECT c.* EXCLUDE ({s_cols}), {cols} FROM {child} c JOIN {parent} p ON {on}"

    with tempfile.TemporaryDirectory(prefix="namescore-pums-") as tmp, zipfile.ZipFile(zpath) as zf:
        member = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        csv_path = zf.extract(member, tmp)
        with engine.session() as conn:
            conn.execute(f"""
                CREATE TEMP TABLE p AS
                SELECT
                    lpad(PUMA::VARCHAR, 5, '0') AS puma,
                    CASE WHEN HISP::INT != 1 THEN 'hispanic'
                         WHEN RAC1P::INT = 1 THEN 'white'
                         WHEN RAC1P::INT = 2 THEN 'black'
                         WHEN RAC1P::INT IN (3, 4, 5) THEN 'native'
                         WHEN RAC1P::INT IN (6, 7) THEN 'asian'
                         ELSE 'other' END AS grp,
                    {_detail_sql()} AS detail,
                    CASE {bands} END AS band,
                    CASE WHEN LANX::INT = 2 THEN 'english'
                         WHEN lpad(LANP::VARCHAR, 4, '0') IN ({_codes(SPANISH)}) THEN 'spanish'
                         WHEN lpad(LANP::VARCHAR, 4, '0') IN ({_codes(CHINESE)}) THEN 'chinese'
                         WHEN lpad(LANP::VARCHAR, 4, '0') IN ({_codes(SOUTH_ASIAN)}) THEN 'south_asian'
                         ELSE 'other' END AS lang,
                    PWGTP::DOUBLE AS w
                FROM read_csv('{_esc(csv_path)}', header = true, all_varchar = true)
                WHERE AGEP::INT >= 18 AND CIT::INT != 5
            """)
            # Asian respondents count again under their detailed group.
            conn.execute("""
                CREATE TEMP TABLE pg AS
                SELECT puma, grp, band, lang, w FROM p
                UNION ALL SELECT puma, 'asian_' || detail, band, lang, w FROM p WHERE grp = 'asian'
            """)
            # Raw weighted shares and respondent counts at each level.
            conn.execute(f"CREATE TEMP TABLE st AS SELECT count(*) AS n, {shares} FROM p")
            conn.execute(f"CREATE TEMP TABLE st_g_raw AS SELECT grp, count(*) AS n, {shares} FROM pg GROUP BY ALL")
            conn.execute(
                f"CREATE TEMP TABLE st_gb_raw AS SELECT grp, band, count(*) AS n, {shares} FROM pg GROUP BY ALL"
            )
            conn.execute(
                f"CREATE TEMP TABLE pu_gb_raw AS SELECT puma, grp, band, count(*) AS n, {shares} FROM pg GROUP BY ALL"
            )
            conn.execute(
                f"CREATE TEMP TABLE pu_g_raw AS SELECT puma, grp, count(*) AS n, {shares} FROM pg GROUP BY ALL"
            )
            # Every (place, group, band) gets a row, even with no respondents:
            # an empty cell is just its parent.
            groups = "(VALUES " + ", ".join(f"('{g}')" for g in ALL_GROUPS) + ") g(grp)"
            all_bands = "(VALUES " + ", ".join(f"('{b}')" for _, _, b in AGE_BANDS) + ") b(band)"
            conn.execute(f"""
                CREATE TEMP TABLE st_g AS
                SELECT g.grp, COALESCE(r.n, 0) AS n, {filled}
                FROM {groups} LEFT JOIN st_g_raw r USING (grp)
            """)
            # Top-level groups shrink toward the whole state; detailed Asian
            # groups toward the state's Asian group.
            top = ", ".join(f"'{g}'" for g in GROUPS)
            conn.execute(
                f"CREATE TEMP TABLE st_g_top AS {shrink(f'(SELECT * FROM st_g WHERE grp IN ({top}))', 'st', 'true')}"
            )
            asian = "(SELECT * FROM st_g_top WHERE grp = 'asian')"
            conn.execute(
                f"CREATE TEMP TABLE st_g_s AS SELECT * FROM st_g_top UNION ALL "
                f"{shrink(f'(SELECT * FROM st_g WHERE grp NOT IN ({top}))', asian, 'true')}"
            )
            conn.execute(f"""
                CREATE TEMP TABLE st_gb AS
                SELECT g.grp, b.band, COALESCE(r.n, 0) AS n, {filled}
                FROM {groups} CROSS JOIN {all_bands} LEFT JOIN st_gb_raw r USING (grp, band)
            """)
            conn.execute(f"CREATE TEMP TABLE st_gb_s AS {shrink('st_gb', 'st_g_s', 'p.grp = c.grp')}")
            conn.execute(f"""
                CREATE TEMP TABLE pu_gb AS
                SELECT u.puma, g.grp, b.band, COALESCE(r.n, 0) AS n,
                       {filled}
                FROM (SELECT DISTINCT puma FROM p) u CROSS JOIN {groups} CROSS JOIN {all_bands}
                LEFT JOIN pu_gb_raw r USING (puma, grp, band)
            """)
            conn.execute(
                f"CREATE TEMP TABLE pu_gb_s AS {shrink('pu_gb', 'st_gb_s', 'p.grp = c.grp AND p.band = c.band')}"
            )
            conn.execute(f"""
                CREATE TEMP TABLE pu_g AS
                SELECT u.puma, g.grp, COALESCE(r.n, 0) AS n,
                       {filled}
                FROM (SELECT DISTINCT puma FROM p) u CROSS JOIN {groups} LEFT JOIN pu_g_raw r USING (puma, grp)
            """)
            conn.execute(f"CREATE TEMP TABLE pu_g_s AS {shrink('pu_g', 'st_g_s', 'p.grp = c.grp')}")
            # Long -> wide: one row per (puma, band) with p_<group>_<language>.
            conn.execute(f"""
                CREATE TEMP TABLE long AS
                SELECT puma, band, grp, {s_cols} FROM pu_gb_s
                UNION ALL SELECT puma, '{ALL_AGES}', grp, {s_cols} FROM pu_g_s
                UNION ALL SELECT 'state', band, grp, {s_cols} FROM st_gb_s
                UNION ALL SELECT 'state', '{ALL_AGES}', grp, {s_cols} FROM st_g_s
            """)
            wide = ", ".join(
                f"max(s_{lang}) FILTER (WHERE grp = '{g}') AS p_{g}_{lang}" for g in ALL_GROUPS for lang in LANGUAGES
            )
            conn.execute(f"""
                COPY (SELECT '{fips}' AS state_fips, puma, band, {wide} FROM long GROUP BY ALL ORDER BY puma, band)
                TO '{_esc(out)}' (FORMAT parquet)
            """)
            rows, respondents = conn.execute(
                f"SELECT (SELECT count(*) FROM '{_esc(out)}'), (SELECT count(*) FROM p)"
            ).fetchone()
    store.mark_built(out, fp, rows=rows, respondents=respondents, state=fips, source=url)
    log.info("built %s (%d rows from %d adult-citizen respondents)", out, rows, respondents)
    return out


def build_puma_map(store: DataStore, state: str, year: str = PUMS_YEAR, tiger_year: str = tiger.TIGER_YEAR) -> Path:
    """Census tract -> PUMA (from the Census relationship file) and ZCTA ->
    PUMA (the PUMA holding most of the ZCTA's adults) for one state."""
    rel = store.fetch(TRACT_PUMA_URL)
    blocks = census.build_blocks(store, state)
    block_zcta = tiger.block_zcta_path(store, state, tiger_year)
    out = puma_map_path(store, state, year)
    fp = fingerprint(
        {
            "rel": store.recorded_hash(TRACT_PUMA_URL),
            "inputs": [store.built_fingerprint(blocks), store.built_fingerprint(block_zcta)],
            "v": STEP_VERSIONS["puma_map"],
        }
    )
    if store.is_fresh(out, fp):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    fips = tiger.state_fips(state)
    with engine.session() as conn:
        conn.execute(f"""
            CREATE TEMP TABLE tract_puma AS
            SELECT STATEFP || COUNTYFP || TRACTCE AS tract, PUMA5CE AS puma
            FROM read_csv('{_esc(rel)}', header = true, all_varchar = true) WHERE STATEFP = '{fips}'
        """)
        conn.execute(f"""
            COPY (
                SELECT '{fips}' AS state_fips, 'tract' AS geo_level, tract AS geoid, puma FROM tract_puma
                UNION ALL
                SELECT '{fips}', 'zcta', zcta, arg_max(puma, adults) FROM (
                    SELECT z.zcta, t.puma, sum(b.adults) AS adults
                    FROM '{_esc(blocks)}' b
                    JOIN '{_esc(block_zcta)}' z USING (block_geoid)
                    JOIN tract_puma t ON t.tract = left(b.block_geoid, 11)
                    GROUP BY ALL
                ) GROUP BY zcta
            ) TO '{_esc(out)}' (FORMAT parquet)
        """)
        rows = conn.execute(f"SELECT count(*) FROM '{_esc(out)}'").fetchone()[0]
    store.mark_built(out, fp, rows=rows, state=fips)
    log.info("built %s (%d tracts and ZCTAs)", out, rows)
    return out
