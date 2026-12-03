"""Build the neighborhood table: for every census unit in a state, the share
of its adults in each group.

Source: 2020 redistricting file (P.L. 94-171), table P4, adults 18+ by
Hispanic origin and race, per census block. Higher levels (block group,
tract, county, ZCTA, state) are sums of blocks.

Small units are noisy (and the 2020 counts carry deliberate noise for
privacy), and many blocks have no adults at all, so each unit's shares are
shrunk toward its parent's: a unit with n adults gets
``(counts + K * parent_share) / (n + K)``. Blocks shrink toward their block
group, block groups toward their tract, and so on up to the state; ZCTAs
shrink toward the state. A block with no adults simply takes its parent's
shares.

The table stores, per unit, ``ratio_<group> = share / state share``: the
factor by which living there changes the odds of being in each group. That's
exactly the geography term BISG multiplies a name's probabilities by.

Also built here: the Asian-detail table (`build_asian_detail`), the share of
each tract's, county's, ZCTA's and the state's Asian residents in each
detailed group (ACS B02015), used by the race score's detailed level.
"""

from __future__ import annotations

import logging
import tempfile
import zipfile
from pathlib import Path

from namescore import engine
from namescore.data import tiger
from namescore.data.names import ASIAN_DETAIL, GROUPS
from namescore.data.sources import ACS_SUMMARY_BASE, PL94171_2020_BASE
from namescore.data.store import DataStore, fingerprint

log = logging.getLogger("namescore")

STEP_VERSIONS = {"blocks": 1, "geo_prior": 1, "asian_detail": 1}

# Pseudo-adults of the parent's composition added to every unit.
SHRINKAGE_K = 10.0

# PL 94-171 segment 2: 5 header fields, P3 (71), P4 (73), H1 (3). P4's
# cells, 0-based within a record.
_P4 = {
    "adults": 76,  # P0040001 total
    "hispanic": 77,  # P0040002 Hispanic or Latino
    "white": 80,  # P0040005 not Hispanic, White alone
    "black": 81,  # P0040006 not Hispanic, Black alone
    "native": 82,  # P0040007 not Hispanic, AIAN alone
    "asian": 83,  # P0040008 not Hispanic, Asian alone
    "nhpi": 84,  # P0040009 not Hispanic, NHPI alone -> asian
    "sor": 85,  # P0040010 not Hispanic, some other race alone -> other
    "multi": 86,  # P0040011 not Hispanic, two or more races -> other
}
_SEG2_FIELDS = 152
_GEO_SUMLEV, _GEO_LOGRECNO, _GEO_GEOCODE = 2, 7, 9

# Directory names on the Census server.
STATE_DIRS = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District_of_Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New_Hampshire", "NJ": "New_Jersey", "NM": "New_Mexico",
    "NY": "New_York", "NC": "North_Carolina", "ND": "North_Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode_Island", "SC": "South_Carolina", "SD": "South_Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West_Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto_Rico",
}  # fmt: skip


def _abbr(state: str) -> str:
    fips = tiger.state_fips(state)
    return next(a for a, f in tiger.STATE_FIPS.items() if f == fips)


def pl_url(state: str) -> str:
    a = _abbr(state)
    return f"{PL94171_2020_BASE}/{STATE_DIRS[a]}/{a.lower()}2020.pl.zip"


def blocks_path(store: DataStore, state: str) -> Path:
    return store.built_path("census", "2020", "p4_blocks", f"{tiger.state_fips(state)}.parquet")


def geo_prior_path(store: DataStore, state: str) -> Path:
    return store.built_path("census", "2020", "geo_prior", f"{tiger.state_fips(state)}.parquet")


def _esc(p: Path | str) -> str:
    return str(p).replace("'", "''")


def build_blocks(store: DataStore, state: str) -> Path:
    """Adults 18+ by group for every 2020 block in *state*."""
    url = pl_url(state)
    zpath = store.fetch(url)
    out = blocks_path(store, state)
    fp = fingerprint({"url": url, "sha256": store.recorded_hash(url), "v": STEP_VERSIONS["blocks"]})
    if store.is_fresh(out, fp):
        return out
    a = _abbr(state).lower()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="namescore-pl-") as tmp, zipfile.ZipFile(zpath) as zf:
        geo = zf.extract(f"{a}geo2020.pl", tmp)
        seg2 = zf.extract(f"{a}000022020.pl", tmp)
        with open(geo, encoding="latin-1") as f:
            n_geo = f.readline().count("|") + 1
        geo_cols = "{" + ", ".join(f"'g{i}': 'VARCHAR'" for i in range(n_geo)) + "}"
        seg_cols = "{" + ", ".join(f"'s{i}': 'VARCHAR'" for i in range(_SEG2_FIELDS)) + "}"
        c = {k: f"CAST(s{i} AS BIGINT)" for k, i in _P4.items()}
        with engine.session() as conn:
            conn.execute(f"""
                COPY (
                    SELECT
                        g.g{_GEO_GEOCODE} AS block_geoid,
                        {c["adults"]} AS adults,
                        {c["white"]} AS white,
                        {c["black"]} AS black,
                        {c["hispanic"]} AS hispanic,
                        {c["asian"]} + {c["nhpi"]} AS asian,
                        {c["native"]} AS native,
                        {c["sor"]} + {c["multi"]} AS other
                    FROM read_csv('{_esc(geo)}', delim = '|', header = false, auto_detect = false,
                                  quote = '', columns = {geo_cols}, encoding = 'latin-1') g
                    JOIN read_csv('{_esc(seg2)}', delim = '|', header = false, auto_detect = false,
                                  quote = '', columns = {seg_cols}) s
                      ON s.s4 = g.g{_GEO_LOGRECNO}
                    WHERE g.g{_GEO_SUMLEV} = '750'
                    ORDER BY 1
                ) TO '{_esc(out)}' (FORMAT parquet)
            """)
            rows, adults, parts = conn.execute(
                f"SELECT count(*), sum(adults), sum({' + '.join(GROUPS)}) FROM '{_esc(out)}'"
            ).fetchone()
    if adults != parts:
        raise ValueError(f"{state}: block groups sum to {parts:,} adults but totals say {adults:,}")
    store.mark_built(out, fp, rows=rows, adults=int(adults), source=url)
    log.info("built %s (%d blocks, %d adults)", out, rows, adults)
    return out


def build_geo_prior(store: DataStore, state: str, year: str = tiger.TIGER_YEAR) -> Path:
    """Shrunken group shares and odds ratios for every unit in *state*."""
    blocks = build_blocks(store, state)
    block_zcta = tiger.block_zcta_path(store, state, year)
    if not block_zcta.exists():
        raise FileNotFoundError(f"{block_zcta} missing; TIGER must be built for {state} first")
    out = geo_prior_path(store, state)
    fp = fingerprint(
        {
            "v": STEP_VERSIONS["geo_prior"],
            "k": SHRINKAGE_K,
            "inputs": [store.built_fingerprint(blocks), store.built_fingerprint(block_zcta)],
        }
    )
    if store.is_fresh(out, fp):
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    k = SHRINKAGE_K
    counts = ", ".join(f"sum({g}) AS {g}" for g in GROUPS)

    def shrink(child: str, parent: str, key: str) -> str:
        """Child shares shrunk toward its parent's (parent joined on *key*;
        the state table's one row has geoid '')."""
        cols = ", ".join(f"(c.{g} + {k} * p.s_{g}) / (c.adults + {k}) AS s_{g}" for g in GROUPS)
        return f"SELECT c.geoid, c.adults, {cols} FROM {child} c JOIN {parent} p ON p.geoid = {key}"

    ratios = ", ".join(f"s_{g} / (SELECT s_{g} FROM state_s) AS ratio_{g}" for g in GROUPS)
    with engine.session() as conn:
        conn.execute(f"CREATE TEMP TABLE b AS SELECT * FROM '{_esc(blocks)}'")
        for level, length in (("bg", 12), ("tract", 11), ("county", 5)):
            conn.execute(f"""
                CREATE TEMP TABLE {level} AS
                SELECT left(block_geoid, {length}) AS geoid, sum(adults) AS adults, {counts} FROM b GROUP BY 1
            """)
        conn.execute(f"CREATE TEMP TABLE st AS SELECT '' AS geoid, sum(adults) AS adults, {counts} FROM b")
        conn.execute(f"""
            CREATE TEMP TABLE zc AS
            SELECT z.zcta AS geoid, sum(b.adults) AS adults, {", ".join(f"sum(b.{g}) AS {g}" for g in GROUPS)}
            FROM b JOIN '{_esc(block_zcta)}' z USING (block_geoid) GROUP BY 1
        """)
        state_shares = ", ".join(f"{g} / adults AS s_{g}" for g in GROUPS)
        conn.execute(f"CREATE TEMP TABLE state_s AS SELECT geoid, adults, {state_shares} FROM st")
        state_key = "''"
        conn.execute(f"CREATE TEMP TABLE county_s AS {shrink('county', 'state_s', state_key)}")
        conn.execute(f"CREATE TEMP TABLE tract_s AS {shrink('tract', 'county_s', 'left(c.geoid, 5)')}")
        conn.execute(f"CREATE TEMP TABLE bg_s AS {shrink('bg', 'tract_s', 'left(c.geoid, 11)')}")
        conn.execute(
            "CREATE TEMP TABLE block_s AS "
            + shrink(
                "(SELECT block_geoid AS geoid, adults, " + ", ".join(GROUPS) + " FROM b)",
                "bg_s",
                "left(c.geoid, 12)",
            )
        )
        conn.execute(f"CREATE TEMP TABLE zcta_s AS {shrink('zc', 'state_s', state_key)}")
        conn.execute(f"""
            COPY (
                SELECT 'block' AS geo_level, geoid, adults, {ratios} FROM block_s
                UNION ALL SELECT 'block_group', geoid, adults, {ratios} FROM bg_s
                UNION ALL SELECT 'tract', geoid, adults, {ratios} FROM tract_s
                UNION ALL SELECT 'county', geoid, adults, {ratios} FROM county_s
                UNION ALL SELECT 'zcta', geoid, adults, {ratios} FROM zcta_s
                ORDER BY 1, 2
            ) TO '{_esc(out)}' (FORMAT parquet)
        """)
        rows = conn.execute(f"SELECT count(*) FROM '{_esc(out)}'").fetchone()[0]
    store.mark_built(out, fp, rows=rows, k=k)
    log.info("built %s (%d units)", out, rows)
    return out


# -- Asian detailed groups by place --------------------------------------------

ACS_YEAR = "2024"  # the 2020-2024 5-year release
# Pseudo-residents of the parent's mix added to every unit's Asian population.
ASIAN_SHRINKAGE_K = 10.0
# ACS B02015 (Asian alone by selected groups) estimate columns per group, as
# numbered in the 2024 release. "other_asian" is the total minus the named
# groups.
_B02015 = {
    "chinese": [2, 8],  # Chinese except Taiwanese, Taiwanese
    "japanese": [4, 7],  # Japanese, Okinawan
    "korean": [5],
    "filipino": [12],
    "vietnamese": [19],
    # Asian Indian, Bangladeshi, Bhutanese, Nepalese, Pakistani, Sikh, Sri Lankan, other South Asian
    "south_asian": [21, 22, 23, 24, 25, 26, 27, 28],
}


def b02015_url(year: str = ACS_YEAR) -> str:
    return f"{ACS_SUMMARY_BASE}/{year}/table-based-SF/data/5YRData/acsdt5y{year}-b02015.dat"


def asian_detail_path(store: DataStore, state: str, year: str = ACS_YEAR) -> Path:
    return store.built_path("census", f"acs{year}", "asian_detail", f"{tiger.state_fips(state)}.parquet")


def build_asian_detail(store: DataStore, state: str, tiger_year: str = tiger.TIGER_YEAR) -> Path:
    """Share of Asian residents in each detailed group, per tract, county, ZCTA
    and state (ACS B02015), shrunk tract -> county -> state and ZCTA -> state."""
    url = b02015_url()
    path = store.fetch(url)
    block_zcta = tiger.block_zcta_path(store, state, tiger_year)
    out = asian_detail_path(store, state)
    fp = fingerprint(
        {
            "url": url,
            "sha256": store.recorded_hash(url),
            "zcta": store.built_fingerprint(block_zcta),
            "k": ASIAN_SHRINKAGE_K,
            "v": STEP_VERSIONS["asian_detail"],
        }
    )
    if store.is_fresh(out, fp):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    fips = tiger.state_fips(state)
    k = ASIAN_SHRINKAGE_K

    def col(n: int) -> str:
        return f"COALESCE(TRY_CAST(B02015_E{n:03d} AS DOUBLE), 0)"

    named = [d for d in ASIAN_DETAIL if d != "other_asian"]
    counts = ", ".join(f"{' + '.join(col(n) for n in _B02015[d])} AS {d}" for d in named)
    other = f"greatest({col(1)} - ({' + '.join(col(n) for d in named for n in _B02015[d])}), 0) AS other_asian"

    def shrink(child: str, parent: str, key: str) -> str:
        cols = ", ".join(f"(c.{d} + {k} * p.s_{d}) / (c.asian + {k}) AS s_{d}" for d in ASIAN_DETAIL)
        return f"SELECT c.level, c.geoid, c.asian, {cols} FROM {child} c JOIN {parent} p ON p.geoid = {key}"

    with engine.session() as conn:
        conn.execute(f"""
            CREATE TEMP TABLE raw AS
            SELECT CASE WHEN GEO_ID LIKE '1400000US%' THEN 'tract' WHEN GEO_ID LIKE '0500000US%' THEN 'county'
                        WHEN GEO_ID LIKE '860Z200US%' THEN 'zcta' ELSE 'state' END AS level,
                   split_part(GEO_ID, 'US', 2) AS geoid, {col(1)} AS asian, {counts}, {other}
            FROM read_csv('{_esc(path)}', delim = '|', header = true, all_varchar = true)
            WHERE GEO_ID LIKE '1400000US{fips}%' OR GEO_ID LIKE '0500000US{fips}%' OR GEO_ID = '0400000US{fips}'
               OR (GEO_ID LIKE '860Z200US%'
                   AND split_part(GEO_ID, 'US', 2) IN (SELECT zcta FROM '{_esc(block_zcta)}'))
        """)
        shares = ", ".join(f"{d} / nullif(asian, 0) AS s_{d}" for d in ASIAN_DETAIL)
        conn.execute(f"CREATE TEMP TABLE st AS SELECT level, geoid, asian, {shares} FROM raw WHERE level = 'state'")
        if conn.execute("SELECT count(*) FROM st WHERE asian > 0").fetchone()[0] == 0:
            raise ValueError(f"no Asian population found for state {fips} in {url}")

        def level(name: str) -> str:
            return f"(SELECT * FROM raw WHERE level = '{name}')"

        conn.execute(f"CREATE TEMP TABLE co AS {shrink(level('county'), 'st', 'left(c.geoid, 2)')}")
        conn.execute(f"CREATE TEMP TABLE tr AS {shrink(level('tract'), 'co', 'left(c.geoid, 5)')}")
        conn.execute(f"CREATE TEMP TABLE zc AS {shrink(level('zcta'), 'st', repr(fips))}")
        cols = ", ".join(f"s_{d} AS share_{d}" for d in ASIAN_DETAIL)
        conn.execute(f"""
            COPY (
                SELECT level AS geo_level, geoid, asian, {cols} FROM (
                    SELECT * FROM st UNION ALL SELECT * FROM co UNION ALL SELECT * FROM tr UNION ALL SELECT * FROM zc
                ) ORDER BY 1, 2
            ) TO '{_esc(out)}' (FORMAT parquet)
        """)
        rows = conn.execute(f"SELECT count(*) FROM '{_esc(out)}'").fetchone()[0]
    store.mark_built(out, fp, rows=rows, state=fips, source=url)
    log.info("built %s (%d places)", out, rows)
    return out
