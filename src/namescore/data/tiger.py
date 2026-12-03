"""Build the blockface table that geocoding matches addresses against.

Two TIGER/Line layers per county are enough to place an address in a census
block, with no geometry:

- **ADDRFEAT**: every street segment (TLID) with the house-number range and
  ZIP on each side, plus the face (TFIDL / TFIDR) on each side.
- **FACES**: every face (TFID) with the 2020 census block it belongs to and
  its ZCTA.

So an address matched to a (segment, side) gets its block by a plain join.
Tract, block group and county are prefixes of the 15-digit block GEOID.

Build steps (each cached and fingerprinted in the `DataStore`)::

    ADDRFEAT zip ─► built/tiger/<year>/addrfeat/<county>.parquet ─┐
    FACES zip    ─► built/tiger/<year>/faces/<county>.parquet    ─┴─► blockfaces/<state>.parquet

The blockface logic (unpivot sides, normalize house numbers, collapse street
aliases, expand token equivalents) is ported from turf-tools
(apps/data/src/dags/tiger.py, MIT), with the OSM / coordinate parts removed.

Portions adapted from turf-tools, Copyright (c) 2026 Jeremy Freeman and Ben Packer, MIT License.
"""

from __future__ import annotations

import logging
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from namescore import engine
from namescore.data.dbf import read_dbf
from namescore.data.store import DataStore, fingerprint
from namescore.locate.addressing import address_tokens_table_sql, tokenize_street_sql

log = logging.getLogger("namescore")

TIGER_YEAR = "2026"
BASE_URL = "https://www2.census.gov/geo/tiger"

# Bump when a step's output would change for the same inputs.
STEP_VERSIONS = {"addrfeat": 1, "faces": 1, "blockfaces": 2, "block_shapes": 1}

ADDRFEAT_COLUMNS = ["TLID", "TFIDL", "TFIDR", "FULLNAME", "LFROMHN", "LTOHN", "RFROMHN", "RTOHN", "ZIPL", "ZIPR"]
FACES_COLUMNS = ["TFID", "STATEFP20", "COUNTYFP20", "TRACTCE20", "BLOCKCE20", "ZCTA5CE20"]

# USPS abbreviation -> state FIPS: 50 states, DC, Puerto Rico.
STATE_FIPS: dict[str, str] = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10",
    "DC": "11", "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19",
    "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27",
    "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34", "NM": "35",
    "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
    "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53",
    "WV": "54", "WI": "55", "WY": "56", "PR": "72",
}  # fmt: skip


def state_fips(state: str) -> str:
    s = state.strip().upper()
    if s in STATE_FIPS:
        return STATE_FIPS[s]
    if s in STATE_FIPS.values():
        return s
    raise ValueError(f"unknown state {state!r}")


def county_url(layer: str, county: str, year: str = TIGER_YEAR) -> str:
    return f"{BASE_URL}/TIGER{year}/{layer.upper()}/tl_{year}_{county}_{layer.lower()}.zip"


def list_counties(store: DataStore, state: str, year: str = TIGER_YEAR) -> list[str]:
    """Every county GEOID (5 digits) TIGER publishes FACES for in *state*."""
    fips = state_fips(state)
    listing = store.fetch(f"{BASE_URL}/TIGER{year}/FACES/").read_text(errors="replace")
    found = sorted(set(re.findall(rf"tl_{year}_({fips}\d{{3}})_faces\.zip", listing)))
    if not found:
        raise RuntimeError(f"no TIGER {year} counties found for state {state}")
    return found


def _read_zipped_dbf(path: Path, columns: list[str]):
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".dbf"))
        return read_dbf(zf.read(name), columns=columns)


def build_county(store: DataStore, layer: str, county: str, year: str = TIGER_YEAR) -> Path | None:
    """Download one county's layer and convert its attribute table to parquet.

    Returns None when TIGER has no such file (e.g. a county with no address ranges).
    """
    layer = layer.lower()
    out = store.built_path("tiger", year, layer, f"{county}.parquet")
    url = county_url(layer, county, year)
    known = store.recorded_hash(url)
    if known:
        fp = fingerprint({"url": url, "sha256": known, "v": STEP_VERSIONS[layer]})
        if store.is_fresh(out, fp):
            return out
    try:
        zpath = store.fetch(url)
    except FileNotFoundError:
        log.warning("TIGER has no %s for county %s", layer, county)
        return None
    fp = fingerprint({"url": url, "sha256": store.recorded_hash(url), "v": STEP_VERSIONS[layer]})
    if store.is_fresh(out, fp):
        return out

    if layer == "addrfeat":
        table = _read_zipped_dbf(zpath, ADDRFEAT_COLUMNS)
    elif layer == "faces":
        table = _read_zipped_dbf(zpath, FACES_COLUMNS)
    else:
        raise ValueError(layer)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    store.mark_built(out, fp, rows=table.num_rows, source=url)
    return out


def build_state(store: DataStore, state: str, year: str = TIGER_YEAR, workers: int = 8) -> Path:
    """Build (or reuse) one state's blockface and block -> ZCTA tables."""
    fips = state_fips(state)
    counties = list_counties(store, state, year)
    jobs = [(layer, c) for c in counties for layer in ("addrfeat", "faces")]
    log.info("TIGER %s %s: %d counties", year, state, len(counties))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda j: (j, build_county(store, j[0], j[1], year)), jobs))
    addrfeat = sorted(str(p) for (layer, _), p in results if layer == "addrfeat" and p)
    faces = sorted(str(p) for (layer, _), p in results if layer == "faces" and p)

    out = blockfaces_path(store, fips, year)
    zctas = block_zcta_path(store, fips, year)
    fp = fingerprint(
        {"v": STEP_VERSIONS["blockfaces"], "inputs": [store.built_fingerprint(Path(p)) for p in addrfeat + faces]}
    )
    if store.is_fresh(out, fp) and store.is_fresh(zctas, fp):
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    zctas.parent.mkdir(parents=True, exist_ok=True)
    with engine.session() as conn:
        rows, unparsed = _build_blockfaces(conn, addrfeat, faces, out)
        # 2020 ZCTAs are built from whole blocks, so each block has one.
        conn.execute(f"""
            COPY (SELECT STATEFP20 || COUNTYFP20 || TRACTCE20 || BLOCKCE20 AS block_geoid,
                         any_value(ZCTA5CE20) AS zcta
                  FROM read_parquet({_sql_list(faces)})
                  WHERE ZCTA5CE20 IS NOT NULL AND BLOCKCE20 IS NOT NULL
                  GROUP BY 1 ORDER BY 1)
            TO '{_esc(zctas)}' (FORMAT parquet)
        """)
        zcta_rows = conn.execute(f"SELECT count(*) FROM '{_esc(zctas)}'").fetchone()[0]
    if unparsed:
        log.warning("%s: dropped %d address ranges with unparseable house numbers", state, unparsed)
    store.mark_built(out, fp, rows=rows, state=fips, counties=counties, year=year)
    store.mark_built(zctas, fp, rows=zcta_rows, state=fips, year=year)
    log.info("built %s (%d blockfaces)", out, rows)
    return out


def build_block_shapes(store: DataStore, state: str, year: str = TIGER_YEAR) -> Path:
    """Every 2020 block's polygon (TIGER TABBLOCK20), for placing lat/lon
    points in blocks. Kept as a GeoParquet table of block_geoid + geometry."""
    fips = state_fips(state)
    url = f"{BASE_URL}/TIGER{year}/TABBLOCK20/tl_{year}_{fips}_tabblock20.zip"
    zpath = store.fetch(url)
    out = block_shapes_path(store, fips, year)
    fp = fingerprint({"url": url, "sha256": store.recorded_hash(url), "v": STEP_VERSIONS["block_shapes"]})
    if store.is_fresh(out, fp):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    shp = f"/vsizip/{zpath}/tl_{year}_{fips}_tabblock20.shp"
    with engine.session() as conn:
        engine.load_spatial(conn, install=True)
        conn.execute(f"""
            COPY (SELECT GEOID20 AS block_geoid, geom FROM ST_Read('{_esc(shp)}') ORDER BY 1)
            TO '{_esc(out)}' (FORMAT parquet, COMPRESSION zstd)
        """)
        rows = conn.execute(f"SELECT count(*) FROM '{_esc(out)}'").fetchone()[0]
    store.mark_built(out, fp, rows=rows, state=fips, source=url)
    log.info("built %s (%d block shapes)", out, rows)
    return out


def block_shapes_path(store: DataStore, state: str, year: str = TIGER_YEAR) -> Path:
    return store.built_path("tiger", year, "block_shapes", f"{state_fips(state)}.parquet")


def blockfaces_path(store: DataStore, state: str, year: str = TIGER_YEAR) -> Path:
    return store.built_path("tiger", year, "blockfaces", f"{state_fips(state)}.parquet")


def block_zcta_path(store: DataStore, state: str, year: str = TIGER_YEAR) -> Path:
    """Each 2020 block's ZCTA (from TIGER FACES)."""
    return store.built_path("tiger", year, "block_zcta", f"{state_fips(state)}.parquet")


def _esc(path: Path) -> str:
    return str(path).replace("'", "''")


def _sql_list(paths: list[str]) -> str:
    return "[" + ", ".join("'" + p.replace("'", "''") + "'" for p in paths) + "]"


def _build_blockfaces(conn: duckdb.DuckDBPyConnection, addrfeat: list[str], faces: list[str], out: Path):
    conn.execute(address_tokens_table_sql("address_tokens"))
    # A boundary segment appears in both counties' files; keep one copy per
    # county (the alias-frequency ranking below reads per-county counts).
    conn.execute(f"""
        CREATE TEMP TABLE addrfeat AS
        SELECT DISTINCT
            CAST(TLID AS VARCHAR)                       AS tiger_line_id,
            TFIDL AS tfid_left, TFIDR AS tfid_right,
            FULLNAME AS full_name,
            LFROMHN, LTOHN, RFROMHN, RTOHN, ZIPL, ZIPR,
            regexp_extract(filename, '(\\d{{5}})\\.parquet$', 1) AS county_geoid,
            {tokenize_street_sql("FULLNAME")}           AS street_name_tokens
        FROM read_parquet({_sql_list(addrfeat)}, filename = true)
    """)
    conn.execute(f"""
        CREATE TEMP TABLE faces AS
        SELECT DISTINCT
            TFID AS tfid,
            STATEFP20 || COUNTYFP20 || TRACTCE20 || BLOCKCE20 AS block_geoid,
            ZCTA5CE20 AS zcta
        FROM read_parquet({_sql_list(faces)})
        WHERE STATEFP20 IS NOT NULL AND BLOCKCE20 IS NOT NULL
    """)

    # One row per side of each segment that carries an address range.
    conn.execute("""
        CREATE TEMP TABLE unpivoted AS
        SELECT tiger_line_id, 'left' AS side, LFROMHN AS raw_from, LTOHN AS raw_to, ZIPL AS zip_code,
               tfid_left AS tfid, full_name, street_name_tokens, county_geoid
        FROM addrfeat WHERE LFROMHN IS NOT NULL AND LTOHN IS NOT NULL
        UNION ALL
        SELECT tiger_line_id, 'right', RFROMHN, RTOHN, ZIPR, tfid_right, full_name, street_name_tokens, county_geoid
        FROM addrfeat WHERE RFROMHN IS NOT NULL AND RTOHN IS NOT NULL
    """)

    # House numbers: plain integers, or a hyphenated Queens-style "34-12" whose
    # trailing integer is the comparable number and leading "34-" the prefix.
    conn.execute("""
        CREATE TEMP TABLE normalized AS
        WITH n AS (
            SELECT *,
                TRY_CAST(raw_from AS INTEGER) IS NOT NULL AND TRY_CAST(raw_to AS INTEGER) IS NOT NULL AS plain,
                TRY_CAST(regexp_extract(raw_from, '(\\d+)$') AS INTEGER) AS tail_from,
                TRY_CAST(regexp_extract(raw_to,   '(\\d+)$') AS INTEGER) AS tail_to
            FROM unpivoted
        ), v AS (
            SELECT *,
                CASE WHEN plain THEN TRY_CAST(raw_from AS INTEGER) ELSE tail_from END AS from_house_num,
                CASE WHEN plain THEN TRY_CAST(raw_to AS INTEGER) ELSE tail_to END     AS to_house_num,
                CASE WHEN plain THEN '' ELSE regexp_replace(raw_from, '\\d+$', '') END AS house_num_prefix
            FROM n
        )
        SELECT tiger_line_id, side, from_house_num, to_house_num, house_num_prefix,
            CASE WHEN from_house_num % 2 = to_house_num % 2
                 THEN CASE WHEN from_house_num % 2 = 1 THEN 'odd' ELSE 'even' END
                 ELSE 'mixed' END AS number_type,
            zip_code, tfid, full_name, street_name_tokens, county_geoid
        FROM v
        WHERE from_house_num IS NOT NULL AND to_house_num IS NOT NULL
    """)
    unparsed = conn.execute("SELECT (SELECT count(*) FROM unpivoted) - (SELECT count(*) FROM normalized)").fetchone()[0]

    # Alias collapse + token equivalency expansion (see turf-tools'
    # blockface_final): rows naming the same (segment, side, range) under
    # several street names merge into one; the canonical name is the one most
    # frequent in the segment's own county, and the match tokens are the union
    # of every alias's tokens.
    conn.execute(f"""
        COPY (
        WITH line_names AS (
            SELECT DISTINCT tiger_line_id, full_name, county_geoid FROM normalized WHERE full_name IS NOT NULL
        ),
        county_name_freq AS (
            SELECT county_geoid, full_name, count(*) AS freq
            FROM normalized WHERE full_name IS NOT NULL GROUP BY ALL
        ),
        name_freq AS (
            SELECT ln.tiger_line_id, ln.full_name, sum(f.freq) AS freq
            FROM line_names ln JOIN county_name_freq f USING (county_geoid, full_name)
            GROUP BY ALL
        ),
        ranked AS (
            SELECT n.*, COALESCE(f.freq, 0) AS name_freq,
                ROW_NUMBER() OVER (
                    PARTITION BY n.tiger_line_id, n.side, n.house_num_prefix, n.from_house_num, n.to_house_num
                    ORDER BY COALESCE(f.freq, 0) DESC, n.full_name ASC NULLS LAST
                ) AS canonical_rank
            FROM (SELECT DISTINCT * EXCLUDE (county_geoid) FROM normalized) n
            LEFT JOIN (SELECT tiger_line_id, full_name, max(freq) AS freq FROM name_freq GROUP BY ALL) f
              USING (tiger_line_id, full_name)
        ),
        collapsed AS (
            SELECT
                tiger_line_id || ':' || side                       AS blockface_id,
                tiger_line_id, side, from_house_num, to_house_num, house_num_prefix, number_type, zip_code,
                arg_max(full_name, -canonical_rank)                AS full_name,
                list_distinct(flatten(list(street_name_tokens)))   AS merged_raw_tokens,
                ANY_VALUE(tfid)                                    AS tfid,
                ROW_NUMBER() OVER ()                               AS bf_row
            FROM ranked
            GROUP BY ALL
        ),
        extras AS (
            SELECT c.bf_row, flatten(list(t.equivalent_tokens)) AS extras
            FROM collapsed c JOIN address_tokens t
              ON len(list_intersect(c.merged_raw_tokens, t.equivalent_tokens)) > 0
            GROUP BY c.bf_row
        )
        SELECT
            c.blockface_id, c.tiger_line_id, c.side,
            c.from_house_num, c.to_house_num, c.house_num_prefix, c.number_type, c.zip_code,
            c.full_name,
            list_distinct(list_concat(c.merged_raw_tokens, COALESCE(e.extras, []))) AS street_tokens_match,
            f.block_geoid,
            f.zcta
        FROM collapsed c
        LEFT JOIN extras e ON e.bf_row = c.bf_row
        LEFT JOIN faces f ON f.tfid = c.tfid
        ORDER BY c.zip_code, c.blockface_id
        ) TO '{_esc(out)}' (FORMAT parquet, COMPRESSION zstd)
    """)
    rows = conn.execute(f"SELECT count(*) FROM read_parquet('{_esc(out)}')").fetchone()[0]
    return rows, unparsed
