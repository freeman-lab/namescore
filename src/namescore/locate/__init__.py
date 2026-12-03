"""Pipeline step: give each row the finest geography its inputs support.

For each row, the first of these that works:

1. ``geoid`` given (the caller's own geocoding, or a previous run's output):
   use it. The level comes from its length: 15 block, 12 block group,
   11 tract, 5 county.
2. ``lat`` + ``lon``: the 2020 block the point falls in (point-in-polygon
   against TIGER block shapes).
3. ``address`` + ``zip``: match against TIGER address ranges -> 2020 block.
4. ``zip`` that is a Census ZCTA: use the ZCTA.
5. Otherwise no geography.

Output columns (`COLUMNS`), one row per input row:

- ``geoid``: census GEOID for steps 1-3. Left null for ZCTA rows, so feeding
  the output back in re-tries the finer steps and falls back to the ZIP again
  rather than reading a 5-digit ZCTA as a county.
- ``geo_level``: block / block_group / tract / county / zcta / none.
- ``geo_source``: input / latlon / address / zip / none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from namescore import engine
from namescore.locate.matching import address_sql, geocode_table, zip5_sql

COLUMNS = ["geoid", "geo_level", "geo_source"]

GEOID_LEVELS = {15: "block", 12: "block_group", 11: "tract", 5: "county"}


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def geoid_sql(col: str, state_fips: Sequence[str] = ()) -> str:
    """Normalize a GEOID column; NULL unless it has a census GEOID length.

    GEOIDs stored as numbers lose the leading zero of states whose FIPS code
    starts with 0 (AL, AK, AZ, AR, CA, CO, CT): California block 06075...
    becomes 6075... (14 digits). When putting the zero back gives one of
    *state_fips* and the digits as given don't, the zero is restored.
    """
    text = f"regexp_replace(trim(CAST({col} AS VARCHAR)), '\\.0+$', '')"
    g = f"regexp_replace({text}, '[^0-9]', '', 'g')"
    lengths = ", ".join(map(str, GEOID_LEVELS))
    if state_fips:
        states = "[" + ", ".join(f"'{s}'" for s in state_fips) + "]"
        g = (
            f"CASE WHEN NOT list_contains({states}, left({g}, 2)) AND list_contains({states}, left('0' || {g}, 2))"
            f" AND length({g}) + 1 IN ({lengths}) THEN '0' || {g} ELSE {g} END"
        )
    return f"CASE WHEN length({g}) IN ({lengths}) THEN {g} END"


def _files(paths: Sequence[Path]) -> str:
    return "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"


@dataclass
class LocateInputs:
    """Which input columns hold location. All optional, but a row needs at
    least one of `geoid`, `lat`/`lon` or `zip` to get any geography."""

    address: list[str] = field(default_factory=list)  # joined with spaces
    zip: str | None = None
    geoid: str | None = None
    lat: str | None = None
    lon: str | None = None

    @property
    def has_latlon(self) -> bool:
        return bool(self.lat and self.lon)

    def validate(self) -> None:
        if bool(self.lat) != bool(self.lon):
            raise ValueError("give both lat and lon columns, or neither")
        if not (self.zip or self.geoid or self.has_latlon):
            raise ValueError("need a zip, geoid or lat/lon column to locate rows")
        if self.address and not self.zip:
            raise ValueError("address geocoding needs a zip column too")


def locate(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    inputs: LocateInputs,
    blockfaces: Sequence[Path] = (),
    block_zcta: Sequence[Path] = (),
    block_shapes: Sequence[Path] = (),
    state_fips: Sequence[str] = (),
) -> str:
    """Run the step on *source* (a table/view with an ``_ns_row`` key).
    Returns a temp table: ``_ns_row`` + `COLUMNS` (+ internal ``zcta``),
    ordered by ``_ns_row``."""
    inputs.validate()

    if inputs.geoid:
        given = geoid_sql(quote_ident(inputs.geoid), state_fips)
    else:
        given = "NULL::VARCHAR"
    zip5 = zip5_sql(quote_ident(inputs.zip)) if inputs.zip else "NULL::VARCHAR"
    if inputs.has_latlon:
        lat = f"TRY_CAST({quote_ident(inputs.lat)} AS DOUBLE)"
        lon = f"TRY_CAST({quote_ident(inputs.lon)} AS DOUBLE)"
        coords = f"{lat} AS lat, {lon} AS lon"
    else:
        coords = "NULL::DOUBLE AS lat, NULL::DOUBLE AS lon"
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_loc_in AS
        SELECT _ns_row, {given} AS given_geoid, {zip5} AS zip5, {coords} FROM {source}
    """)

    # Step 2: lat/lon -> block.
    if inputs.has_latlon:
        if not block_shapes:
            raise ValueError("lat/lon input needs built block shapes")
        engine.load_spatial(conn)
        conn.execute(
            f"CREATE OR REPLACE TEMP TABLE _ns_block_shapes AS SELECT * FROM read_parquet({_files(block_shapes)})"
        )
        conn.execute("""
            CREATE OR REPLACE TEMP TABLE _ns_point_blocks AS
            SELECT p._ns_row, any_value(b.block_geoid) AS block_geoid
            FROM (
                SELECT _ns_row, lat, lon FROM _ns_loc_in
                WHERE given_geoid IS NULL AND lat BETWEEN -90 AND 90 AND lon BETWEEN -180 AND 180
            ) p
            JOIN _ns_block_shapes b ON ST_Contains(b.geom, ST_Point(p.lon, p.lat))
            GROUP BY 1  -- a point exactly on a shared edge can touch two blocks
        """)
        point_join, point_col = "LEFT JOIN _ns_point_blocks pb USING (_ns_row)", "pb.block_geoid"
    else:
        point_join, point_col = "", "NULL::VARCHAR"

    # Step 3: address -> block, only for rows the earlier steps didn't place.
    if inputs.address:
        if not blockfaces:
            raise ValueError("address geocoding needs built TIGER blockfaces")
        conn.execute(f"CREATE OR REPLACE TEMP VIEW _ns_blockfaces AS SELECT * FROM read_parquet({_files(blockfaces)})")
        placed = "AND l._ns_row NOT IN (SELECT _ns_row FROM _ns_point_blocks)" if inputs.has_latlon else ""
        conn.execute(f"""
            CREATE OR REPLACE TEMP VIEW _ns_need_address AS
            SELECT s.* FROM {source} s JOIN _ns_loc_in l USING (_ns_row) WHERE l.given_geoid IS NULL {placed}
        """)
        addr = address_sql([quote_ident(c) for c in inputs.address])
        geocoded = geocode_table(conn, "_ns_need_address", "_ns_blockfaces", addr, zip5_sql(quote_ident(inputs.zip)))
        addr_join, addr_col = f"LEFT JOIN {geocoded} g USING (_ns_row)", "g.block_geoid"
    else:
        addr_join, addr_col = "", "NULL::VARCHAR"

    # Step 4: ZIP -> ZCTA.
    if block_zcta and inputs.zip:
        conn.execute(
            f"CREATE OR REPLACE TEMP TABLE _ns_zctas AS SELECT DISTINCT zcta FROM read_parquet({_files(block_zcta)})"
        )
        zcta_join, zcta_col = "LEFT JOIN _ns_zctas z ON z.zcta = l.zip5", "z.zcta"
    else:
        zcta_join, zcta_col = "", "NULL::VARCHAR"

    levels = " ".join(f"WHEN {n} THEN '{lvl}'" for n, lvl in GEOID_LEVELS.items())
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_located AS
        SELECT
            l._ns_row,
            COALESCE(l.given_geoid, {point_col}, {addr_col}) AS geoid,
            CASE
                WHEN l.given_geoid IS NOT NULL THEN CASE length(l.given_geoid) {levels} END
                WHEN {point_col} IS NOT NULL OR {addr_col} IS NOT NULL THEN 'block'
                WHEN {zcta_col} IS NOT NULL THEN 'zcta'
                ELSE 'none'
            END AS geo_level,
            CASE
                WHEN l.given_geoid IS NOT NULL THEN 'input'
                WHEN {point_col} IS NOT NULL THEN 'latlon'
                WHEN {addr_col} IS NOT NULL THEN 'address'
                WHEN {zcta_col} IS NOT NULL THEN 'zip'
                ELSE 'none'
            END AS geo_source,
            {zcta_col} AS zcta  -- internal: scoring joins ZCTA-level priors on it
        FROM _ns_loc_in l
        {point_join}
        {addr_join}
        {zcta_join}
        ORDER BY l._ns_row
    """)
    engine.drop(
        conn, "_ns_loc_in", "_ns_point_blocks", "_ns_block_shapes", "_ns_geocoded", "_ns_zctas", "_ns_need_address"
    )
    return "_ns_located"


__all__ = ["COLUMNS", "LocateInputs", "locate"]
