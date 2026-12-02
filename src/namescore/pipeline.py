"""The scoring pipeline: input table -> locate -> normalize -> score -> tier.

`locate` gives each row its geography (see `namescore.locate`); each score
then normalizes the names it uses, computes probabilities and assigns tiers
(see `namescore.scores`). `geocode_only=True` stops after `locate`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import duckdb
import pyarrow as pa

from namescore import engine
from namescore.data import build, tiger
from namescore.data.store import DataStore
from namescore.locate import COLUMNS as LOCATE_COLUMNS
from namescore.locate import LocateInputs, locate, quote_ident
from namescore.scores import race

AVAILABLE_SCORES: tuple[str, ...] = ("race",)


@dataclass
class Spec:
    """Which input columns mean what, and what to compute."""

    last: str | None = None
    first: str | None = None
    middle: str | None = None
    address: list[str] = field(default_factory=list)
    zip: str | None = None
    geoid: str | None = None
    lat: str | None = None
    lon: str | None = None
    states: list[str] = field(default_factory=list)
    scores: list[str] = field(default_factory=lambda: ["race"])
    geocode_only: bool = False
    tiger_year: str = tiger.TIGER_YEAR

    def validate(self, columns: Sequence[str]) -> None:
        named = [
            c
            for c in [self.last, self.first, self.middle, self.zip, self.geoid, self.lat, self.lon, *self.address]
            if c
        ]
        # DuckDB matches identifiers case-insensitively; so do we.
        have = {c.lower() for c in columns}
        missing = [c for c in named if c.lower() not in have]
        if missing:
            raise ValueError(f"input has no columns {missing}")
        self.locate_inputs().validate()
        if not self.states and ((self.address or self.zip or self.lat) or not self.geocode_only):
            raise ValueError("give the state(s) the people live in, so the right reference data is used")
        if self.geocode_only:
            return
        if not self.last:
            raise ValueError("scoring needs a last-name column")
        if not self.scores:
            raise ValueError("no scores requested; use geocode_only to run just the location step")
        unknown = [s for s in self.scores if s not in AVAILABLE_SCORES]
        if unknown:
            raise NotImplementedError(f"scores {unknown} aren't implemented yet (available: {list(AVAILABLE_SCORES)})")

    def locate_inputs(self) -> LocateInputs:
        return LocateInputs(address=list(self.address), zip=self.zip, geoid=self.geoid, lat=self.lat, lon=self.lon)

    def output_columns(self) -> list[str]:
        cols = list(LOCATE_COLUMNS)
        if not self.geocode_only and "race" in self.scores:
            cols += race.COLUMNS
        return cols


def run(conn: duckdb.DuckDBPyConnection, source: str, spec: Spec, store: DataStore) -> str:
    """Run the pipeline on *source* (with an ``_ns_row`` key). Returns a temp
    table of ``_ns_row`` + `Spec.output_columns()`, ordered by ``_ns_row``."""
    columns = [r[0] for r in conn.execute(f"DESCRIBE {source}").fetchall()]
    spec.validate(columns)
    inputs = spec.locate_inputs()
    built = build.require(store, spec.states, spec.tiger_year, shapes=inputs.has_latlon) if spec.states else None
    located = locate(
        conn,
        source,
        inputs,
        blockfaces=built.blockfaces if built and spec.address else [],
        block_zcta=built.block_zcta if built else [],
        block_shapes=built.block_shapes if built and inputs.has_latlon else [],
        state_fips=[tiger.state_fips(s) for s in spec.states],
    )
    if spec.geocode_only:
        return located
    assert built is not None and spec.last
    parts = [located]
    if "race" in spec.scores:
        parts.append(
            race.score(
                conn,
                source,
                located,
                last=spec.last,
                first=spec.first,
                middle=spec.middle,
                surnames=built.surnames,
                firstnames=built.firstnames,
                middlenames=built.middlenames,
                geo_prior=built.geo_prior,
            )
        )
    outs = ", ".join(f"{t}.* EXCLUDE (_ns_row)" for t in parts[1:])
    joins = " ".join(f"JOIN {t} USING (_ns_row)" for t in parts[1:])
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_result AS
        SELECT {located}.*, {outs} FROM {located} {joins} ORDER BY _ns_row
    """)
    return "_ns_result"


def join_output(source: str, result: str, columns: Sequence[str], out_columns: Sequence[str]) -> str:
    """SQL putting result columns beside the input's, in input order.

    A positional join avoids sorting the (possibly wide) input: the source is
    scanned in order and *result* is already ordered by ``_ns_row``. Input
    columns that share a name with an output column are replaced.
    """
    replaced = {c.lower() for c in out_columns} | {"_ns_row"}
    keep = ", ".join(f"s.{quote_ident(c)}" for c in columns if c.lower() not in replaced)
    outs = ", ".join(f"r.{quote_ident(c)}" for c in out_columns)
    return (
        f"SELECT {keep}{', ' if keep else ''}{outs} "
        f"FROM (SELECT * FROM {source}) s POSITIONAL JOIN (SELECT * FROM {result} ORDER BY _ns_row) r"
    )


def to_arrow(data: Any) -> pa.Table:
    """Accept a pyarrow Table, pandas or polars DataFrame, or anything
    exporting the Arrow C stream interface."""
    if isinstance(data, pa.Table):
        return data
    if hasattr(data, "to_arrow"):  # polars
        return data.to_arrow()
    try:
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            return pa.Table.from_pandas(data, preserve_index=False)
    except ImportError:
        pass
    return pa.table(data)


def score(
    data: Any,
    *,
    last: str | None = None,
    first: str | None = None,
    middle: str | None = None,
    address: str | Sequence[str] | None = None,
    zip: str | None = None,
    geoid: str | None = None,
    lat: str | None = None,
    lon: str | None = None,
    states: Sequence[str] | None = None,
    scores: Sequence[str] = ("race",),
    geocode_only: bool = False,
    store: DataStore | None = None,
    memory_limit: str | None = None,
    tiger_year: str = tiger.TIGER_YEAR,
) -> pa.Table:
    """Score a table. Column arguments name the input's columns; *address*
    may list several (house number, street, ...) to join with spaces.
    Reference data must already be built (`namescore data build`)."""
    spec = Spec(
        last=last,
        first=first,
        middle=middle,
        address=[address] if isinstance(address, str) else list(address or []),
        zip=zip,
        geoid=geoid,
        lat=lat,
        lon=lon,
        states=list(states or []),
        scores=list(scores),
        geocode_only=geocode_only,
        tiger_year=tiger_year,
    )
    store = store or DataStore()
    table = to_arrow(data)
    if "_ns_row" in {c.lower() for c in table.column_names}:
        raise ValueError("input column '_ns_row' clashes with namescore's internal row key; rename it")
    table = table.append_column("_ns_row", pa.array(range(table.num_rows), pa.int64()))
    with engine.session(memory_limit) as conn:
        conn.register("_ns_input", table)
        result = run(conn, "_ns_input", spec, store)
        sql = join_output("_ns_input", result, table.column_names, spec.output_columns())
        rel = conn.sql(sql)
        # DuckDB 2.0 renamed fetch_arrow_table -> to_arrow_table.
        return rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.fetch_arrow_table()
