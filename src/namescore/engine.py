"""DuckDB connections with bounded memory.

Every query namescore runs goes through `session()`. It caps DuckDB's memory
and gives it a private temp directory to spill to, so a statewide voter file
runs in a few GB instead of most of the machine's RAM.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager

import duckdb

# Override with NAMESCORE_MEMORY_LIMIT or the `memory_limit` arguments.
DEFAULT_MEMORY_LIMIT = "2GB"


def memory_limit(value: str | None = None) -> str:
    return value or os.environ.get("NAMESCORE_MEMORY_LIMIT") or DEFAULT_MEMORY_LIMIT


@contextmanager
def session(limit: str | None = None, threads: int | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    with tempfile.TemporaryDirectory(prefix="namescore-") as tmp:
        conn = duckdb.connect()
        try:
            conn.execute(f"SET memory_limit = '{memory_limit(limit)}'")
            conn.execute(f"SET temp_directory = '{tmp}'")
            conn.execute("SET preserve_insertion_order = true")
            conn.execute("SET enable_progress_bar = false")
            if threads:
                conn.execute(f"SET threads = {int(threads)}")
            yield conn
        finally:
            conn.close()


class SpatialUnavailable(RuntimeError):
    pass


def load_spatial(conn: duckdb.DuckDBPyConnection, install: bool = False) -> None:
    """Load DuckDB's spatial extension (block shapes, point-in-polygon).

    Only `namescore data build` passes ``install=True``: installing downloads
    the extension into DuckDB's own extension cache. Scoring only loads it.
    """
    if install:
        conn.execute("INSTALL spatial")
    try:
        conn.execute("LOAD spatial")
    except duckdb.Error as e:
        raise SpatialUnavailable(
            "DuckDB's spatial extension isn't installed; `namescore data build` installs it"
        ) from e


def drop(conn: duckdb.DuckDBPyConnection, *names: str) -> None:
    """Drop intermediate temp tables/views once a step is done with them, so a
    statewide run doesn't hold every stage in memory at once."""
    views = {r[0] for r in conn.execute("SELECT view_name FROM duckdb_views() WHERE temporary").fetchall()}
    for name in names:
        conn.execute(f"DROP {'VIEW' if name in views else 'TABLE'} IF EXISTS {name}")
