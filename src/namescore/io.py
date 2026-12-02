"""Reading and writing tables for the CLI, entirely inside DuckDB so large
files stream rather than round-tripping through Python."""

from __future__ import annotations

from pathlib import Path

import duckdb

# Column names namescore adds internally; inputs can't use them.
RESERVED = {"_ns_row", "file_row_number"}

_PARQUET = (".parquet", ".pq")
_CSV = (".csv", ".csv.gz", ".txt", ".txt.gz")
_TSV = (".tsv", ".tsv.gz")


def _lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def reader_sql(path: str) -> str:
    """A DuckDB table expression for *path* ("-" reads CSV from stdin).

    CSVs are read as all-text so ZIPs and IDs keep their leading zeros.
    """
    if path == "-":
        return "read_csv('/dev/stdin', all_varchar = true, header = true)"
    p = path.lower()
    if p.endswith(_PARQUET) or Path(path).is_dir():
        target = path if not Path(path).is_dir() else str(Path(path) / "**" / "*.parquet")
        return f"read_parquet({_lit(target)})"
    if p.endswith(_CSV + _TSV):
        return f"read_csv({_lit(path)}, all_varchar = true, header = true)"
    raise ValueError(f"don't know how to read {path!r}; use .parquet, .csv or .tsv")


def check_output(path: str) -> None:
    """Fail fast on an output path we can't write, before any work is done."""
    if path != "-" and not path.lower().endswith(_PARQUET + _CSV + _TSV):
        raise ValueError(f"don't know how to write {path!r}; use .parquet, .csv or .tsv")


def load_input(conn: duckdb.DuckDBPyConnection, path: str, name: str = "_ns_input") -> str:
    """Expose *path* as a view with a stable ``_ns_row`` key (the row's
    position in the input).

    A single parquet file is read in place, keyed by its row number, so each
    step reads only the columns it needs. Anything else is first copied into
    a temp table (DuckDB spills it to disk when large).
    """
    if path != "-" and not any(ch in path for ch in "*?[") and not Path(path).exists():
        raise ValueError(f"input file {path!r} doesn't exist")
    columns = (
        [r[0] for r in conn.execute(f"DESCRIBE SELECT * FROM {reader_sql(path)}").fetchall()] if path != "-" else []
    )
    clash = sorted(RESERVED & {c.lower() for c in columns})
    if clash:
        raise ValueError(f"input columns {clash} clash with namescore's internal names; rename them")
    if path != "-" and path.lower().endswith(_PARQUET) and Path(path).is_file():
        conn.execute(
            f"CREATE OR REPLACE TEMP VIEW {name} AS SELECT file_row_number AS _ns_row, * EXCLUDE (file_row_number) "
            f"FROM read_parquet({_lit(path)}, file_row_number = true)"
        )
        return name
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _ns_src AS SELECT * FROM {reader_sql(path)}")
    if path == "-":
        clash = sorted(RESERVED & {r[0].lower() for r in conn.execute("DESCRIBE _ns_src").fetchall()})
        if clash:
            raise ValueError(f"input columns {clash} clash with namescore's internal names; rename them")
    conn.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS SELECT rowid AS _ns_row, * FROM _ns_src")
    return name


def write_output(conn: duckdb.DuckDBPyConnection, query: str, path: str) -> None:
    check_output(path)
    if path == "-":
        conn.execute(f"COPY ({query}) TO '/dev/stdout' (FORMAT csv, HEADER)")
        return
    p = path.lower()
    if p.endswith(_PARQUET):
        conn.execute(f"COPY ({query}) TO {_lit(path)} (FORMAT parquet, COMPRESSION zstd)")
    elif p.endswith(_TSV):
        conn.execute(f"COPY ({query}) TO {_lit(path)} (FORMAT csv, HEADER, DELIMITER '\t')")
    else:
        conn.execute(f"COPY ({query}) TO {_lit(path)} (FORMAT csv, HEADER)")
