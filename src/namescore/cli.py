"""namescore command line."""

from __future__ import annotations

import json
import logging
import sys
import time

import click

from namescore import engine, io
from namescore.data import build, tiger
from namescore.data.store import DataStore
from namescore.pipeline import Spec, join_output, run


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Log progress to stderr.")
@click.option("--data-dir", envvar="NAMESCORE_DATA_DIR", help="Where downloads and built tables live.")
@click.pass_context
def main(ctx: click.Context, verbose: bool, data_dir: str | None) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s", stream=sys.stderr)
    ctx.obj = DataStore(data_dir)


@main.group()
def data() -> None:
    """Download and build reference data. Scoring never downloads anything."""


@data.command("build")
@click.option("--states", required=True, help="Comma-separated states to build (e.g. NY or NY,NJ).")
@click.option("--year", default=tiger.TIGER_YEAR, show_default=True, help="TIGER/Line vintage.")
@click.pass_obj
def data_build(store: DataStore, states: str, year: str) -> None:
    """Fetch and build everything scoring needs for STATES: the national name
    tables, plus each state's TIGER data, census blocks and ACS tables."""
    t0 = time.time()
    state_list = _cols(states)
    if not state_list:
        raise click.UsageError("give at least one state, e.g. --states NY")
    built = build.build(store, state_list, year)
    for p in [
        built.surnames,
        built.firstnames,
        built.middlenames,
        *built.blockfaces,
        *built.block_zcta,
        *built.block_shapes,
        *built.language_prior,
        *built.puma_map,
        *built.asian_detail,
        built.asian_surnames,
        built.asian_firstnames,
        *built.geo_prior,
    ]:
        click.echo(str(p))
    click.echo(f"done in {time.time() - t0:.1f}s", err=True)


@data.command("status")
@click.pass_obj
def data_status(store: DataStore) -> None:
    """Show the data directory and what's been built."""
    click.echo(f"data dir: {store.root}")
    built = sorted(store.built.glob("**/*.parquet")) if store.built.exists() else []
    for p in built:
        if {"addrfeat", "faces"} & set(p.parts):  # per-county TIGER caches, counted below
            continue
        meta = p.with_name(p.name + ".json")
        info = json.loads(meta.read_text()) if meta.exists() else {}
        click.echo(f"  {p.relative_to(store.built)}  rows={info.get('rows', '?')}  built={info.get('built', '?')}")
    n_counties = sum(1 for p in built if "addrfeat" in p.parts)
    click.echo(f"  ({n_counties} counties of TIGER address ranges cached)")


def _cols(value: str | None) -> list[str]:
    return [c.strip() for c in value.split(",") if c.strip()] if value else []


@main.command()
@click.argument("input_path", metavar="INPUT")
@click.option("-o", "--output", "output_path", default="-", show_default=True, help=".parquet or .csv; - for stdout")
@click.option("--last", help="Last-name column.")
@click.option("--first", help="First-name column.")
@click.option("--middle", help="Middle-name column.")
@click.option("--address", help="Street-address column, or comma-separated columns to join (number,street,...).")
@click.option("--zip", "zip_col", help="ZIP code column.")
@click.option("--geoid", help="Column with census GEOIDs to use as-is (e.g. a previous run's `geoid`).")
@click.option("--lat", help="Latitude column (WGS84 / NAD83 degrees).")
@click.option("--lon", help="Longitude column.")
@click.option("--age", help="Age column (years); used by the language score.")
@click.option("--birth-date", help="Birth-date column (YYYYMMDD, YYYY-MM-DD or MM/DD/YYYY); alternative to --age.")
@click.option("--states", help="Comma-separated states the people live in (e.g. NY or NY,NJ).")
@click.option("--scores", default="race", show_default=True, help="Comma-separated scores to compute: race, language.")
@click.option(
    "--race-detail", is_flag=True, help="Also output detailed Asian groups (race_detail_p_*), summing to race_p_asian."
)
@click.option("--geocode-only", is_flag=True, help="Only locate rows: add geoid / geo_level / geo_source.")
@click.option("--year", default=tiger.TIGER_YEAR, show_default=True, help="TIGER/Line vintage the data was built with.")
@click.option(
    "--memory-limit", help=f"DuckDB memory cap (default {engine.DEFAULT_MEMORY_LIMIT}, or NAMESCORE_MEMORY_LIMIT)."
)
@click.pass_obj
def score(
    store: DataStore,
    input_path: str,
    output_path: str,
    last: str | None,
    first: str | None,
    middle: str | None,
    address: str | None,
    zip_col: str | None,
    geoid: str | None,
    lat: str | None,
    lon: str | None,
    age: str | None,
    birth_date: str | None,
    states: str | None,
    scores: str,
    geocode_only: bool,
    race_detail: bool,
    year: str,
    memory_limit: str | None,
) -> None:
    """Score a table of people (CSV, TSV or parquet)."""
    t0 = time.time()
    spec = Spec(
        last=last,
        first=first,
        middle=middle,
        address=_cols(address),
        zip=zip_col,
        geoid=geoid,
        lat=lat,
        lon=lon,
        age=age,
        birth_date=birth_date,
        states=_cols(states),
        scores=_cols(scores),
        geocode_only=geocode_only,
        race_detail=race_detail,
        tiger_year=year,
    )
    with engine.session(memory_limit) as conn:
        try:
            io.check_output(output_path)  # before any work, so a typo doesn't cost a full run
            source = io.load_input(conn, input_path)
            columns = [r[0] for r in conn.execute(f"DESCRIBE {source}").fetchall()]
            result = run(conn, source, spec, store)
        except (ValueError, NotImplementedError, build.MissingData, engine.SpatialUnavailable) as e:
            raise click.UsageError(str(e)) from e
        io.write_output(conn, join_output(source, result, columns, spec.output_columns()), output_path)
        summary = conn.execute(f"SELECT geo_source, count(*) FROM {result} GROUP BY 1 ORDER BY 2 DESC").fetchall()
    total = sum(n for _, n in summary)
    for src, n in summary:
        click.echo(f"geo_source={src:<8} {n:>12,}  {n / total:6.1%}", err=True)
    click.echo(f"{total:,} rows in {time.time() - t0:.1f}s", err=True)


if __name__ == "__main__":
    main()
