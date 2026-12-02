"""What scoring needs, and how `namescore data build` makes it.

`build()` is the only entry point that downloads anything. `require()` is
what the pipeline calls: it returns the built tables' paths and never
downloads, failing with the exact build command to run instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from namescore.data import census, names, tiger
from namescore.data.store import DataStore


class MissingData(RuntimeError):
    pass


@dataclass
class Built:
    surnames: Path
    firstnames: Path
    middlenames: Path
    blockfaces: list[Path]  # per state
    block_zcta: list[Path]  # per state
    block_shapes: list[Path]  # per state
    geo_prior: list[Path]  # per state


def build(store: DataStore, states: list[str], year: str = tiger.TIGER_YEAR) -> Built:
    names.build_surnames(store)
    names.build_firstnames(store)
    names.build_middlenames(store)
    for s in states:
        tiger.build_state(store, s, year)
        tiger.build_block_shapes(store, s, year)
        census.build_geo_prior(store, s, year)
    return require(store, states, year)


def _paths(store: DataStore, states: list[str], year: str) -> Built:
    return Built(
        surnames=names.surnames_path(store),
        firstnames=names.firstnames_path(store),
        middlenames=names.middlenames_path(store),
        blockfaces=[tiger.blockfaces_path(store, s, year) for s in states],
        block_zcta=[tiger.block_zcta_path(store, s, year) for s in states],
        block_shapes=[tiger.block_shapes_path(store, s, year) for s in states],
        geo_prior=[census.geo_prior_path(store, s) for s in states],
    )


def require(store: DataStore, states: list[str], year: str = tiger.TIGER_YEAR, shapes: bool = False) -> Built:
    """The built tables for *states*; block shapes are checked only when
    *shapes* (the input has lat/lon), so older builds keep working without them."""
    built = _paths(store, states, year)
    per_state = zip(built.blockfaces, built.block_zcta, built.geo_prior, built.block_shapes, strict=True)
    missing_states = [
        s
        for s, (bf, bz, gp, sh) in zip(states, per_state, strict=True)
        if not all(p.exists() for p in (bf, bz, gp, *((sh,) if shapes else ())))
    ]
    national_missing = not all(p.exists() for p in (built.surnames, built.firstnames, built.middlenames))
    if missing_states or national_missing:
        what = ", ".join(missing_states) if missing_states else "the national name tables"
        flags = " ".join(f"--state {s}" for s in (missing_states or states)) or "--state <XX>"
        raise MissingData(f"reference data for {what} isn't built in {store.root}; run `namescore data build {flags}`")
    return built
