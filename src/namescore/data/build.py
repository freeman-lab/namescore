"""What scoring needs, and how `namescore data build` makes it.

`build()` is the only entry point that downloads anything. `require()` is
what the pipeline calls: it returns the built tables' paths and never
downloads, failing with the exact build command to run instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from namescore.data import census, names, pums, tiger
from namescore.data.store import DataStore


class MissingData(RuntimeError):
    pass


@dataclass
class Built:
    surnames: Path
    firstnames: Path
    middlenames: Path
    asian_surnames: Path
    asian_firstnames: Path
    blockfaces: list[Path]  # per state
    block_zcta: list[Path]  # per state
    block_shapes: list[Path]  # per state
    geo_prior: list[Path]  # per state
    asian_detail: list[Path]  # per state
    language_prior: list[Path]  # per state
    puma_map: list[Path]  # per state


def build(store: DataStore, states: list[str], year: str = tiger.TIGER_YEAR) -> Built:
    names.build_surnames(store)
    names.build_firstnames(store)
    names.build_middlenames(store)
    names.build_asian_surnames(store)
    names.build_asian_firstnames(store)
    for s in states:
        tiger.build_state(store, s, year)
        tiger.build_block_shapes(store, s, year)
        census.build_geo_prior(store, s, year)
        census.build_asian_detail(store, s, tiger_year=year)
        pums.build_language_prior(store, s)
        pums.build_puma_map(store, s, tiger_year=year)
    return require(store, states, year, shapes=True, language=True, detail=True)


def _paths(store: DataStore, states: list[str], year: str) -> Built:
    return Built(
        surnames=names.surnames_path(store),
        firstnames=names.firstnames_path(store),
        middlenames=names.middlenames_path(store),
        asian_surnames=names.asian_surnames_path(store),
        asian_firstnames=names.asian_firstnames_path(store),
        blockfaces=[tiger.blockfaces_path(store, s, year) for s in states],
        block_zcta=[tiger.block_zcta_path(store, s, year) for s in states],
        block_shapes=[tiger.block_shapes_path(store, s, year) for s in states],
        geo_prior=[census.geo_prior_path(store, s) for s in states],
        asian_detail=[census.asian_detail_path(store, s) for s in states],
        language_prior=[pums.language_prior_path(store, s) for s in states],
        puma_map=[pums.puma_map_path(store, s) for s in states],
    )


def require(
    store: DataStore,
    states: list[str],
    year: str = tiger.TIGER_YEAR,
    shapes: bool = False,
    language: bool = False,
    detail: bool = False,
) -> Built:
    """The built tables for *states*.

    Optional tables are checked only when used, so older builds keep working
    without them: block shapes when *shapes* (lat/lon input), the detailed
    race tables when *detail* or *language* (which uses them), and the
    language tables when *language*.
    """
    detail = detail or language
    built = _paths(store, states, year)
    missing_states = []
    for i, s in enumerate(states):
        needed = [built.blockfaces[i], built.block_zcta[i], built.geo_prior[i]]
        if shapes:
            needed.append(built.block_shapes[i])
        if detail:
            needed.append(built.asian_detail[i])
        if language:
            needed += [built.language_prior[i], built.puma_map[i]]
        if not all(p.exists() for p in needed):
            missing_states.append(s)
    national = [built.surnames, built.firstnames, built.middlenames]
    if detail:
        national += [built.asian_surnames, built.asian_firstnames]
    national_missing = not all(p.exists() for p in national)
    if missing_states or national_missing:
        what = ", ".join(missing_states) if missing_states else "the national name tables"
        flags = " ".join(f"--state {s}" for s in (missing_states or states)) or "--state <XX>"
        raise MissingData(f"reference data for {what} isn't built in {store.root}; run `namescore data build {flags}`")
    return built
