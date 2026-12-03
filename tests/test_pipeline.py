"""End-to-end pipeline on a tiny hand-built store (no network)."""

import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import namescore as ns
from namescore.data import build, census, names, tiger
from namescore.data.names import GROUPS
from namescore.data.store import DataStore

BLOCK = "360610191001000"


def _write(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _shares(**kw):
    out = {g: kw.get(g, 0.0) for g in GROUPS}
    total = sum(out.values())
    return {g: v / total for g, v in out.items()}


@pytest.fixture()
def store(tmp_path):
    s = DataStore(tmp_path)
    _write(
        tiger.blockfaces_path(s, "NY"),
        pa.table(
            {
                "blockface_id": ["T1:left"],
                "tiger_line_id": ["T1"],
                "side": ["left"],
                "from_house_num": pa.array([2], pa.int32()),
                "to_house_num": pa.array([198], pa.int32()),
                "house_num_prefix": [""],
                "number_type": ["even"],
                "zip_code": ["10025"],
                "full_name": ["W 104th St"],
                "street_tokens_match": [["w", "west", "104th", "104", "st", "street", "saint"]],
                "block_geoid": [BLOCK],
                "zcta": ["10025"],
            }
        ),
    )
    _write(
        tiger.block_zcta_path(s, "NY"),
        pa.table({"block_geoid": [BLOCK, "360610199001000"], "zcta": ["10025", "10026"]}),
    )
    # The block is heavily Hispanic relative to the state (ratio 4); the ZCTA
    # 10026 heavily Black.
    prior = {"geo_level": ["block", "zcta"], "geoid": [BLOCK, "10026"], "adults": [100, 5000]}
    for g in GROUPS:
        prior[f"ratio_{g}"] = [4.0 if g == "hispanic" else 0.5, 3.0 if g == "black" else 0.6]
    _write(census.geo_prior_path(s, "NY"), pa.table(prior))
    surnames = {
        "GARCIA": _shares(hispanic=92, white=5, black=1, asian=1, native=0.5, other=0.5),
        "WASHINGTON": _shares(black=87, white=10, hispanic=1, asian=0.5, native=0.5, other=1),
        "WILLIAMS": _shares(black=47, white=45, hispanic=3, asian=1, native=1, other=3),
        "DELAROSA": _shares(hispanic=89, white=5, asian=5, black=1),
        "CHEN": _shares(asian=96, white=3, other=1),
        "RAHMAN": _shares(asian=90, white=5, black=3, other=2),
        names.SURNAMES_OTHER: _shares(white=67, black=9, hispanic=14, asian=8, native=1, other=1),
    }
    cols = {"name": list(surnames), "count": [1000] * len(surnames)}
    for g in GROUPS:
        cols[f"p_{g}"] = [v[g] for v in surnames.values()]
    _write(names.surnames_path(s), pa.table(cols))
    # Given names: MARIA leans Hispanic; unlisted names ("all other names")
    # lean Black, as in Rosenman's Southern voter files.
    other_row = {"black": 0.07, "white": 0.008, "hispanic": 0.035, "asian": 0.14, "native": 0.067, "other": 0.067}
    given = {"MARIA": {"hispanic": 0.02, "white": 0.002}, names.GIVEN_NAMES_OTHER: other_row}
    cols = {"name": list(given), "count": [1000, 1000]}
    for g in GROUPS:
        cols[f"p_name_given_{g}"] = [given["MARIA"].get(g, 0.001), other_row[g]]
    _write(names.firstnames_path(s), pa.table(cols))
    _write(names.middlenames_path(s), pa.table(cols))
    # Asian detail names: CHEN is a Chinese name, RAHMAN a South Asian one.
    named = [d for d in names.ASIAN_DETAIL if d != "other_asian"]
    asian_names = {"CHEN": {"chinese": 0.05}, "RAHMAN": {"south_asian": 0.002}}
    cols = {"name": list(asian_names), "count": [100, 100]}
    for d in named:
        cols[f"p_name_given_{d}"] = [asian_names[n].get(d, 1e-7) for n in asian_names]
    _write(names.asian_surnames_path(s), pa.table(cols))
    _write(names.asian_firstnames_path(s), pa.table({k: v[:0] for k, v in pa.table(cols).to_pydict().items()}))
    # BLOCK's tract: Asian residents 80% Chinese; the state: evenly mixed.
    detail = {"geo_level": ["tract", "state"], "geoid": [BLOCK[:11], "36"], "asian": [1000.0, 1e6]}
    for d in names.ASIAN_DETAIL:
        detail[f"share_{d}"] = [0.8 if d == "chinese" else 0.2 / 6, 1 / 7]
    _write(census.asian_detail_path(s, "NY"), pa.table(detail))
    return s


def people():
    return pa.table(
        {
            "last": ["GARCIA", "WILLIAMS", "WILLIAMS", "KIM", "WASHINGTON"],
            "first": ["MARIA", "J", "JAMES", None, "DENZEL"],
            "addr": ["100 WEST 104 STREET", "999 WEST 104 STREET", "5 NOWHERE LANE", "1 MAIN ST", None],
            "zip": ["10025", "10025", "10026", "99999", None],
            "geoid": [None, None, None, None, "36061019100"],
        }
    )


def test_geocode_only_levels(store):
    out = ns.score(people(), address="addr", zip="zip", geoid="geoid", states=["NY"], geocode_only=True, store=store)
    assert out.column_names == ["last", "first", "addr", "zip", "geoid", "geo_level", "geo_source"]
    rows = out.select(["geoid", "geo_level", "geo_source"]).to_pylist()
    assert rows == [
        {"geoid": BLOCK, "geo_level": "block", "geo_source": "address"},
        {"geoid": None, "geo_level": "zcta", "geo_source": "zip"},  # out of range -> ZIP
        {"geoid": None, "geo_level": "zcta", "geo_source": "zip"},
        {"geoid": None, "geo_level": "none", "geo_source": "none"},  # not a ZCTA
        {"geoid": "36061019100", "geo_level": "tract", "geo_source": "input"},
    ]


def test_output_can_be_fed_back_in(store):
    kw = dict(address="addr", zip="zip", states=["NY"], geocode_only=True, store=store)
    first = ns.score(people().drop_columns(["geoid"]), **kw)
    again = ns.score(first, geoid="geoid", **kw)
    assert again.column("geoid").to_pylist() == first.column("geoid").to_pylist()
    assert again.column("geo_source").to_pylist()[:2] == ["input", "zip"]  # failed rows retried, fall back again


def test_race_scores(store):
    out = ns.score(
        people(), last="last", first="first", address="addr", zip="zip", geoid="geoid", states=["NY"], store=store
    )
    rows = out.to_pylist()
    for r in rows:
        assert math.isclose(sum(r[f"race_p_{g}"] for g in GROUPS), 1.0)
    garcia, williams_j, williams_james, kim, washington = rows
    assert garcia["race_label"] == "hispanic" and garcia["race_tier"] == "High"
    # Same surname, but James lives in a heavily Black ZCTA.
    assert williams_james["race_p_black"] > williams_j["race_p_black"]
    assert williams_james["race_label"] == "black"
    # Unlisted surname, no geography: the "all other names" row.
    assert kim["race_p_white"] == pytest.approx(0.67)
    # A tract not in the prior table -> geography factor 1; DENZEL isn't on
    # the first-name list -> no first-name evidence either.
    assert washington["race_label"] == "black"


def test_given_name_fallbacks(store):
    """Unlisted names use the "all other names" row; missing names and bare
    initials are no evidence at all."""
    t = pa.table({"last": ["WILLIAMS"] * 4, "first": ["DENZEL", None, "J", ""], "zip": ["10026"] * 4})
    out = ns.score(t, last="last", first="first", zip="zip", states=["NY"], store=store)
    black = out.column("race_p_black").to_pylist()
    assert black[1] == pytest.approx(black[2]) == pytest.approx(black[3])  # no evidence
    assert black[0] > black[1]  # the unlisted-names row leans Black here


def test_middle_name_adds_evidence(store):
    t = pa.table({"last": ["WILLIAMS", "WILLIAMS"], "middle": ["MARIA", None], "zip": ["10026", "10026"]})
    out = ns.score(t, last="last", middle="middle", zip="zip", states=["NY"], store=store)
    hisp = out.column("race_p_hispanic").to_pylist()
    assert hisp[0] > 5 * hisp[1]


def test_tiers_are_plain_probability_cutoffs():
    from namescore.scores import race

    assert race.TIERS == [("High", 0.90), ("Medium", 0.75), ("Low", 0.50)]


def test_race_math_is_bisg(store):
    """P(r | s, place) ∝ P(r | s) × ratio_r, by hand."""
    out = ns.score(
        pa.table({"last": ["WILLIAMS"], "zip": ["10026"]}), last="last", zip="zip", states=["NY"], store=store
    )
    s = _shares(black=47, white=45, hispanic=3, asian=1, native=1, other=3)
    u = {g: s[g] * (3.0 if g == "black" else 0.6) for g in GROUPS}
    z = sum(u.values())
    for g in GROUPS:
        assert out.column(f"race_p_{g}")[0].as_py() == pytest.approx(u[g] / z)


def test_compound_surnames(store):
    t = pa.table({"last": ["De La Rosa", "GARCIA-LOPEZ", "garcía", "WILLIAMS JR"]})
    out = ns.score(t, last="last", geoid="last", states=["NY"], store=store)  # geoid column unusable -> no geography
    labels = out.column("race_label").to_pylist()
    assert labels[:3] == ["hispanic"] * 3
    assert out.column("race_p_black")[3].as_py() == pytest.approx(0.47 / 1.0, rel=0.01)


def test_missing_data_says_what_to_build(tmp_path):
    with pytest.raises(build.MissingData, match="namescore data build --states FL"):
        ns.score(people(), address="addr", zip="zip", states=["FL"], geocode_only=True, store=DataStore(tmp_path))


def test_input_contract_errors(store):
    with pytest.raises(ValueError, match="zip, geoid or lat/lon"):
        ns.score(people(), last="last", geocode_only=True, store=store)
    with pytest.raises(ValueError, match="needs a zip"):
        ns.score(people(), address="addr", geoid="geoid", geocode_only=True, store=store)
    with pytest.raises(ValueError, match="state"):
        ns.score(people(), zip="zip", geocode_only=True, store=store)
    with pytest.raises(ValueError, match="no columns"):
        ns.score(people(), zip="nope", states=["NY"], geocode_only=True, store=store)
    with pytest.raises(ValueError, match="last-name"):
        ns.score(people(), zip="zip", states=["NY"], store=store)
    with pytest.raises(NotImplementedError, match="religion"):
        ns.score(people(), last="last", zip="zip", states=["NY"], scores=["religion"], store=store)


def test_smoothing_keeps_every_group_possible():
    from namescore.data.names import _smooth

    rows = [(100, _shares(black=1)), (10_000, _shares(white=60, black=13, hispanic=17, asian=6, native=1, other=3))]
    out = _smooth(rows)
    assert all(v > 0 for sh in out for v in sh.values())
    assert out[0]["black"] > 0.98  # a common-enough name barely moves
    assert sum(out[0].values()) == pytest.approx(1.0)


# -- lat/lon -----------------------------------------------------------------


def _spatial_available():
    import duckdb

    try:
        duckdb.connect().execute("LOAD spatial")
        return True
    except duckdb.Error:
        return False


needs_spatial = pytest.mark.skipif(not _spatial_available(), reason="DuckDB spatial extension not installed")


@pytest.fixture()
def store_with_shapes(store):
    import duckdb

    path = tiger.block_shapes_path(store, "NY")
    path.parent.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect()
    c.execute("LOAD spatial")

    def box(x0, y0, x1, y1):
        return f"ST_GeomFromText('POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))')"

    # BLOCK is a small box around (-73.97, 40.80); a second block sits just east of it.
    west, east = box(-73.975, 40.795, -73.965, 40.805), box(-73.965, 40.795, -73.955, 40.805)
    c.execute(f"""
        COPY (SELECT '{BLOCK}' AS block_geoid, {west} AS geom UNION ALL SELECT '360610199001000', {east})
        TO '{path}' (FORMAT parquet)
    """)
    return store


@needs_spatial
def test_latlon_places_points_in_blocks(store_with_shapes):
    t = pa.table(
        {
            "last": ["A", "B", "C", "D", "E"],
            "addr": ["100 WEST 104 STREET"] * 5,
            "zip": ["10025"] * 5,
            "lat": ["40.80", "40.80", "10.0", "not a number", None],
            "lon": ["-73.96", "-73.97", "-20.0", "-73.97", None],
        }
    )
    out = ns.score(
        t, address="addr", zip="zip", lat="lat", lon="lon", states=["NY"], geocode_only=True, store=store_with_shapes
    )
    rows = out.select(["geoid", "geo_source"]).to_pylist()
    # East block wins over the address match: coordinates come first.
    assert rows[0] == {"geoid": "360610199001000", "geo_source": "latlon"}
    assert rows[1] == {"geoid": BLOCK, "geo_source": "latlon"}
    # Off the map, unparseable or missing coordinates fall through to the address.
    assert [r["geo_source"] for r in rows[2:]] == ["address", "address", "address"]


@needs_spatial
def test_latlon_needs_block_shapes(store):
    t = pa.table({"lat": [40.8], "lon": [-73.97]})
    with pytest.raises(build.MissingData, match="data build --states NY"):
        ns.score(t, lat="lat", lon="lon", states=["NY"], geocode_only=True, store=store)


def test_lat_without_lon_is_an_error(store):
    with pytest.raises(ValueError, match="both lat and lon"):
        ns.score(pa.table({"lat": [40.8]}), lat="lat", states=["NY"], geocode_only=True, store=store)


# -- review fixes ------------------------------------------------------------


def test_column_names_are_case_insensitive(store):
    t = pa.table({"LAST": ["GARCIA"], "ZIP": ["10025"], "GEOID": [BLOCK]})
    out = ns.score(t, last="last", zip="zip", geoid="geoid", states=["NY"], store=store)
    assert "geoid_1" not in out.column_names
    assert out.column("geoid").to_pylist() == [BLOCK]
    assert out.column("race_label").to_pylist() == ["hispanic"]


def test_reserved_column_name_is_an_error(store):
    with pytest.raises(ValueError, match="_ns_row"):
        ns.score(pa.table({"_ns_row": [1], "zip": ["10025"]}), zip="zip", states=["NY"], geocode_only=True, store=store)


def test_tiger_year_is_honored(store):
    with pytest.raises(build.MissingData, match="NY"):
        ns.score(people(), zip="zip", states=["NY"], geocode_only=True, store=store, tiger_year="2025")


def test_cli_rejects_bad_output_before_running(tmp_path, store):
    from click.testing import CliRunner

    from namescore.cli import main

    src = tmp_path / "in.csv"
    src.write_text("last,zip\nGARCIA,10025\n")
    args = ["--data-dir", str(store.root), "score", str(src), "--zip", "zip", "--states", "NY", "--geocode-only"]
    bad = CliRunner().invoke(main, [*args, "-o", str(tmp_path / "out.xlsx")])
    assert bad.exit_code == 2 and "don't know how to write" in bad.output
    empty = tmp_path / "empty.csv"
    empty.write_text("last,zip\n")
    ok = CliRunner().invoke(main, [*args[:3], str(empty), *args[4:], "-o", str(tmp_path / "out.tsv")])
    assert ok.exit_code == 0, ok.output
    assert "0 rows" in ok.output
    missing = CliRunner().invoke(
        main, [*args[:3], str(tmp_path / "nope.csv"), *args[4:], "-o", str(tmp_path / "o.csv")]
    )
    assert missing.exit_code == 2 and "doesn't exist" in missing.output


# -- language ----------------------------------------------------------------


@pytest.fixture()
def store_with_language(store):
    from namescore.data import pums

    langs = pums.LANGUAGES
    rows = []
    # PUMA 04000 (where BLOCK's tract is): hispanic adults mostly Spanish, more
    # so when older; Chinese-detail adults mostly Chinese and South Asian-detail
    # adults mostly a South Asian language. The state rows are all English.
    for puma, band in [("04000", b) for b in ("18-29", "65+", "all")] + [("state", b) for b in ("18-29", "65+", "all")]:
        row = {"state_fips": "36", "puma": puma, "band": band}
        for g in GROUPS:
            mix = {"english": 1.0}
            if puma != "state" and g == "hispanic":
                mix = {"spanish": 0.9, "english": 0.1} if band == "65+" else {"spanish": 0.5, "english": 0.5}
            for lang in langs:
                row[f"p_{g}_{lang}"] = mix.get(lang, 0.0)
        for d in names.ASIAN_DETAIL:
            mix = {"english": 1.0}
            if puma != "state" and d == "chinese":
                mix = {"chinese": 0.8, "english": 0.2}
            if puma != "state" and d == "south_asian":
                mix = {"south_asian": 0.6, "english": 0.4}
            for lang in langs:
                row[f"p_asian_{d}_{lang}"] = mix.get(lang, 0.0)
        rows.append(row)
    _write(pums.language_prior_path(store, "NY"), pa.Table.from_pylist(rows))
    _write(
        pums.puma_map_path(store, "NY"),
        pa.table({"state_fips": ["36"], "geo_level": ["tract"], "geoid": [BLOCK[:11]], "puma": ["04000"]}),
    )
    return store


def test_language_mixes_group_probabilities(store_with_language):
    t = pa.table({"last": ["GARCIA", "GARCIA", "GARCIA"], "geoid": [BLOCK, BLOCK, None], "age": ["70", "25", "70"]})
    out = ns.score(
        t, last="last", geoid="geoid", age="age", states=["NY"], scores=["language"], store=store_with_language
    )
    assert "race_p_hispanic" not in out.column_names  # race runs internally but only language is output
    old, young, nowhere = out.to_pylist()
    for r in (old, young, nowhere):
        assert sum(
            r[f"language_p_{lang}"] for lang in ("english", "spanish", "chinese", "south_asian", "other")
        ) == pytest.approx(1)
    assert old["language_p_spanish"] > young["language_p_spanish"] > 0.3  # age band matters
    assert old["language_label"] == "spanish"
    assert nowhere["language_p_english"] == pytest.approx(1)  # no place -> the state's row


def test_language_birth_date_formats(store_with_language):
    import datetime

    y = datetime.date.today().year
    t = pa.table(
        {
            "last": ["GARCIA"] * 4,
            "geoid": [BLOCK] * 4,
            "dob": [f"{y - 70}0101", f"{y - 70}-01-01", f"01/01/{y - 70}", f"{y - 25}0101"],
        }
    )
    out = ns.score(
        t, last="last", geoid="geoid", birth_date="dob", states=["NY"], scores=["language"], store=store_with_language
    )
    spanish = out.column("language_p_spanish").to_pylist()
    assert spanish[0] == pytest.approx(spanish[1]) == pytest.approx(spanish[2])
    assert spanish[0] > spanish[3]  # 70 vs 25 years old


def test_language_needs_its_tables(store):
    t = pa.table({"last": ["GARCIA"], "zip": ["10025"]})
    with pytest.raises(build.MissingData, match="NY"):
        ns.score(t, last="last", zip="zip", states=["NY"], scores=["language"], store=store)


def test_age_and_birth_date_are_exclusive(store_with_language):
    t = pa.table({"last": ["A"], "zip": ["10025"], "age": [30], "dob": ["19900101"]})
    with pytest.raises(ValueError, match="not both"):
        ns.score(
            t,
            last="last",
            zip="zip",
            age="age",
            birth_date="dob",
            states=["NY"],
            scores=["language"],
            store=store_with_language,
        )


# -- detailed race level -------------------------------------------------------


def test_race_detail_is_off_by_default(store):
    t = pa.table({"last": ["CHEN"], "geoid": [BLOCK]})
    out = ns.score(t, last="last", geoid="geoid", states=["NY"], store=store)
    assert not [c for c in out.column_names if c.startswith("race_detail")]


def test_race_detail_splits_asian(store):
    t = pa.table({"last": ["CHEN", "RAHMAN", "SMITH"], "geoid": [BLOCK] * 3})
    out = ns.score(t, last="last", geoid="geoid", states=["NY"], race_detail=True, store=store).to_pylist()
    for r in out:
        detail = sum(r[f"race_detail_p_{d}"] for d in names.ASIAN_DETAIL)
        assert detail == pytest.approx(r["race_p_asian"])  # nests inside race_p_asian
    chen, rahman, _ = out
    # Same place (80% Chinese among Asian residents), different names.
    assert chen["race_detail_p_chinese"] > 0.9 * chen["race_p_asian"]
    assert rahman["race_detail_p_south_asian"] > rahman["race_detail_p_chinese"]


def test_language_uses_race_detail(store_with_language):
    t = pa.table({"last": ["CHEN", "RAHMAN"], "geoid": [BLOCK, BLOCK]})
    out = ns.score(t, last="last", geoid="geoid", states=["NY"], scores=["language"], store=store_with_language)
    chen, rahman = out.to_pylist()
    assert chen["language_label"] == "chinese"
    assert rahman["language_p_south_asian"] > rahman["language_p_chinese"]
