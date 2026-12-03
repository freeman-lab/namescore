"""Address-matching rules, on hand-built blockfaces. Cases ported from
turf-tools' tests/test_matching.py so the two implementations stay in step."""

import duckdb
import pytest

from namescore.locate.addressing import tokenize_street_sql
from namescore.locate.matching import address_sql, geocode_table, zip5_sql


class Harness:
    def __init__(self):
        self.conn = duckdb.connect()
        self.conn.execute("CREATE TABLE src (_ns_row BIGINT, address VARCHAR, zip VARCHAR)")
        self.conn.execute("""
            CREATE TABLE bf (
                blockface_id VARCHAR, tiger_line_id VARCHAR, side VARCHAR,
                from_house_num INTEGER, to_house_num INTEGER, house_num_prefix VARCHAR,
                number_type VARCHAR, zip_code VARCHAR, full_name VARCHAR,
                street_tokens_match VARCHAR[], block_geoid VARCHAR, zcta VARCHAR
            )
        """)
        self._n = 0

    def address(self, address, zip="10001"):
        self._n += 1
        self.conn.execute("INSERT INTO src VALUES (?, ?, ?)", [self._n, address, zip])
        return self._n

    def blockface(
        self, bid, name, from_hn, to_hn, *, zip_code="10001", prefix="", number_type=None, tokens=None, block=None
    ):
        if number_type is None:
            number_type = (
                "odd" if from_hn % 2 == 1 and to_hn % 2 == 1 else "even" if from_hn % 2 == to_hn % 2 else "mixed"
            )
        if tokens is None:
            tokens = self.conn.execute(
                f"SELECT {tokenize_street_sql('n')} FROM (SELECT ?::VARCHAR AS n)", [name]
            ).fetchone()[0]
        block = block or f"block-{bid}"
        self.conn.execute(
            "INSERT INTO bf VALUES (?, ?, 'left', ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            [bid, bid.split(":")[0], from_hn, to_hn, prefix, number_type, zip_code, name, tokens, block],
        )

    def run(self):
        out = geocode_table(self.conn, "src", "bf", address_sql(["address"]), zip5_sql("zip"), keep_intermediates=True)
        return {r[0]: r[1:] for r in self.conn.execute(f"SELECT * FROM {out}").fetchall()}

    def candidates(self, row):
        return self.conn.execute(
            "SELECT blockface_id, match_score FROM _ns_candidates WHERE _ns_row = ?", [row]
        ).fetchall()

    def decomposed(self, row):
        return self.conn.execute(
            "SELECT house_number, house_num_prefix, number_type, street_name_tokens"
            " FROM _ns_addresses WHERE _ns_row = ?",
            [row],
        ).fetchone()


@pytest.fixture()
def h():
    return Harness()


class TestDecompose:
    def test_plain(self, h):
        r = h.address("123 BROADWAY")
        h.run()
        assert h.decomposed(r)[:3] == (123, "", "odd")

    def test_queens_hyphen_prefix(self, h):
        r = h.address("34-12 BROADWAY")
        h.run()
        assert h.decomposed(r)[:3] == (12, "34-", "even")

    def test_half_code_dropped_from_street(self, h):
        r = h.address("47 1/2 BROADWAY")
        h.run()
        number, _, _, tokens = h.decomposed(r)
        assert number == 47 and tokens == ["broadway"]

    def test_no_house_number_is_unparsed(self, h):
        a = h.address("BROADWAY")
        b = h.address("123 BROADWAY", zip="")
        out = h.run()
        assert out[a][1] == "unparsed" and out[b][1] == "unparsed"

    def test_fdr_rewrite(self, h):
        a = h.address("100 FDR DRIVE")
        b = h.address("100 FRANKLIN D ROOSEVELT DRIVE")
        h.run()
        assert h.decomposed(a)[3] == h.decomposed(b)[3]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("10001", "10001"), ("10001-1234", "10001"), ("100011234", "10001"), ("2134", "02134"), ("", None), (None, None)],
)
def test_zip5(raw, expected):
    assert duckdb.execute(f"SELECT {zip5_sql('z')} FROM (SELECT ?::VARCHAR AS z)", [raw]).fetchone()[0] == expected


class TestCandidates:
    def test_basic_match_gets_block(self, h):
        r = h.address("100 WEST 42 STREET")
        h.blockface("T1:left", "West 42 Street", 2, 198)
        assert h.run()[r] == ("block-T1:left", "matched", "West 42 Street")

    @pytest.mark.parametrize(
        ("street", "tokens", "matches"),
        [
            ("Beach 149th St", ["beach", "149th", "149", "st", "street", "saint"], False),
            ("Beach 98th St", ["beach", "98th", "98", "st", "street", "saint"], True),
        ],
    )
    def test_street_numbers_must_agree(self, h, street, tokens, matches):
        r = h.address("319 BEACH 98 STREET", zip="11694")
        h.blockface("T1:left", street, 301, 399, zip_code="11694", tokens=tokens)
        assert (h.run()[r][1] == "matched") is matches

    def test_unnumbered_voter_street_not_number_checked(self, h):
        r = h.address("100 FIRST AVENUE")
        h.blockface("T1:left", "1st Ave", 2, 198, tokens=["1st", "1", "first", "ave", "avenue", "av"])
        assert h.run()[r][1] == "matched"

    @pytest.mark.parametrize(
        ("address", "kwargs"),
        [
            ("100 WEST 42 STREET", {"zip_code": "20002"}),  # zip mismatch
            ("999 WEST 42 STREET", {}),  # out of range
            ("101 WEST 42 STREET", {"number_type": "even"}),  # parity mismatch
            ("34-12 WEST 42 STREET", {"prefix": "35-"}),  # hyphen prefix mismatch
            ("100 EAST 1 STREET", {}),  # shares only generic tokens with East 11 Street
            ("100 NORTH BROADWAY", {}),  # opposing cardinals
        ],
    )
    def test_rejections(self, h, address, kwargs):
        r = h.address(address)
        name = {"100 EAST 1 STREET": "East 11 Street", "100 NORTH BROADWAY": "South Broadway"}.get(
            address, "West 42 Street"
        )
        h.blockface("T1:left", name, 2, 198, **kwargs)
        assert h.run()[r][1] == "no_match"

    def test_single_word_street(self, h):
        r = h.address("1650 BROADWAY", zip="10019")
        h.blockface("T1:left", "Broadway", 1600, 1698, zip_code="10019")
        assert h.run()[r][1] == "matched"

    def test_single_word_street_prefers_exact_name(self, h):
        r = h.address("100 BROADWAY")
        h.blockface("T1:left", "E Broadway", 2, 198, tokens=["e", "east", "broadway"])
        h.blockface("T2:left", "Broadway", 2, 198)
        assert h.run()[r][2] == "Broadway"

    def test_single_generic_word_does_not_match(self, h):
        r = h.address("100 LOOP")
        h.blockface("T1:left", "Elm Loop", 2, 198)
        assert h.run()[r][1] == "no_match"

    @pytest.mark.parametrize(
        ("address", "street", "tokens"),
        [
            ("50 MAC DOUGAL STREET", "MacDougal St", ["macdougal", "st", "street", "saint"]),
            ("10 LA GUARDIA PLACE", "LaGuardia Pl", ["laguardia", "pl", "place"]),
        ],
    )
    def test_split_prefix_words_join(self, h, address, street, tokens):
        r = h.address(address)
        h.blockface("T1:left", street, 2, 98, tokens=tokens)
        assert h.run()[r][2] == street

    def test_other_zip_range_on_same_blockface_does_not_count(self, h):
        """One street side, two ranges in different ZIPs: the address's ZIP
        has the side but not its house number, so it doesn't match through
        the neighboring ZIP's range."""
        r = h.address("6179 STATE ROUTE 30", zip="12842")
        h.blockface("T1:right", "State Rte 30", 6001, 6099, zip_code="12842", block="in-zip")
        h.blockface("T1:right", "State Rte 30", 6101, 6199, zip_code="12812", block="other-zip")
        assert h.run()[r][1] == "no_match"

    def test_all_generic_street_matches_via_sentinel(self, h):
        r = h.address("100 WEST DRIVE")
        h.blockface("T1:left", "West Drive", 2, 198)
        assert h.run()[r][1] == "matched"


class TestBestMatch:
    def test_higher_overlap_wins(self, h):
        r = h.address("100 BROADWAY EAST")
        h.blockface("T1:left", "Broadway", 2, 198, tokens=["broadway", "e", "x"])
        h.blockface("T2:left", "Broadway East", 2, 198, tokens=["broadway", "east", "e"])
        assert h.run()[r][0] == "block-T2:left"

    def test_tiebreak_is_deterministic(self, h):
        r = h.address("100 WEST 42 STREET")
        h.blockface("T2:left", "West 42 Street", 2, 198)
        h.blockface("T1:left", "West 42 Street", 2, 198)
        assert h.run()[r][0] == "block-T1:left"

    def test_tie_prefers_name_without_extra_words(self, h):
        r = h.address("30 WEST STREET")
        h.blockface("T1:left", "Little West St", 2, 98, tokens=["little", "west", "w", "st", "street", "saint"])
        h.blockface("T2:left", "West St", 2, 98, tokens=["west", "w", "st", "street", "saint"])
        out = h.run()
        assert len({s for _, s in h.candidates(r)}) == 1, "both streets should tie"
        assert out[r][2] == "West St"

    def test_tie_reads_candidate_name_not_aliases(self, h):
        r = h.address("100 NE 4 AVENUE")
        ave = ["ne", "northeast", "4th", "4", "ave", "avenue", "av"]
        h.blockface("T1:left", "Park Dr", 2, 198, tokens=["park", "dr", "drive", *ave])
        h.blockface("T2:left", "NE 4th Ave", 2, 198, tokens=ave)
        assert h.run()[r][2] == "NE 4th Ave"

    @pytest.mark.parametrize("order", [("wide", "narrow"), ("narrow", "wide")])
    def test_overlapping_ranges_pick_narrower(self, h, order):
        r = h.address("40-10 WEST 42 STREET")
        ranges = {"wide": (1, 99), "narrow": (2, 16)}
        for name in order:
            h.blockface("T1:left", "West 42 Street", *ranges[name], prefix="40-", number_type="mixed", block=name)
        out = h.run()
        assert out[r][0] == "narrow"


def test_batching_by_zip_matches_single_batch(monkeypatch):
    from namescore.locate import matching

    def build():
        h = Harness()
        rows = [h.address(f"{n} WEST 42 STREET", zip=z) for z in ("10001", "10002", "10003") for n in (100, 102, 999)]
        for z in ("10001", "10002", "10003"):
            h.blockface(f"T{z}:left", "West 42 Street", 2, 198, zip_code=z)
        return h, rows

    h1, rows = build()
    single = h1.run()
    monkeypatch.setattr(matching, "BATCH_ROWS", 1)  # one batch per address -> several ZIP batches
    h2, _ = build()
    assert h2.run() == single
    assert [single[r][1] for r in rows].count("matched") == 6


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(10001.0, "10001"), (2134.0, "02134"), (21341234, "02134"), (100011234.0, "10001"), (123456, None)],
)
def test_zip5_numeric_columns(raw, expected):
    """pandas stores a ZIP column with any blank as float; ZIP+4 ints lose zeros."""
    assert duckdb.execute(f"SELECT {zip5_sql('z')} FROM (SELECT ?::DOUBLE AS z)", [raw]).fetchone()[0] == expected


@pytest.mark.parametrize(
    ("raw", "states", "expected"),
    [
        (60750101001001, ["06"], "060750101001001"),  # CA block stored as an integer
        (60750101001001, [], None),  # without knowing the state, 14 digits is no GEOID
        (360610191001000, ["36", "06"], "360610191001000"),
        (6075010100, ["06"], "06075010100"),  # CA tract
        ("36061019100", ["36"], "36061019100"),
    ],
)
def test_geoid_restores_lost_leading_zero(raw, states, expected):
    from namescore.locate import geoid_sql

    assert (
        duckdb.execute(f"SELECT {geoid_sql('g', states)} FROM (SELECT ?::VARCHAR AS g)", [str(raw)]).fetchone()[0]
        == expected
    )
