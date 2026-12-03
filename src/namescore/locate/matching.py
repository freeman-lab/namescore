"""Match addresses to TIGER blockfaces and read off their census block.

Ported from turf-tools (apps/data/src/dags/matching.py, MIT). What's dropped
is everything downstream of the match (coordinates, OSM refinement), since a
census block is all scoring needs. Three changes to the matching rules: a
single-word street ("BROADWAY") needs only one shared word, short prefix words
are also tried joined ("MAC DOUGAL" -> MACDOUGAL), and a candidate's address
range must be in the address's own ZIP (see `candidates`). turf-tools gets the
first two from its OpenStreetMap fallback instead.

All work happens in temp tables on one DuckDB connection::

    <source> ─► _ns_addresses ─► _ns_candidates ─► _ns_best ─► _ns_geocoded
                                      ▲
    <blockfaces> ─────────────────────┘

`<source>` must have an integer ``_ns_row`` key plus whatever columns the
address and ZIP SQL expressions read.

Portions adapted from turf-tools, Copyright (c) 2026 Jeremy Freeman and Ben Packer, MIT License.
"""

from __future__ import annotations

import math

import duckdb

from namescore import engine
from namescore.locate.addressing import (
    address_tokens_table_sql,
    generic_tokens_sql,
    ordinal_tokens_sql,
    street_rewrite_sql,
    tokenize_street_sql,
)

# Join key that pairs all-generic voter streets ("WEST DRIVE") with every
# blockface in their (zip, parity, prefix, range) partition. No real token
# starts with "__".
_SENTINEL = "__all_generic__"

# Addresses matched per batch (see `geocode_table`).
BATCH_ROWS = 1_000_000


def zip5_sql(col: str) -> str:
    """Normalize a ZIP column to 5 digits: drop non-digits and any ZIP+4, and
    restore leading zeros lost to numeric parsing ("2134" -> "02134", ZIP+4
    "21341234" -> "02134"). A float's trailing ".0" (pandas stores a ZIP
    column with any blank as float) is dropped first, so 10001.0 -> "10001"."""
    text = f"regexp_replace(trim(CAST({col} AS VARCHAR)), '\\.0+$', '')"
    digits = f"regexp_replace({text}, '[^0-9]', '', 'g')"
    return (
        f"CASE WHEN length({digits}) IN (9, 5) THEN left({digits}, 5)"
        f" WHEN length({digits}) BETWEEN 7 AND 8 THEN left(lpad({digits}, 9, '0'), 5)"
        f" WHEN length({digits}) BETWEEN 3 AND 4 THEN lpad({digits}, 5, '0')"
        f" ELSE NULL END"
    )


def address_sql(columns: list[str]) -> str:
    """Join one or more address-part columns with single spaces, skipping blanks."""
    parts = ", ".join(f"nullif(trim(CAST({c} AS VARCHAR)), '')" for c in columns)
    return f"concat_ws(' ', {parts})"


def decompose(conn: duckdb.DuckDBPyConnection, source: str, address_expr: str, zip_expr: str) -> None:
    """Parse each address into house number, prefix, street tokens and parity.

    "34-12 BROADWAY" -> prefix "34-", number 12. A "1/2" half code after the
    house number is dropped so its digits aren't read as street tokens.
    """
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_addresses AS
        WITH raw AS (
            SELECT _ns_row,
                   regexp_replace(trim({address_expr}), '\\s+', ' ', 'g') AS line_1,
                   {zip_expr} AS zip5
            FROM {source}
        ),
        cleaned AS (
            SELECT _ns_row, zip5,
                   trim(regexp_replace(line_1, '^(\\S+) [0-9]/[0-9] ', '\\1 ')) AS address_line_1
            FROM raw
        ),
        parsed AS (
            SELECT _ns_row, zip5,
                CASE
                    WHEN regexp_extract(regexp_extract(address_line_1, '^([^\\s]+)'), '(\\d+)$') != ''
                    THEN regexp_replace(regexp_extract(address_line_1, '^([^\\s]+)'), '\\d+$', '')
                    ELSE ''
                END AS house_num_prefix,
                TRY_CAST(regexp_extract(regexp_extract(address_line_1, '^([^\\s]+)'), '(\\d+)$') AS INTEGER)
                    AS house_number,
                trim(substr(address_line_1, length(regexp_extract(address_line_1, '^\\S+')) + 1))
                    AS street_name_raw
            FROM cleaned
        )
        , words AS (
            SELECT *,
                list_filter(regexp_split_to_array({street_rewrite_sql("street_name_raw")}, '[^a-z0-9]+'),
                            lambda w: length(w) > 0) AS words
            FROM parsed
            WHERE house_number IS NOT NULL AND zip5 IS NOT NULL
        )
        SELECT
            _ns_row, zip5, house_number, house_num_prefix, street_name_raw,
            -- Plus the joined form of a short non-generic word and the next
            -- one ("mac dougal" -> "macdougal", "la guardia" -> "laguardia"),
            -- which TIGER writes as one word.
            list_distinct(list_sort(list_concat(
                {tokenize_street_sql(street_rewrite_sql("street_name_raw"))},
                list_filter(
                    list_transform(range(1, len(words)), lambda i:
                        CASE WHEN regexp_matches(words[i], '^[a-z]{{1,3}}$')
                              AND NOT list_contains({generic_tokens_sql()}, words[i])
                              AND regexp_matches(words[i + 1], '^[a-z]+$')
                             THEN words[i] || words[i + 1] END),
                    lambda x: x IS NOT NULL)
            ))) AS street_name_tokens,
            CASE WHEN house_number % 2 = 1 THEN 'odd' ELSE 'even' END AS number_type
        FROM words
    """)


def candidates(conn: duckdb.DuckDBPyConnection, blockfaces: str, addresses: str = "_ns_addresses") -> None:
    """Every blockface each address could be on.

    All must hold: same ZIP; compatible parity; same house-number prefix;
    house number within the range; at least 2 shared street tokens (1 for a
    single-word street like "BROADWAY") with at least one distinctive
    (non-generic) one unless the address has none; no
    opposing cardinals (N vs S, E vs W); and when both street names carry a
    number, they share one ("Beach 98 St" never matches "Beach 149th St").

    Implemented as an inverted-index join on (zip, distinctive token) so the
    hash join only emits plausible pairs; the remaining checks run on that
    much smaller set.
    """
    generic = generic_tokens_sql()
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_persons_for_match AS
        SELECT
            _ns_row, zip5, number_type, house_num_prefix, house_number, street_name_tokens,
            list_filter(street_name_tokens, lambda t: NOT list_contains({generic}, t)) AS distinctive_tokens,
            list_filter(street_name_tokens, lambda t: regexp_matches(t, '^[0-9]+$'))  AS street_numbers,
            (list_contains(street_name_tokens, 'n') OR list_contains(street_name_tokens, 'north')) AS has_n,
            (list_contains(street_name_tokens, 's') OR list_contains(street_name_tokens, 'south')) AS has_s,
            (list_contains(street_name_tokens, 'e') OR list_contains(street_name_tokens, 'east'))  AS has_e,
            (list_contains(street_name_tokens, 'w') OR list_contains(street_name_tokens, 'west'))  AS has_w
        FROM {addresses}
    """)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_blockfaces_for_match AS
        SELECT
            blockface_id, from_house_num, to_house_num, house_num_prefix, full_name,
            zip_code, number_type, street_tokens_match, block_geoid,
            list_filter(street_tokens_match, lambda t: NOT list_contains({generic}, t)) AS distinctive_tokens,
            list_filter(street_tokens_match, lambda t: regexp_matches(t, '^[0-9]+$'))  AS street_numbers,
            list_contains(street_tokens_match, 'n') AS has_n,
            list_contains(street_tokens_match, 's') AS has_s,
            list_contains(street_tokens_match, 'e') AS has_e,
            list_contains(street_tokens_match, 'w') AS has_w
        FROM {blockfaces}
        WHERE zip_code IN (SELECT DISTINCT zip5 FROM _ns_persons_for_match)
    """)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_voter_index AS
        SELECT _ns_row, zip5, number_type, house_num_prefix, house_number, t AS dtoken
        FROM _ns_persons_for_match,
             UNNEST(CASE WHEN len(distinctive_tokens) = 0 THEN ['{_SENTINEL}'] ELSE distinctive_tokens END) AS u(t)
    """)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_blockface_index AS
        SELECT blockface_id, zip_code, number_type, house_num_prefix, from_house_num, to_house_num, t AS dtoken
        FROM _ns_blockfaces_for_match, UNNEST(list_concat(distinctive_tokens, ['{_SENTINEL}'])) AS u(t)
    """)
    conn.execute("""
        CREATE OR REPLACE TEMP TABLE _ns_candidate_pairs AS
        SELECT DISTINCT v._ns_row, b.blockface_id
        FROM _ns_voter_index v
        JOIN _ns_blockface_index b
          ON b.zip_code = v.zip5
         AND b.dtoken = v.dtoken
         AND b.number_type IN (v.number_type, 'mixed')
         AND COALESCE(b.house_num_prefix, '') = COALESCE(v.house_num_prefix, '')
         AND (v.house_number BETWEEN b.from_house_num AND b.to_house_num
              OR v.house_number BETWEEN b.to_house_num AND b.from_house_num)
    """)
    # Hydrate pairs in two single-key joins. Written as one three-way join,
    # the optimizer can pair persons with blockfaces on the range/token
    # predicates first (a near cross product) and only then narrow to pairs.
    conn.execute("""
        CREATE OR REPLACE TEMP TABLE _ns_pairs_hydrated AS
        SELECT c._ns_row, b.*
        FROM _ns_candidate_pairs c
        JOIN _ns_blockfaces_for_match b ON b.blockface_id = c.blockface_id
    """)
    # Re-apply the pair predicate on the hydrated rows: one blockface_id can
    # carry several address ranges, possibly in different ZIPs, and only a
    # range in the address's ZIP that contains its house number counts.
    conn.execute("""
        CREATE OR REPLACE TEMP TABLE _ns_candidates AS
        SELECT
            p._ns_row, b.blockface_id, b.from_house_num, b.to_house_num, b.house_num_prefix,
            b.full_name, b.block_geoid,
            len(list_intersect(p.street_name_tokens, b.street_tokens_match)) AS match_score
        FROM _ns_pairs_hydrated b
        JOIN _ns_persons_for_match p ON p._ns_row = b._ns_row
        -- Two shared words, or one for a single-word street ("BROADWAY", "BOWERY").
        WHERE len(list_intersect(p.street_name_tokens, b.street_tokens_match))
              >= CASE WHEN len(p.street_name_tokens) = 1 AND len(p.distinctive_tokens) = 1 THEN 1 ELSE 2 END
          AND NOT ((p.has_n AND b.has_s) OR (p.has_s AND b.has_n) OR (p.has_e AND b.has_w) OR (p.has_w AND b.has_e))
          AND NOT (len(p.street_numbers) > 0 AND len(b.street_numbers) > 0
                   AND NOT list_has_any(p.street_numbers, b.street_numbers))
          AND b.zip_code = p.zip5
          AND b.number_type IN (p.number_type, 'mixed')
          AND COALESCE(b.house_num_prefix, '') = COALESCE(p.house_num_prefix, '')
          AND (p.house_number BETWEEN b.from_house_num AND b.to_house_num
               OR p.house_number BETWEEN b.to_house_num AND b.from_house_num)
    """)


def best_match(conn: duckdb.DuckDBPyConnection, addresses: str = "_ns_addresses") -> None:
    """Pick one blockface per address.

    Highest token overlap wins. A tie between different street names goes to
    the name that best matches what was written: the address's words it
    contains, minus its words the address didn't have ("West St" over
    "Little West St" for "WEST STREET"). Then deterministic tiebreaks:
    blockface_id, name, narrower range, range itself.
    """
    if not conn.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = '_ns_address_tokens' AND temporary"
    ).fetchone()[0]:
        conn.execute(address_tokens_table_sql("_ns_address_tokens"))
    conn.execute("""
        CREATE OR REPLACE TEMP TABLE _ns_tied_names AS
        WITH best AS (SELECT _ns_row, max(match_score) AS best FROM _ns_candidates GROUP BY _ns_row),
        top AS (
            SELECT DISTINCT c._ns_row, c.full_name
            FROM _ns_candidates c JOIN best b ON b._ns_row = c._ns_row AND c.match_score = b.best
        ),
        tied AS (SELECT _ns_row FROM top GROUP BY _ns_row HAVING count(full_name) > 1)
        SELECT t._ns_row, t.full_name FROM top t JOIN tied USING (_ns_row)
    """)
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_tied_name_scores AS
        WITH voters AS (
            SELECT a._ns_row, a.street_name_tokens AS words,
                   list_distinct(list_concat(a.street_name_tokens, {ordinal_tokens_sql("a.street_name_tokens")})) AS raw
            FROM {addresses} a
            WHERE a._ns_row IN (SELECT _ns_row FROM _ns_tied_names)
        ),
        voter_extras AS (
            SELECT v._ns_row, flatten(list(t.equivalent_tokens)) AS extra
            FROM voters v JOIN _ns_address_tokens t ON len(list_intersect(v.raw, t.equivalent_tokens)) > 0
            GROUP BY v._ns_row
        ),
        names AS (
            SELECT name, {tokenize_street_sql(street_rewrite_sql("name"))} AS raw
            FROM (SELECT DISTINCT full_name AS name FROM _ns_tied_names)
        ),
        name_extras AS (
            SELECT n.name, flatten(list(t.equivalent_tokens)) AS extra
            FROM names n JOIN _ns_address_tokens t ON len(list_intersect(n.raw, t.equivalent_tokens)) > 0
            GROUP BY n.name
        )
        SELECT tn._ns_row, tn.full_name,
               len(list_filter(v.words, lambda w: list_contains(list_concat(n.raw, COALESCE(ne.extra, [])), w)))
             - len(list_filter(n.raw, lambda w: NOT list_contains(list_concat(v.raw, COALESCE(ve.extra, [])), w)))
               AS name_score
        FROM _ns_tied_names tn
        JOIN voters v USING (_ns_row)
        LEFT JOIN voter_extras ve USING (_ns_row)
        JOIN names n ON n.name = tn.full_name
        LEFT JOIN name_extras ne ON ne.name = tn.full_name
    """)
    conn.execute("""
        CREATE OR REPLACE TEMP TABLE _ns_best AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT c.*,
                ROW_NUMBER() OVER (
                    PARTITION BY c._ns_row
                    ORDER BY c.match_score DESC, COALESCE(ns.name_score, 0) DESC,
                             c.blockface_id, c.full_name,
                             abs(c.to_house_num - c.from_house_num),
                             COALESCE(c.house_num_prefix, ''), c.from_house_num, c.to_house_num
                ) AS rn
            FROM _ns_candidates c
            LEFT JOIN _ns_tied_name_scores ns ON ns._ns_row = c._ns_row AND ns.full_name = c.full_name
        ) WHERE rn = 1
    """)


def geocode_table(
    conn: duckdb.DuckDBPyConnection,
    source: str,
    blockfaces: str,
    address_expr: str,
    zip_expr: str,
    keep_intermediates: bool = False,
) -> str:
    """Run the full match; returns the name of a temp table with one row per
    ``_ns_row`` of *source*: ``block_geoid``, ``geocode_status``, ``geocode_street``.

    Status: ``matched``; ``no_match`` (parsed, no blockface qualified);
    ``unparsed`` (no house number or ZIP); ``no_block`` (matched a segment
    whose face has no census block on file, e.g. across a state line).
    """
    decompose(conn, source, address_expr, zip_expr)
    # Matching never crosses a ZIP, so ZIPs are split into batches that are
    # matched independently. Memory then scales with the batch, not the input.
    n_rows = conn.execute("SELECT count(*) FROM _ns_addresses").fetchone()[0]
    n_batches = max(1, math.ceil(n_rows / BATCH_ROWS))
    conn.execute(address_tokens_table_sql("_ns_address_tokens"))
    for i in range(n_batches):
        conn.execute(f"""
            CREATE OR REPLACE TEMP VIEW _ns_addresses_batch AS
            SELECT * FROM _ns_addresses WHERE hash(zip5) % {n_batches} = {i}
        """)
        candidates(conn, blockfaces, "_ns_addresses_batch")
        best_match(conn, "_ns_addresses_batch")
        if i == 0:
            conn.execute("CREATE OR REPLACE TEMP TABLE _ns_best_all AS SELECT * FROM _ns_best")
        else:
            conn.execute("INSERT INTO _ns_best_all SELECT * FROM _ns_best")
    conn.execute(f"""
        CREATE OR REPLACE TEMP TABLE _ns_geocoded AS
        SELECT
            s._ns_row,
            b.block_geoid,
            CASE
                WHEN a._ns_row IS NULL THEN 'unparsed'
                WHEN b._ns_row IS NULL THEN 'no_match'
                WHEN b.block_geoid IS NULL THEN 'no_block'
                ELSE 'matched'
            END AS geocode_status,
            b.full_name AS geocode_street
        FROM (SELECT _ns_row FROM {source}) s
        LEFT JOIN _ns_addresses a USING (_ns_row)
        LEFT JOIN _ns_best_all b USING (_ns_row)
    """)
    if not keep_intermediates:
        engine.drop(
            conn,
            "_ns_addresses",
            "_ns_addresses_batch",
            "_ns_persons_for_match",
            "_ns_blockfaces_for_match",
            "_ns_voter_index",
            "_ns_blockface_index",
            "_ns_candidate_pairs",
            "_ns_pairs_hydrated",
            "_ns_candidates",
            "_ns_tied_names",
            "_ns_tied_name_scores",
            "_ns_best",
            "_ns_best_all",
        )
    return "_ns_geocoded"
