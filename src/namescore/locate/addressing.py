"""Address-handling primitives: tokenizing, normalizing and comparing
street names.

Ported from turf-tools (apps/data/src/addressing.py, MIT), minus the
OpenStreetMap-specific helpers. Each helper returns a DuckDB SQL fragment that
callers embed in their own queries; the same rules apply to the voter side and
the TIGER side so both converge on the same tokens.

Portions adapted from turf-tools, Copyright (c) 2026 Jeremy Freeman and Ben Packer, MIT License.
"""

import json


def street_rewrite_sql(col: str) -> str:
    """Return a DuckDB SQL expression that lowercases/trims `col` and
    applies all `STREET_REWRITES` patterns in order.

    Use this before tokenizing on any source — voter, TIGER, OSM — so
    every side converges on the same surface form.

    Example::

        SELECT {tokenize_street_sql(street_rewrite_sql("street_name_raw"))} AS tokens
        FROM voters
    """
    expr = f"lower(trim({col}))"
    for pat, rep in STREET_REWRITES:
        pat_sql = pat.replace("'", "''")
        rep_sql = rep.replace("'", "''")
        expr = f"regexp_replace({expr}, '{pat_sql}', '{rep_sql}', 'g')"
    return expr


def ordinal_tokens_sql(tokens_col: str) -> str:
    """SQL fragment: the ordinal form of each bare-number token in a token
    array (`98` → `98th`, `1` → `1st`, `112` → `112th`), for street names
    written without the ordinal ("WEST 127 STREET" vs OSM's "West 127th
    Street")."""
    # The suffix reads the last digits as text, so a number of any length works.
    return (
        f"list_transform(list_filter({tokens_col}, lambda t: regexp_matches(t, '^[0-9]+$')),"
        f" lambda t: t || CASE WHEN regexp_matches(t, '1[123]$') THEN 'th'"
        f" WHEN right(t, 1) = '1' THEN 'st' WHEN right(t, 1) = '2' THEN 'nd'"
        f" WHEN right(t, 1) = '3' THEN 'rd' ELSE 'th' END)"
    )


def tokenize_street_sql(col: str) -> str:
    """Return a DuckDB SQL expression that tokenizes a street-name column.

    Produces a sorted, deduplicated array of lowercase alphanumeric tokens.
    `lower(trim(col))` is materialized three times in the source SQL
    (split on non-alphanumerics, then extract bare digit runs, then
    extract bare letter runs) so unusual punctuation, embedded numerics,
    and run-on letter sequences each get their own bite.

    Caller is responsible for any pre-rewrites (e.g. applying
    `STREET_REWRITES` before tokenizing) — wrap `col` in the rewrite
    expression first.

    Example::

        SELECT {tokenize_street_sql("street_name_raw")} AS tokens
        FROM voters
    """
    return (
        f"list_distinct(list_sort(list_filter("
        f"  list_concat("
        f"    list_concat("
        f"      regexp_split_to_array(lower(trim({col})), '[^a-z0-9]+'),"
        f"      regexp_extract_all(lower(trim({col})), '[0-9]+')"
        f"    ),"
        f"    regexp_extract_all(lower(trim({col})), '\\b[a-z]+')"
        f"  ),"
        f"  lambda x: length(x) > 0"
        f")))"
    )


# Tokens that don't identify a street — directionals, street-type suffixes,
# and generic words. Two streets sharing only these tokens (e.g. "East 1
# Street" and "East 11 Street" both share `east, street`) are NOT the same
# street, so candidate filtering requires at least one *non*-generic token
# in the overlap.
GENERIC_STREET_TOKENS: list[str] = [
    "e",
    "east",
    "w",
    "west",
    "n",
    "north",
    "s",
    "south",
    "ne",
    "northeast",
    "nw",
    "northwest",
    "se",
    "southeast",
    "sw",
    "southwest",
    "st",
    "street",
    "ave",
    "avenue",
    "av",
    "rd",
    "road",
    "dr",
    "drive",
    "pl",
    "place",
    "ct",
    "court",
    "ln",
    "lane",
    "blvd",
    "boulevard",
    "sq",
    "square",
    "ter",
    "terrace",
    "way",
    "mews",
    "saint",
    "pkwy",
    "parkway",
    "expy",
    "expressway",
    "hwy",
    "highway",
    "cir",
    "circle",
    "loop",
    "run",
    "walk",
    "trail",
    "path",
    "alley",
    "aly",
    "crescent",
    "cres",
]


# Each inner list is a group of tokens that should be treated as equivalent
# when matching voter address strings against TIGER blockface street names.
# Materialized into the `address_tokens` table by `tiger.address_tokens`.
EQUIVALENT_TOKEN_GROUPS: list[list[str]] = [
    # Cardinal directions
    ["n", "north"],
    ["s", "south"],
    ["e", "east"],
    ["w", "west"],
    ["ne", "northeast"],
    ["nw", "northwest"],
    ["se", "southeast"],
    ["sw", "southwest"],
    ["st", "street", "saint"],
    ["ave", "avenue", "av"],
    ["rd", "road"],
    ["dr", "drive"],
    ["ln", "lane"],
    ["ct", "court"],
    ["pl", "place"],
    ["blvd", "boulevard"],
    ["pkwy", "parkway"],
    ["expy", "expressway"],
    ["hwy", "highway"],
    ["cir", "circle"],
    ["ter", "terrace"],
    ["way"],
    ["sq", "square"],
    ["loop"],
    ["run"],
    ["walk"],
    ["trail"],
    ["path"],
    ["alley", "aly"],
    ["crescent", "cres"],
    ["bend"],
    ["grove"],
    ["hill"],
    ["ridge"],
    ["valley"],
    ["park"],
    ["gardens", "gdns"],
    ["heights", "hts"],
    ["ft", "fort"],
    ["mt", "mount"],
    ["apt", "apartment"],
    ["unit"],
    ["ste", "suite"],
    ["fl", "floor"],
    ["bldg", "building"],
    ["1st", "first"],
    ["2nd", "second"],
    ["3rd", "third"],
    ["4th", "fourth"],
    ["5th", "fifth"],
    ["6th", "sixth"],
    ["7th", "seventh"],
    ["8th", "eighth"],
    ["9th", "ninth"],
    ["10th", "tenth"],
    ["11th", "eleventh"],
    ["12th", "twelfth"],
    ["13th", "thirteenth"],
    ["14th", "fourteenth"],
    ["15th", "fifteenth"],
    ["16th", "sixteenth"],
    ["17th", "seventeenth"],
    ["18th", "eighteenth"],
    ["19th", "nineteenth"],
    ["20th", "twentieth"],
    ["21st", "twenty-first"],
    ["22nd", "twenty-second"],
    ["23rd", "twenty-third"],
    ["30th", "thirtieth"],
    ["40th", "fortieth"],
    ["50th", "fiftieth"],
    ["60th", "sixtieth"],
    ["70th", "seventieth"],
    ["80th", "eightieth"],
    ["90th", "ninetieth"],
    ["100th", "one-hundredth"],
]


# Phrase-level regex rewrites applied to street strings before tokenization.
# Convention: normalize toward TIGER's surface form so all sources (OSM,
# voter file) converge on the same tokens after `tokenize_street_sql`.
#
# Add an entry when you see voters falling back to `tiger_only` or
# `osm_only` on a specific named street where multiple spellings exist
# (FDR / Franklin D Roosevelt / F D R; JFK / John F Kennedy; etc.).
STREET_REWRITES: list[tuple[str, str]] = [
    # FDR Drive: OSM uses "FDR Drive", "Fdr Drive Service Road West/East";
    # rare full-name variants "Franklin D Roosevelt Drive" / "Franklin
    # Delano Roosevelt Drive" also collapse to the same form.
    (r"\bfdr\b", "f d r"),
    (r"\bfranklin\s+d(?:elano)?\s+roosevelt\b", "f d r"),
]


def address_tokens_table_sql(name: str) -> str:
    """SQL creating a temp table *name* with one row per equivalency group
    (column ``equivalent_tokens VARCHAR[]``)."""
    groups = json.dumps(EQUIVALENT_TOKEN_GROUPS).replace("'", "''")
    return (
        f"CREATE OR REPLACE TEMP TABLE {name} AS "
        f"SELECT json_extract(value, '$')::VARCHAR[] AS equivalent_tokens FROM json_each('{groups}')"
    )


def generic_tokens_sql() -> str:
    """`GENERIC_STREET_TOKENS` as a SQL list literal."""
    return "[" + ", ".join(f"'{t}'" for t in GENERIC_STREET_TOKENS) + "]"
