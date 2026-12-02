# namescore

An open source Python package for deriving scores for race / ethnicity, language, and religion, inferred from
names and addresses.

Work in progress. Race / ethnicity works end to end. Language and religion coming.

## Usage

Using the CLI, first do a one-time `build` to fetch the necessary Census data:

```sh
uv run namescore data build --state NY
```

Then run `score` on a file (in this case, a state voter file), mapping the column names as needed:
```sh
uv run namescore score voters.parquet -o scored.parquet \
    --last LASTNAME --first FIRSTNAME \
    --address RADDNUMBER,RPREDIRECTION,RSTREETNAME,RPOSTDIRECTION --zip RZIP5 --state NY
```

To do the same thing in Python:

```python
import namescore as ns
out = ns.score(df, last="LASTNAME", address=["RADDNUMBER", "RSTREETNAME"], zip="RZIP5", states=["NY"])
```

The input can be any table: pandas, polars or Arrow in Python; CSV or parquet via the CLI. Column options name the input's columns. 

A `last` plus a `zip`, `geoid`, or `lat` and `lon` is required, along with `--state` (or `states` in Python) for any location. Everything else is optional.

## Pipeline

The overall flow is to locate the input and then score using a combination of name and location.

### Locate

Location uses the finest geography that its input supports:

- `geoid` is a census GEOID you already have (block, block group, tract or
   county) and will be used as is.
- `lat` and `lon` will be used by finding the 2020 census block each point falls in.
- `address` and `zip` will be geocoded using Census TIGER/Line address ranges.
- `zip` will use the ZIP's ZCTA, when it is one.


The result of geocoding is a `geoid`, a `geo_level` (block / block_group / tract / county / zcta /
none) and a `geo_source` (input / latlon / address / zip / none). That output can be fed back in with `--geoid geoid`, which skips
geocoding on later runs. Rows that failed to geocode are retried. The `--geocode-only` option runs just this step.

The address-matching rules are ported from turf-tools' voter-file pipeline
(MIT).

### Score

For race scoring, we use the Bayesian Improved Surname Geocoding (BISG) algorithm, which relies on two key pieces of information for each of six groups (white, black, hispanic, asian, native, other). First, the frequency of surnames, first names, and middle names across groups. Second, the frequency of races from the Census in a given location. Combining them using Bayes rule gives us probabilities over race for a given name and location.

The result is `race_p_<group>` (summing to 1), `race_label` (most likely group) and
`race_tier`. Tiers are simple cut-offs on the label's probability: `High` ≥ 90%, `Medium` ≥ 75%, `Low` ≥ 50%, otherwise `Very Low`. Probabilities should be used to estimate group totals (by summing); labels and tiers should be used to build lists.

### Language

Coming soon.

### Religion

Coming soon.

## Data

`namescore data build --state NY` fetches everything that scoring needs: the national
name lists, plus that state's TIGER data and census blocks. It's the only
thing that downloads. Scoring fails with
the build command to run if something is missing. Downloads and built tables
live in `$NAMESCORE_DATA_DIR`, or the platform's user data folder if that isn't set (e.g. `~/Library/Application Support/namescore` on macOS). Every
download's SHA-256 is recorded in `lock.json`, and a built table is rebuilt
only when its inputs or build step change. `namescore data status` shows
what's there.

Here are all the data sources currently used.

| Source | Used for | License |
|---|---|---|
| Census 2010 surnames | P(group given surname) | public domain |
| Rosenman, Olivella & Imai (2023), v9 | P(first / middle name given group) | CC0 |
| 2020 P.L. 94-171 table P4 (blocks) | neighborhood composition | public domain |
| TIGER/Line ADDRFEAT + FACES | address → block, block → ZCTA | public domain |
| TIGER/Line TABBLOCK20 | lat/lon → block | public domain |

## Resources

`data build` also installs DuckDB's spatial extension (into DuckDB's own
extension cache), which lat/lon input uses. DuckDB memory is capped at 2GB by default (`--memory-limit` or
`NAMESCORE_MEMORY_LIMIT`), and it spills to a temp directory past that.
