# namescore

An open source Python package for deriving scores for race / ethnicity, language, and religion, inferred from names and addresses.

Work in progress. Race / ethnicity and language work end to end. Religion coming.

## Usage

Using the CLI, first do a one-time `build` to fetch the necessary Census data:

```sh
uv run namescore data build --states NY
```

Then run `score` on a file (in this case, a state voter file), mapping the column names as needed:

```sh
uv run namescore score voters.parquet -o scored.parquet \
    --last LASTNAME --first FIRSTNAME \
    --address RADDNUMBER,RPREDIRECTION,RSTREETNAME,RPOSTDIRECTION --zip RZIP5 --states NY
```

To do the same thing in Python:

```python
import namescore as ns
out = ns.score(df, last="LASTNAME", address=["RADDNUMBER", "RSTREETNAME"], zip="RZIP5", states=["NY"])
```

The input can be any table: pandas, polars or Arrow in Python; CSV or parquet via the CLI. Column options name the input's columns. The output contains all input columns, in the same row order, plus the added location and score columns.

Each row needs a `last` name plus some location: a `zip`, a `geoid`, or `lat` and `lon`. You also need to specify the state(s) with `--states` (e.g. `--states NY` or `--states NY,NJ`; `states=[...]` in Python), in order to source the correct reference data. Each state needs to be built first with `data build`.

By default `score` computes the race score. Use `--scores` (or `scores=[...]` in Python) to choose: `race`, `language`, or `race,language` for both. For language, also pass `--birth-date` (or `--age`).

## Pipeline

The overall flow is to locate the input and then score using a combination of name and location.

### Locate

Location uses the finest geography that its input supports:

- `geoid` is a census GEOID you already have (block, block group, tract or county) and will be used as is.
- `lat` and `lon` will be used by finding the 2020 census block each point falls in.
- `address` and `zip` will be geocoded using Census TIGER/Line address ranges.
- `zip` will use the ZIP's ZCTA, when it is one.

The result of geocoding is a `geoid`, a `geo_level` (block / block_group / tract / county / zcta / none) and a `geo_source` (input / latlon / address / zip / none). That output can be fed back in with `--geoid geoid`, which skips geocoding on later runs. Rows that failed to geocode are retried. The `--geocode-only` option runs just this step.

The address-matching rules are ported from the voter-file geocoding pipeline from [Turf Tools](https://github.com/turf-tools/turf-tools) (MIT).

### Race

For race scoring (we're using race and ethnicity interchangeably), we use the Bayesian Improved Surname Geocoding (BISG) algorithm. It relies on two key pieces of information for each of six groups (white, black, hispanic, asian, native, other):

- The frequency of surnames, first names, and middle names across groups.
- The frequency of races from the Census in a given location.

Combining these two frequencies using Bayes rule gives us probabilities over race for a given name and location. Intuitively, if you know someone's name and location, you could simply look up how common their name is among different racial groups, but you also want to adjust that estimate by the actual density of those racial groups in their exact location. Putting the two pieces together gives a fairly good estimate of their race.

The result is `race_p_<group>` (summing to 1), `race_label` (most likely group) and `race_tier`. Tiers are simple cut-offs on the label's probability: `High` ≥ 90%, `Medium` ≥ 75%, `Low` ≥ 50%, otherwise `Very Low`. Probabilities should be used to estimate group totals (by summing); labels and tiers should be used to build lists.

The six top-level groups we're using follow the 2024 Federal minimum categories up to what current data allows: Middle Eastern / North African is included in White and Native Hawaiian / Pacific Islander in Asian, because none of the name or census sources separate them yet.

The race score also has a detailed level within the Asian category, separating South Asian, Chinese, Korean, Vietnamese, Filipino, Japanese, and other Asian. These estimates use Asian-specific name lists from Lin et al. (2025), and the mix of Asian groups in each tract. It's off by default; pass `--race-detail` (or `race_detail=True`) to add `race_detail_p_<group>` columns, which sum to `race_p_asian`.

We validated the method using the Florida voter file, which includes self-reported race. Data from Florida (as well as from five other states) was used to derive the frequency tables in Rosenman, Olivella & Imai (2023) that we rely on, but we can evaluate on the ~3M Florida voters who registered after those tables were assembled. Overall accuracy (defined as the fraction of people actually in a group labeled "High") is 92.7%. Accuracy by group is: 93.9% (White), 91.9% (Black), 91.3% (Hispanic), 82.2% (Asian), 25.3% (Native), and 30.2% (Other). These results, including the fact that Native and Other are not clearly identifiable from names, match published BISG evaluations.

### Language

For language scoring, we estimate the language each person speaks at home: English only, Spanish, Chinese, South Asian, or other. The approach here is not published as such, but follows a similar pattern to BISG. We combine the race score's group probabilities (including the detailed Asian sub-groups) with how often adult citizens of each group, age band, and area speak each language at home, from ACS microdata (PUMS). Pass `--scores race,language` (or `scores=["race", "language"]`), plus `--age` or `--birth-date` if you have them, since language spoken at home per group varies substantially across age groups.

The result is `language_p_<language>` (summing to 1), `language_label`, and `language_tier`, with the same cut-offs as race.

Names only enter through the race groups, so within a group (e.g. Hispanic voters of the same age and area) everyone gets the same estimated language. If additional data becomes available specifically estimating language spoken at home by name (conditional on race, age, and location being the same), we could incorporate it for one or more languages.

For validation, we are not aware of public data with the name, location, and language spoken at home for individuals, but we can do an internal validation using Census tract data. The ACS publishes language spoken at home for adult citizens at the tract level, which is finer than the regions used for our model (the Public Use Microdata Area or PUMA). So we can use our model, based only on PUMA-level language data, to estimate language for each tract's registered voters, and then compare to the tract-level figures. Across 5,207 tracts in New York State, predicted totals match closely (Spanish 12.0% vs 11.8% in the ACS; English only 73.9% vs 74.6%), and correlations across tracts are stronger than if we used a single average across each PUMA (Spanish 0.94 vs 0.82; English only 0.94 vs 0.87). The caveat is that this is only validating totals, and in some ways it's a second validation of the fine-scale race model, as opposed to specifically validating language estimates.

### Religion

Coming soon.

## Data

`namescore data build --states NY` fetches everything that scoring needs: the national name lists, plus that state's TIGER data, census blocks, and ACS tables. It's the only thing that downloads. Scoring fails with the build command to run if something is missing. Downloads and built tables live in `$NAMESCORE_DATA_DIR`, or the platform's user data folder if that isn't set (e.g. `~/Library/Application Support/namescore` on macOS). Every download's SHA-256 is recorded in `lock.json`, and a built table is rebuilt only when its inputs or build step change. `namescore data status` shows what's there.

Here are all the data sources currently used.

| Source | Used for | License |
|---|---|---|
| Rosenman, Olivella & Imai (2023), v9 | P(first / middle name given group) | CC0 |
| Lin et al. (2025), v2 | P(first name / surname given Asian group) | CC0 |
| Census 2010 surnames | P(group given surname) | public domain |
| 2020 Census P.L. 94-171 table P4 (blocks) | neighborhood composition | public domain |
| ACS 2020–2024 table B02015 (tracts) | Asian groups by place | public domain |
| ACS 2020–2024 PUMS (person files) | P(language at home given group, age, PUMA) | public domain |
| TIGER/Line ADDRFEAT + FACES | address → block, block → ZCTA | public domain |
| TIGER/Line TABBLOCK20 | lat/lon → block | public domain |
| 2020 Census tract → PUMA relationship file | place → PUMA | public domain |

## Resources

`data build` also installs DuckDB's spatial extension (into DuckDB's own extension cache), which lat/lon input uses. DuckDB memory is capped at 2GB by default (`--memory-limit` or `NAMESCORE_MEMORY_LIMIT`), and it spills to a temp directory past that.
