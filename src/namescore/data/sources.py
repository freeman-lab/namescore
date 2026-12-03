"""Every external source namescore uses, in one place.

National sources pin a SHA-256: a download that doesn't match is rejected.
Per-state and per-county files (thousands of them) are hashed on first
download and recorded in the store's ``lock.json``; a prebuilt bundle will
carry the full set.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str | None
    license: str
    citation: str


CENSUS_SURNAMES_2010 = Source(
    name="census2010_surnames",
    url="https://www2.census.gov/topics/genealogy/2010surnames/names.zip",
    sha256="117c41cb4668727b7627b2845b6df3f83eb2a22a1813f42c0ff4bdcab86de135",
    license="Public domain (U.S. Census Bureau)",
    citation=(
        "Comenetz, J. (2016). Frequently Occurring Surnames in the 2010 Census. U.S. Census Bureau. "
        "162,253 surnames occurring 100+ times, with race/Hispanic-origin percentages."
    ),
)

_ROSENMAN_CITATION = (
    "Rosenman, E. T. R., Olivella, S. & Imai, K. (2023). Race and ethnicity data for first, middle, and "
    "surnames. Scientific Data 10, 299. doi:10.7910/DVN/SGKW0K (version 9). Built from the voter files of "
    "AL, FL, GA, LA, NC and SC (via L2), dated Oct 2020 - Feb 2021 (FL: 2021-02-07); names with 25+ voters."
)


def _rosenman(name: str, file_id: int, sha256: str) -> Source:
    return Source(
        name=name,
        url=f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original",
        sha256=sha256,
        license="CC0 1.0",
        citation=_ROSENMAN_CITATION,
    )


# Both directions are needed: together they recover each name's counts.
ROSENMAN_FIRST_RACE_GIVEN_NAME = _rosenman(
    "rosenman2023_first_race_given_name", 7060179, "11a5f09dbea16b6da6e1ee91a84d20cf299b44dbbd043e56d4e138f0c17579c4"
)
ROSENMAN_FIRST_NAME_GIVEN_RACE = _rosenman(
    "rosenman2023_first_name_given_race", 7060181, "207fac9bc4f14563b2fd9b6aac5383c6edfc4487d0b93429ce2c95837d3df8d4"
)
ROSENMAN_MIDDLE_RACE_GIVEN_NAME = _rosenman(
    "rosenman2023_middle_race_given_name", 7060187, "476d21bfc60fcb56c0344229a29b7641954008ae3594e8b83d64d0f68a237605"
)
ROSENMAN_MIDDLE_NAME_GIVEN_RACE = _rosenman(
    "rosenman2023_middle_name_given_race", 7060189, "eef40ea73ac81cb9e7bca19e671fff4c3db2a2cb0215e1330294ec113cfba097"
)

_LIN_CITATION = (
    "Lin, C., Ouyang, D. et al. (2025). Enabling disaggregation of Asian American subgroups: a dataset of Wikidata "
    "names for disparity estimation. Scientific Data. doi:10.7910/DVN/LEOECM (version 2). Names of ~300k Wikidata "
    "people by subgroup: Asian Indian, Chinese, Filipino, Japanese, Korean, Vietnamese."
)


def _lin(name: str, file_id: int, sha256: str) -> Source:
    return Source(
        name=name,
        url=f"https://dataverse.harvard.edu/api/access/datafile/{file_id}?format=original",
        sha256=sha256,
        license="CC0 1.0",
        citation=_LIN_CITATION,
    )


# As with Rosenman, both directions are needed: together they recover each name's counts (see names.py).
LIN_SURNAME_GIVEN_SUBGROUP = _lin(
    "lin2025_surname_given_subgroup", 10874274, "e8e3db536c7f5fa6bcb1d4c4bd9ea6d20f9b65a3674174e42103f7dda2afe2be"
)
LIN_SUBGROUP_GIVEN_SURNAME = _lin(
    "lin2025_subgroup_given_surname", 10874262, "a9604f20f2c4afb3bb56078d867231c9b57b377a13bc847b5d945f744a8279af"
)
LIN_FIRSTNAME_GIVEN_SUBGROUP = _lin(
    "lin2025_firstname_given_subgroup", 10874275, "baaf0a4d5fc4a6e326294aa820d0de5a1c47eae8bac34f7b5b816e904d61b022"
)
LIN_SUBGROUP_GIVEN_FIRSTNAME = _lin(
    "lin2025_subgroup_given_firstname", 10874269, "6a439523e0d4cf03e21a1f567f0df101fbe9e77bbe251f62849329250a319eac"
)

ACS_SUMMARY_BASE = "https://www2.census.gov/programs-surveys/acs/summary_file"
ACS_B02015_CITATION = (
    "U.S. Census Bureau. American Community Survey 2020-2024 5-year, table B02015: Asian alone by selected groups."
)

PL94171_2020_BASE = "https://www2.census.gov/programs-surveys/decennial/2020/data/01-Redistricting_File--PL_94-171"
PL94171_LICENSE = "Public domain (U.S. Census Bureau)"
PL94171_CITATION = (
    "U.S. Census Bureau (2021). 2020 Census Redistricting Data (P.L. 94-171) Summary File, table P4: "
    "Hispanic or Latino, and not Hispanic or Latino by race for the population 18 years and over."
)

PUMS_LICENSE = "Public domain (U.S. Census Bureau)"
PUMS_CITATION = (
    "U.S. Census Bureau. American Community Survey 2020-2024 5-year Public Use Microdata Sample (person files): "
    "language spoken at home (LANX, LANP), Hispanic origin, race, age, citizenship, PUMA."
)
TRACT_PUMA_CITATION = "U.S. Census Bureau. 2020 Census Tract to 2020 PUMA Relationship File."

TIGER_LICENSE = "Public domain (U.S. Census Bureau)"
TIGER_CITATION = "U.S. Census Bureau. TIGER/Line Shapefiles: ADDRFEAT, FACES and TABBLOCK20 layers."

NATIONAL = [
    CENSUS_SURNAMES_2010,
    ROSENMAN_FIRST_RACE_GIVEN_NAME,
    ROSENMAN_FIRST_NAME_GIVEN_RACE,
    ROSENMAN_MIDDLE_RACE_GIVEN_NAME,
    ROSENMAN_MIDDLE_NAME_GIVEN_RACE,
    LIN_SURNAME_GIVEN_SUBGROUP,
    LIN_SUBGROUP_GIVEN_SURNAME,
    LIN_FIRSTNAME_GIVEN_SUBGROUP,
    LIN_SUBGROUP_GIVEN_FIRSTNAME,
]
