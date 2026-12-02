import duckdb
import pytest

from namescore import normalize


def keys(fn, raw):
    tok = normalize.tokens_sql("x")
    k = fn("t")
    cols = ", ".join(f"{v} AS {n}" for n, v in k.items())
    row = duckdb.execute(f"SELECT {cols} FROM (SELECT {tok} AS t FROM (SELECT ?::VARCHAR AS x))", [raw]).fetchone()
    return dict(zip(k, row, strict=True))


@pytest.mark.parametrize(
    ("raw", "joined", "first", "last"),
    [
        ("Garcia", "GARCIA", "GARCIA", "GARCIA"),
        ("O'Brien", "OBRIEN", "OBRIEN", "OBRIEN"),
        ("De La Rosa", "DELAROSA", "ROSA", "ROSA"),
        ("GARCIA-LOPEZ", "GARCIALOPEZ", "GARCIA", "LOPEZ"),
        ("Muñoz", "MUNOZ", "MUNOZ", "MUNOZ"),
        ("WILLIAMS JR", "WILLIAMS", "WILLIAMS", "WILLIAMS"),
        ("St. John", "STJOHN", "ST", "JOHN"),  # joined form is tried first
        ("VAN DER BERG", "VANDERBERG", "BERG", "BERG"),
        (None, None, None, None),
    ],
)
def test_surname_keys(raw, joined, first, last):
    assert keys(normalize.surname_keys_sql, raw) == {"joined": joined, "first": first, "last": last}


@pytest.mark.parametrize(
    ("raw", "first", "joined"),
    [
        ("Maria", "MARIA", "MARIA"),
        ("MARY ANN", "MARY", "MARYANN"),
        ("J", None, None),
        ("J. R.", None, None),  # initials only: no key
        ("J ROBERT", "ROBERT", "ROBERT"),  # initial skipped
        ("", None, None),
    ],
)
def test_firstname_keys(raw, first, joined):
    assert keys(normalize.firstname_keys_sql, raw) == {"first": first, "joined": joined}
