import struct

import pytest

from namescore.data import store as store_mod
from namescore.data.dbf import read_dbf
from namescore.data.store import DataStore, HashMismatch, fingerprint


def make_dbf(fields, rows, deleted=()):
    """Build a dBASE III file in memory. fields: [(name, type, length)]."""
    record_len = 1 + sum(f[2] for f in fields)
    header_len = 32 + 32 * len(fields) + 1
    out = bytearray(struct.pack("<BBBBIHH20x", 3, 26, 1, 1, len(rows), header_len, record_len))
    for name, ftype, length in fields:
        out += struct.pack("<11sc4xBB14x", name.encode(), ftype.encode(), length, 0)
    out += b"\r"
    for i, row in enumerate(rows):
        out += b"*" if i in deleted else b" "
        for (_, ftype, length), value in zip(fields, row, strict=True):
            raw = b"" if value is None else str(value).encode("utf-8")
            out += raw.rjust(length) if ftype == "N" else raw.ljust(length)  # widths are bytes
    out += b"\x1a"
    return bytes(out)


def test_read_dbf_types_trimming_and_deleted():
    buf = make_dbf(
        [("TLID", "N", 10), ("FULLNAME", "C", 20), ("ZIPL", "C", 5)],
        [(59657033, "Columbus Ave", None), (1, "gone", "x"), (639456906, "Calle Señor", "10023")],
        deleted={1},
    )
    t = read_dbf(buf)
    assert t.to_pylist() == [
        {"TLID": 59657033, "FULLNAME": "Columbus Ave", "ZIPL": None},
        {"TLID": 639456906, "FULLNAME": "Calle Señor", "ZIPL": "10023"},
    ]
    assert read_dbf(buf, columns=["ZIPL"]).column_names == ["ZIPL"]
    with pytest.raises(KeyError):
        read_dbf(buf, columns=["NOPE"])


def test_fetch_caches_and_verifies(tmp_path, monkeypatch):
    calls = []

    def fake_download(self, url, path):
        calls.append(url)
        path.write_bytes(b"hello")
        import hashlib

        return hashlib.sha256(b"hello").hexdigest(), 5

    monkeypatch.setattr(store_mod.DataStore, "_download", fake_download)
    s = DataStore(tmp_path)
    url = "https://example.org/a/b.zip"
    p = s.fetch(url)
    assert p.read_bytes() == b"hello" and p.is_relative_to(tmp_path / "downloads" / "example.org")
    assert s.fetch(url) == p and len(calls) == 1  # cached
    assert DataStore(tmp_path).recorded_hash(url) == s.recorded_hash(url)  # lock persisted
    with pytest.raises(HashMismatch):
        s.fetch(url, sha256="0" * 64)


def test_built_fingerprints(tmp_path):
    s = DataStore(tmp_path)
    out = s.built_path("x", "t.parquet")
    out.parent.mkdir(parents=True)
    out.write_bytes(b"")
    fp = fingerprint({"inputs": ["a"], "v": 1})
    assert not s.is_fresh(out, fp)
    s.mark_built(out, fp, rows=0)
    assert s.is_fresh(out, fp)
    assert not s.is_fresh(out, fingerprint({"inputs": ["b"], "v": 1}))
