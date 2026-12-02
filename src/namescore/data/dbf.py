"""Fast reader for dBASE (.dbf) attribute tables.

TIGER/Line ships each layer as a shapefile; everything we need is in the
attribute table (.dbf), so we read it directly and never touch geometry.
DBF records are fixed width, which lets numpy slice every column at once.
"""

from __future__ import annotations

import struct

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


def read_dbf(buf: bytes, columns: list[str] | None = None, encoding: str = "utf-8") -> pa.Table:
    """Parse a .dbf file's bytes into an Arrow table.

    Character fields become trimmed strings (empty -> null). Numeric fields
    become int64 (or float64 when the field declares decimals).
    """
    if encoding.lower().replace("-", "") != "utf8":
        raise ValueError("only UTF-8 DBFs are supported (TIGER/Line is UTF-8)")
    n_records, header_len, record_len = struct.unpack_from("<IHH", buf, 4)

    fields: list[tuple[str, str, int, int, int]] = []
    offset = 1  # each record starts with a one-byte deletion flag
    pos = 32
    while buf[pos] != 0x0D:
        name = buf[pos : pos + 11].split(b"\0", 1)[0].decode("ascii")
        ftype = chr(buf[pos + 11])
        length = buf[pos + 16]
        decimals = buf[pos + 17]
        fields.append((name, ftype, length, decimals, offset))
        offset += length
        pos += 32
    if offset != record_len:
        raise ValueError(f"DBF field widths ({offset}) don't match record length ({record_len})")

    wanted = [f for f in fields if columns is None or f[0] in columns]
    missing = set(columns or []) - {f[0] for f in fields}
    if missing:
        raise KeyError(f"DBF has no columns {sorted(missing)}")

    dtype = np.dtype(
        {
            "names": ["_deleted"] + [f[0] for f in wanted],
            "formats": ["S1"] + [f"S{f[2]}" for f in wanted],
            "offsets": [0] + [f[4] for f in wanted],
            "itemsize": record_len,
        }
    )
    records = np.frombuffer(buf, dtype=dtype, count=n_records, offset=header_len)
    keep = records["_deleted"] != b"*"

    out: dict[str, pa.Array] = {}
    for name, ftype, _length, decimals, _ in wanted:
        raw = pa.array(records[name][keep], type=pa.binary()).cast(pa.string())
        text = pc.utf8_trim_whitespace(raw)
        text = pc.if_else(pc.equal(text, ""), pa.scalar(None, pa.string()), text)
        if ftype in ("N", "F"):
            out[name] = pc.cast(text, pa.float64() if (decimals or ftype == "F") else pa.int64())
        else:
            out[name] = text
    return pa.table(out)
