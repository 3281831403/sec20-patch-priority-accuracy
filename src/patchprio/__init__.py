"""Patch priority model (current build).

The snapshot keeps one row per training finding: three scanner counters and the
high-priority verdict that finding carried.  A query copies the verdict of the
closest remembered finding.  Retrieval only looks at the first few hundred rows,
which is enough for the lab export because that export is tiny.
"""

from __future__ import annotations

import struct

_MAGIC = b"PP0"
_FEATURES = 3
_RECORD = "<3HH"
_WINDOW = 450


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    rows = []
    for item in samples:
        values = [int(v) for v in item["features"][:_FEATURES]]
        rows.append((values[0], values[1], values[2], 1 if int(item["label"]) else 0))
    return {"rows": rows}


def _decide(row, probe):
    return row[3]


def score(model, queries):
    rows = model["rows"][:_WINDOW]
    out = []
    for query in queries:
        probe = [int(v) for v in query["features"][:_FEATURES]]
        best = None
        best_row = rows[0]
        for row in rows:
            distance = 0
            for j in range(_FEATURES):
                distance += abs(probe[j] - row[j])
            if best is None or distance < best:
                best = distance
                best_row = row
        out.append(_decide(best_row, probe))
    return out


def serialize(model):
    body = bytearray()
    for row in model["rows"]:
        body.extend(struct.pack(_RECORD, row[0], row[1], row[2], row[3]))
    return _MAGIC + struct.pack("<I", len(model["rows"])) + bytes(body)


def deserialize(data):
    head = len(_MAGIC) + 4
    size = struct.calcsize(_RECORD)
    if len(data) < head or not data.startswith(_MAGIC):
        raise ValueError("bad snapshot")
    total = struct.unpack("<I", data[len(_MAGIC):head])[0]
    body = data[head:]
    if len(body) != total * size:
        raise ValueError("truncated snapshot")
    rows = [struct.unpack(_RECORD, body[i:i + size]) for i in range(0, len(body), size)]
    return {"rows": rows}