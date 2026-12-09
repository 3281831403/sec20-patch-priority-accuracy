"""Patch priority model (current build).

The snapshot keeps a bounded, class-stratified representative set of training
findings: three scanner counters and the high-priority verdict each finding
carried.  A query takes a majority vote among the few closest remembered
findings (k-NN over all retained rows, not just the head of the list), so
urgent findings can no longer be buried behind a front-loaded backlog of
historical low-risk items.

Representatives are picked by deterministic, order-independent quantile
sampling within each class and capped at ``_MAX_ROWS`` rows.  The snapshot
therefore stays the same size no matter how long the weekly backlog grows,
and rebuilding from a reversed export yields an identical payload.
"""

from __future__ import annotations

import struct

_MAGIC = b"PP0"
_FEATURES = 3
_RECORD = "<HHHB"
_MAX_ROWS = 640
_NEIGHBORS = 5


def _pick(group, k):
    """Return ``k`` evenly spaced rows from a sorted group (quantile sample)."""
    n = len(group)
    if n <= k:
        return list(group)
    if k == 1:
        return [group[n // 2]]
    step = n / k
    return [group[min(n - 1, int(i * step))] for i in range(k)]


def _select(rows):
    """Deterministic, order-independent capped representative set."""
    rows = sorted(rows)
    if len(rows) <= _MAX_ROWS:
        return rows
    positives = [row for row in rows if row[3] == 1]
    negatives = [row for row in rows if row[3] == 0]
    n_pos = len(positives)
    n_neg = len(negatives)
    if n_pos == 0 or n_neg == 0:
        return _pick(rows, _MAX_ROWS)

    # Split the budget in proportion to class size while guaranteeing that
    # each present class keeps at least one representative.
    k_pos = round(_MAX_ROWS * n_pos / (n_pos + n_neg))
    k_pos = max(1, min(k_pos, n_pos, _MAX_ROWS - 1))
    k_neg = _MAX_ROWS - k_pos
    if k_neg > n_neg:  # hand the unused share back to the other class
        k_pos = min(n_pos, k_pos + k_neg - n_neg)
        k_neg = n_neg
    return sorted(set(_pick(positives, k_pos) + _pick(negatives, k_neg)))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    rows = []
    for item in samples:
        values = [int(v) for v in item["features"][:_FEATURES]]
        rows.append((values[0], values[1], values[2], 1 if int(item["label"]) else 0))
    return {"rows": _select(rows)}


def _vote(rows, probe):
    k = min(_NEIGHBORS, len(rows))
    nearest = sorted(
        (sum(abs(probe[j] - row[j]) for j in range(_FEATURES)), row[3])
        for row in rows
    )[:k]
    tally = {}
    for distance, label in nearest:
        tally.setdefault(label, []).append(distance)
    # Majority vote; ties break toward the class with the closer nearest
    # neighbour, then toward the lower label so the decision is deterministic.
    best_label = None
    best_key = None
    for label, distances in tally.items():
        key = (-len(distances), min(distances), label)
        if best_key is None or key < best_key:
            best_key = key
            best_label = label
    return best_label


def score(model, queries):
    rows = model["rows"]
    out = []
    for query in queries:
        probe = [int(v) for v in query["features"][:_FEATURES]]
        out.append(_vote(rows, probe))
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
