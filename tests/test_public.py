"""Public acceptance tests for sec20-patch-priority-accuracy."""

from __future__ import annotations

import random

from patchprio import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 5120

FEATURES = 3
WEIGHTS = (5, -3, 2)
CUT_RATIO = 2.9


def _draw(rng, feat_max):
    return [rng.randrange(feat_max + 1) for _ in range(FEATURES)]


def _label(features, feat_max):
    raw = sum(w * v for w, v in zip(WEIGHTS, features))
    return 1 if raw > CUT_RATIO * feat_max else 0


def make_workload(seed, feat_max=2400, count=1600, probes=320, shuffle=False):
    rng = random.Random(seed)
    samples = []
    for _ in range(count):
        features = _draw(rng, feat_max)
        samples.append({"features": features, "label": _label(features, feat_max)})
    samples.sort(key=lambda item: (sum(w * v for w, v in zip(WEIGHTS, item["features"])),
                                   item["features"]))
    queries = []
    truth = []
    for _ in range(probes):
        features = _draw(rng, feat_max)
        queries.append({"features": features})
        truth.append(_label(features, feat_max))
    if shuffle:
        rng.shuffle(samples)
        order = list(range(probes))
        rng.shuffle(order)
        queries = [queries[index] for index in order]
        truth = [truth[index] for index in order]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    hits = sum(1 for pred, actual in zip(preds, truth) if int(pred) == int(actual))
    return hits / float(len(truth))


def check_output(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(seed, **options):
    workload = make_workload(seed, **options)
    payload = serialize(fit(workload["samples"]))
    preds = score(deserialize(payload), workload["queries"])
    check_output(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(payload), payload


def assert_balanced(seed, **options):
    quality, size, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


CASES = {
    "wide_range": dict(seed=261, feat_max=2400, count=1600, probes=320),
    "wider_range": dict(seed=362, feat_max=4000, count=1800, probes=340),
    "many_findings": dict(seed=463, feat_max=2000, count=2200, probes=320),
    "rebuild": dict(seed=564, feat_max=3000, count=1500, probes=300),
    "shuffled_rows": dict(seed=665, feat_max=2600, count=1700, probes=320, shuffle=True),
}


def test_wide_range():
    assert_balanced(**CASES["wide_range"])


def test_wider_range():
    assert_balanced(**CASES["wider_range"])


def test_many_findings():
    assert_balanced(**CASES["many_findings"])


def test_rebuild_is_deterministic():
    first = measure(**CASES["rebuild"])
    second = measure(**CASES["rebuild"])
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(**CASES["rebuild"])


def test_shuffled_rows():
    assert_balanced(**CASES["shuffled_rows"])