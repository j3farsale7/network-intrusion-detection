import numpy as np
from sklearn.preprocessing import OneHotEncoder

from ids.data import CATEGORICAL, NUMERIC
from ids.features import Encoder


def random_records(seed, n, vocab):
    r = np.random.default_rng(seed)
    numeric = r.normal(size=(n, len(NUMERIC)))
    cat = np.array([[r.choice(v) for v in vocab] for _ in range(n)], dtype=object)
    return numeric, cat


VOCAB = [["tcp", "udp", "icmp"], ["http", "ftp", "smtp", "private", "domain_u"], ["SF", "S0", "REJ"]]


def test_matches_scikit_learn_one_hot():
    num, cat = random_records(0, 300, VOCAB)
    enc = Encoder().fit(cat)
    ref = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cat)
    tnum, tcat = random_records(1, 200, [v + ["unseen"] for v in VOCAB])
    got = enc.transform(tnum, tcat)
    want = np.hstack([tnum, ref.transform(tcat)])
    np.testing.assert_array_equal(got, want)
    assert enc.feature_names[len(NUMERIC):] == [
        f"{c}={v}" for c, v in zip(np.repeat(CATEGORICAL, [len(x) for x in ref.categories_]),
                                   np.concatenate(ref.categories_))]


def test_unknown_category_is_all_zero():
    num, cat = random_records(2, 50, VOCAB)
    enc = Encoder().fit(cat)
    row = enc.transform(num[:1], np.array([["tcp", "never_seen", "SF"]], dtype=object))
    block = row[0, len(NUMERIC) + 3: len(NUMERIC) + 3 + 5]
    assert block.sum() == 0
    assert row[0, len(NUMERIC):].sum() == 2


def test_rows_are_encoded_independently():
    """Encoding a row alone or inside a batch gives the same result (no test-time fitting)."""
    num, cat = random_records(3, 100, VOCAB)
    enc = Encoder().fit(cat)
    batch = enc.transform(num, cat)
    for i in (0, 17, 99):
        np.testing.assert_array_equal(enc.transform(num[i:i + 1], cat[i:i + 1])[0], batch[i])


def test_json_round_trip():
    num, cat = random_records(4, 80, VOCAB)
    enc = Encoder().fit(cat)
    again = Encoder.from_json(enc.to_json())
    np.testing.assert_array_equal(enc.transform(num, cat), again.transform(num, cat))
