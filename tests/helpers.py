"""Small synthetic NSL-KDD-shaped data set for fast tests."""

import numpy as np

from ids.data import ATTACK_CATEGORY, CLASSES, NUMERIC, Dataset

NAMES = {c: [a for a, cat in ATTACK_CATEGORY.items() if cat == c][0] for c in CLASSES}


def synthetic(n=600, seed=0) -> Dataset:
    r = np.random.default_rng(seed)
    cls = r.integers(0, len(CLASSES), n)
    numeric = r.normal(size=(n, len(NUMERIC))) + cls[:, None] * 0.8
    numeric[:, NUMERIC.index("src_bytes")] = np.abs(numeric[:, 0]) * 100
    proto = np.array(["tcp", "udp", "icmp"])[cls % 3]
    service = np.array(["http", "private", "ftp", "smtp"])[r.integers(0, 4, n)]
    flag = np.array(["SF", "S0", "REJ"])[(cls + r.integers(0, 2, n)) % 3]
    cat = np.stack([proto, service, flag], axis=1).astype(object)
    attack = np.array([NAMES[CLASSES[c]] for c in cls], dtype=object)
    return Dataset(numeric, cat, attack, r.integers(5, 22, n))
