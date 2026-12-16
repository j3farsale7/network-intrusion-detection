import csv
import io

import numpy as np
import pytest

from ids import data

ROWS = """0,tcp,ftp_data,SF,491,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0.00,0.00,0.00,0.00,1.00,0.00,0.00,150,25,0.17,0.03,0.17,0.00,0.00,0.00,0.05,0.00,normal,20
0,tcp,private,S0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,123,6,1.00,1.00,0.00,0.00,0.05,0.07,0.00,255,26,0.10,0.05,0.00,0.00,1.00,1.00,0.00,0.00,neptune,19
0,icmp,eco_i,SF,18,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0.00,0.00,0.00,0.00,1.00,0.00,0.00,1,16,1.00,0.00,1.00,1.00,0.00,0.00,0.00,0.00,ipsweep,18
2,tcp,ftp,SF,12983,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,1,1,0.00,0.00,0.00,0.00,1.00,0.00,0.00,134,86,0.61,0.04,0.61,0.02,0.00,0.00,0.00,0.00,warezmaster,21
184,tcp,telnet,SF,1511,2957,0,0,0,3,0,1,2,1,0,0,1,0,0,0,0,0,1,1,0.00,0.00,0.00,0.00,1.00,0.00,0.00,1,1,1.00,0.00,1.00,0.00,0.00,0.00,0.00,0.00,buffer_overflow,15
"""


def parsed():
    return data.parse_rows(csv.reader(io.StringIO(ROWS)))


def test_parse_shapes_and_labels():
    d = parsed()
    assert len(d) == 5
    assert d.numeric.shape == (5, 38)
    assert d.categorical.shape == (5, 3)
    np.testing.assert_array_equal(d.category, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(d.is_attack, [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(d.difficulty, [20, 19, 18, 21, 15])
    assert d.numeric[0, data.NUMERIC.index("src_bytes")] == 491
    assert d.numeric[4, data.NUMERIC.index("duration")] == 184
    assert d.numeric[4, data.NUMERIC.index("dst_bytes")] == 2957
    assert list(d.categorical[2]) == ["icmp", "eco_i", "SF"]


def test_subset():
    d = parsed().subset(np.array([False, True, False, True, False]))
    assert list(d.attack) == ["neptune", "warezmaster"]


def test_rejects_bad_rows():
    with pytest.raises(ValueError, match="fields"):
        data.parse_rows([["0", "tcp"]])
    bad = ROWS.splitlines()[0].replace("normal", "made_up_attack")
    with pytest.raises(ValueError, match="unknown attack"):
        data.parse_rows(csv.reader(io.StringIO(bad)))


def test_schema():
    assert len(data.FEATURES) == 41
    assert len(data.NUMERIC) == 38
    assert set(data.ATTACK_CATEGORY.values()) == set(data.CLASSES)


def test_sha256(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert data.sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
