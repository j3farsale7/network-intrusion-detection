"""NSL-KDD download, parsing and label mapping.

NSL-KDD is a cleaned version of the KDD Cup 1999 data set (Tavallaee et al., 2009).
Each record is one connection summarised by 41 features, followed by the attack
label and a difficulty score (how many of 21 reference learners got it right).
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
}

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]

CLASSES = ["normal", "dos", "probe", "r2l", "u2r"]

# Standard attack to category mapping used in the NSL-KDD literature.
ATTACK_CATEGORY = {
    "normal": "normal",
    # Denial of service
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos", "smurf": "dos",
    "teardrop": "dos", "apache2": "dos", "mailbomb": "dos", "processtable": "dos",
    "udpstorm": "dos",
    # Probing
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe", "satan": "probe",
    "mscan": "probe", "saint": "probe",
    # Remote to local
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l", "multihop": "r2l",
    "phf": "r2l", "spy": "r2l", "warezclient": "r2l", "warezmaster": "r2l",
    "named": "r2l", "sendmail": "r2l", "snmpgetattack": "r2l", "snmpguess": "r2l",
    "worm": "r2l", "xlock": "r2l", "xsnoop": "r2l",
    # User to root
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r", "rootkit": "u2r",
    "httptunnel": "u2r", "ps": "u2r", "sqlattack": "u2r", "xterm": "u2r",
}


@dataclass
class Dataset:
    """Raw records: numeric matrix, categorical columns and labels."""

    numeric: np.ndarray          # (n, 38) float64
    categorical: np.ndarray      # (n, 3) object (str)
    attack: np.ndarray           # (n,) str, original attack name
    difficulty: np.ndarray       # (n,) int

    def __len__(self) -> int:
        return len(self.attack)

    @property
    def category(self) -> np.ndarray:
        """Integer class index into CLASSES (0 = normal)."""
        index = {c: i for i, c in enumerate(CLASSES)}
        return np.array([index[ATTACK_CATEGORY[a]] for a in self.attack], dtype=np.int64)

    @property
    def is_attack(self) -> np.ndarray:
        return (self.category != 0).astype(np.int64)

    def subset(self, mask: np.ndarray) -> "Dataset":
        return Dataset(self.numeric[mask], self.categorical[mask],
                       self.attack[mask], self.difficulty[mask])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(data_dir: Path) -> None:
    """Fetch the two NSL-KDD files and check them against pinned SHA-256 hashes."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = data_dir / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: already present, checksum OK")
            continue
        print(f"{name}: downloading")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + name.replace("+", "%2B"), tmp)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink()
            raise RuntimeError(f"{name}: checksum mismatch ({got})")
        tmp.replace(path)
        print(f"{name}: checksum OK")


def parse_rows(rows) -> Dataset:
    numeric, categorical, attack, difficulty = [], [], [], []
    num_idx = [FEATURES.index(f) for f in NUMERIC]
    cat_idx = [FEATURES.index(f) for f in CATEGORICAL]
    for row in rows:
        if not row:
            continue
        if len(row) != len(FEATURES) + 2:
            raise ValueError(f"expected {len(FEATURES) + 2} fields, got {len(row)}")
        name = row[41].strip()
        if name not in ATTACK_CATEGORY:
            raise ValueError(f"unknown attack label {name!r}")
        numeric.append([float(row[i]) for i in num_idx])
        categorical.append([row[i].strip() for i in cat_idx])
        attack.append(name)
        difficulty.append(int(row[42]))
    return Dataset(
        np.asarray(numeric, dtype=np.float64).reshape(-1, len(NUMERIC)),
        np.asarray(categorical, dtype=object).reshape(-1, len(CATEGORICAL)),
        np.asarray(attack, dtype=object),
        np.asarray(difficulty, dtype=np.int64),
    )


def load(path: Path) -> Dataset:
    with open(path, newline="") as f:
        return parse_rows(csv.reader(f))


def load_split(data_dir: Path) -> tuple[Dataset, Dataset]:
    return load(data_dir / "KDDTrain+.txt"), load(data_dir / "KDDTest+.txt")
