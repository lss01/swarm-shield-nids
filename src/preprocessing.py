"""NSL-KDD preprocessing: load, encode, normalise, train/test split.

Run directly to produce processed arrays saved under ../data/processed/,
or import the helpers from notebooks / other scripts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --- NSL-KDD schema -------------------------------------------------------
# 41 features + label + difficulty column (last)
NSL_KDD_COLUMNS: list[str] = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL_COLUMNS: list[str] = ["protocol_type", "service", "flag"]

# Maps each specific attack to one of the 5 high-level classes.
# Anything labelled "normal" -> Normal; everything else -> attack family.
ATTACK_CATEGORY: dict[str, str] = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L",
    "multihop": "R2L", "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L", "snmpgetattack": "R2L",
    "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def load_nsl_kdd(path: str | Path) -> pd.DataFrame:
    """Read a KDDTrain+ / KDDTest+ file into a DataFrame with named columns."""
    # TODO: pd.read_csv with header=None, names=NSL_KDD_COLUMNS
    raise NotImplementedError


def map_attacks_to_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the fine-grained `label` column with one of 5 categories."""
    # TODO: df["label"] = df["label"].map(ATTACK_CATEGORY)
    # Decide how to handle unseen attack types (drop / mark as "Unknown").
    raise NotImplementedError


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode protocol_type / service / flag.

    Note: train and test must share the same encoded columns — fit on
    train then reindex test, or concatenate before encoding.
    """
    # TODO: pd.get_dummies on CATEGORICAL_COLUMNS, then align train/test columns
    raise NotImplementedError


def normalise_features(X_train: np.ndarray, X_test: np.ndarray):
    """Scale numeric features. Returns (X_train_scaled, X_test_scaled, scaler)."""
    # TODO: fit StandardScaler (or MinMaxScaler) on X_train, transform both
    raise NotImplementedError


def build_train_test(train_path: str | Path, test_path: str | Path):
    """End-to-end pipeline: load -> map labels -> encode -> scale -> split.

    Returns (X_train, X_test, y_train, y_test, feature_names).
    """
    # TODO: orchestrate the helpers above
    raise NotImplementedError


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    train_path = data_dir / "KDDTrain+.txt"
    test_path = data_dir / "KDDTest+.txt"

    X_train, X_test, y_train, y_test, features = build_train_test(train_path, test_path)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, Features: {len(features)}")
