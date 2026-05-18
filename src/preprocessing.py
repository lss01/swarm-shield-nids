"""NSL-KDD preprocessing: load, encode, normalise, train/test split.

Run directly to produce processed arrays saved under ../data/processed/,
or import the helpers from notebooks / other scripts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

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

CLASS_ORDER: list[str] = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_nsl_kdd(path: str | Path) -> pd.DataFrame:
    """Read a KDDTrain+ / KDDTest+ file into a DataFrame with named columns."""
    return pd.read_csv(path, header=None, names=NSL_KDD_COLUMNS)


def map_attacks_to_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the fine-grained `label` column with one of 5 categories.

    Rows whose attack type is not in ATTACK_CATEGORY are dropped (a count is
    printed). NSL-KDD's test set occasionally contains attack types absent
    from ATTACK_CATEGORY; dropping keeps the label space at exactly 5 classes.
    """
    df = df.copy()
    mapped = df["label"].map(ATTACK_CATEGORY)
    unknown_mask = mapped.isna()
    if unknown_mask.any():
        unknown = df.loc[unknown_mask, "label"].unique().tolist()
        print(
            f"  dropping {int(unknown_mask.sum())} rows with unmapped attack types: {unknown}"
        )
        df = df.loc[~unknown_mask].copy()
        mapped = mapped.loc[~unknown_mask]
    df["label"] = mapped.values
    return df


def encode_categorical(
    df_train: pd.DataFrame, df_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode protocol_type / service / flag and align train/test columns.

    Categories present in test but not train (e.g. rare services) are dropped;
    categories present in train but not test become all-zero columns in test.
    """
    train_enc = pd.get_dummies(df_train, columns=CATEGORICAL_COLUMNS, dtype=np.uint8)
    test_enc = pd.get_dummies(df_test, columns=CATEGORICAL_COLUMNS, dtype=np.uint8)
    test_enc = test_enc.reindex(columns=train_enc.columns, fill_value=0)
    return train_enc, test_enc


def normalise_features(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Scale numeric features. Returns (X_train_scaled, X_test_scaled, scaler)."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


def apply_smote(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample minority classes in the training set using SMOTE.

    Only call on the *training* set — never on test data. Kept as an optional
    helper so callers can compare with/without SMOTE.
    """
    from imblearn.over_sampling import SMOTE  # local import: optional dependency

    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X_train, y_train)


def build_train_test(
    train_path: str | Path,
    test_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """End-to-end pipeline: load -> map labels -> encode -> scale.

    Returns (X_train, X_test, y_train, y_test, feature_names).
    Labels are returned as strings from CLASS_ORDER.
    """
    print(f"loading {train_path}")
    df_train = load_nsl_kdd(train_path)
    print(f"loading {test_path}")
    df_test = load_nsl_kdd(test_path)

    df_train = map_attacks_to_classes(df_train)
    df_test = map_attacks_to_classes(df_test)

    df_train = df_train.drop(columns=["difficulty"])
    df_test = df_test.drop(columns=["difficulty"])

    y_train = df_train.pop("label").to_numpy()
    y_test = df_test.pop("label").to_numpy()

    df_train, df_test = encode_categorical(df_train, df_test)
    feature_names = df_train.columns.tolist()

    X_train, X_test, _ = normalise_features(df_train.to_numpy(), df_test.to_numpy())

    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent.parent / "data"
    train_path = data_dir / "KDDTrain+.txt"
    test_path = data_dir / "KDDTest+.txt"

    X_train, X_test, y_train, y_test, features = build_train_test(train_path, test_path)

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}, Features: {len(features)}")
    print("\nTrain class distribution:")
    for cls, count in zip(*np.unique(y_train, return_counts=True)):
        print(f"  {cls:<8} {count:>6}")
    print("Test class distribution:")
    for cls, count in zip(*np.unique(y_test, return_counts=True)):
        print(f"  {cls:<8} {count:>6}")

    out_dir = data_dir / "processed"
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_test.npy", y_test)
    (out_dir / "feature_names.txt").write_text("\n".join(features), encoding="utf-8")
    print(f"\nsaved processed arrays to {out_dir}")
