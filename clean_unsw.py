import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("Dataset_UNSW")
OUTPUT_DIR = Path("data/processed_unsw")
MODELS_DIR = Path("models")
RANDOM_STATE = 42
TOP_N_PROTOS = 10


def build_unsw_feature_groups(feature_names: List[str]) -> Dict[str, List[str]]:
    """Map UNSW-NB15 features into 6 protocol/network-level groups for grouped XAI."""
    groups: Dict[str, List[str]] = {
        "Protocol & Connection State": [],
        "Application & Service": [],
        "TCP Handshake & Window": [],
        "Traffic Volume & Rate": [],
        "Flow Timing & Jitter": [],
        "Connection History (LTM)": [],
    }

    tcp_cols = {"swin", "dwin", "stcpb", "dtcpb", "tcprtt", "synack", "ackdat"}
    timing_cols = {"dur", "sinpkt", "dinpkt", "sjit", "djit"}
    app_cols = {"trans_depth", "response_body_len", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd"}
    proto_cols = {"sttl", "dttl", "ct_state_ttl", "is_sm_ips_ports"}

    for col in feature_names:
        if col.startswith(("proto_", "state_")) or col in proto_cols:
            groups["Protocol & Connection State"].append(col)
        elif col.startswith("service_") or col in app_cols:
            groups["Application & Service"].append(col)
        elif col in tcp_cols:
            groups["TCP Handshake & Window"].append(col)
        elif col in timing_cols:
            groups["Flow Timing & Jitter"].append(col)
        elif col.startswith("ct_"):
            groups["Connection History (LTM)"].append(col)
        else:
            groups["Traffic Volume & Rate"].append(col)

    return groups


def clean_and_split_unsw() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATASET_DIR.resolve()}")

    print(f"Loading {len(csv_files)} UNSW-NB15 CSV files...")
    dfs = []
    for f in csv_files:
        part = pd.read_csv(f, low_memory=False)
        part.columns = part.columns.str.strip()
        dfs.append(part)

    df = pd.concat(dfs, ignore_index=True)
    del dfs
    print(f"Raw combined shape: {df.shape}")

    # 1. Drop row ID column (arbitrary index that leaks split origin)
    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

    # 2. Clean categorical & label strings
    cat_cols = ["proto", "service", "state"]
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
    df["service"] = df["service"].replace("-", "none")
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()

    # 3. Handle Inf/NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before_na = len(df)
    df.dropna(inplace=True)
    print(f"Dropped {before_na - len(df):,} rows containing NaN/Inf.")

    # 4. Global deduplication BEFORE splitting (prevents train/test leakage)
    before_dup = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Dropped {before_dup - len(df):,} exact duplicate rows.")

    # 5. Standardize target column names to match CIC-IDS2017 pipeline
    df["Label"] = df["attack_cat"]
    df["Binary_Label"] = df["label"].astype(np.int8)
    df.drop(columns=["attack_cat", "label"], inplace=True)

    print(f"\nDeduplicated shape (before encoding): {df.shape}")
    print("Binary class balance:")
    print(df["Binary_Label"].value_counts(normalize=True).mul(100).round(2).to_string())
    print("\nAttack category counts:")
    print(df["Label"].value_counts().to_string())

    # 6. Stratified 70% Train / 15% Val / 15% Test split BEFORE encoding (zero leakage)
    stratify_col = df["Label"] if df["Label"].value_counts().min() >= 10 else df["Binary_Label"]
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=RANDOM_STATE, stratify=stratify_col
    )
    stratify_temp = temp_df["Label"] if temp_df["Label"].value_counts().min() >= 4 else temp_df["Binary_Label"]
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=stratify_temp
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 7. Fit rare-protocol grouping on TRAIN ONLY, then one-hot encode categoricals
    top_protos = set(train_df["proto"].value_counts().head(TOP_N_PROTOS).index)
    for split in (train_df, val_df, test_df):
        split["proto"] = split["proto"].where(split["proto"].isin(top_protos), "other")

    target_cols = ["Label", "Binary_Label"]
    X_train = pd.get_dummies(train_df.drop(columns=target_cols), columns=cat_cols, dtype=np.float32)
    X_val = pd.get_dummies(val_df.drop(columns=target_cols), columns=cat_cols, dtype=np.float32)
    X_test = pd.get_dummies(test_df.drop(columns=target_cols), columns=cat_cols, dtype=np.float32)

    # Align val/test columns strictly to train columns
    feature_cols = list(X_train.columns)
    X_val = X_val.reindex(columns=feature_cols, fill_value=0.0)
    X_test = X_test.reindex(columns=feature_cols, fill_value=0.0)

    # Drop any zero-variance columns (computed on train only)
    constant_cols = [c for c in feature_cols if X_train[c].nunique() <= 1]
    if constant_cols:
        X_train.drop(columns=constant_cols, inplace=True)
        X_val.drop(columns=constant_cols, inplace=True)
        X_test.drop(columns=constant_cols, inplace=True)
        feature_cols = list(X_train.columns)
        print(f"\nDropped {len(constant_cols)} constant columns: {constant_cols}")

    # Ensure all features are float32 for speed and SHAP/LIME compatibility
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)
    X_test = X_test.astype(np.float32)

    # Re-attach targets and save Parquet splits
    for name, X_split, orig_split in [
        ("train", X_train, train_df),
        ("val", X_val, val_df),
        ("test", X_test, test_df),
    ]:
        out_df = pd.concat([X_split, orig_split[target_cols]], axis=1)
        out_df.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)

    # 8. Save schema & protocol-level feature groups
    schema = {
        "dataset": "UNSW-NB15",
        "num_features": len(feature_cols),
        "features": feature_cols,
        "top_protos_kept": sorted(top_protos),
        "dropped_constant_columns": constant_cols,
        "target_binary": "Binary_Label",
        "target_multiclass": "Label",
    }
    with open(MODELS_DIR / "unsw_feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    groups = build_unsw_feature_groups(feature_cols)
    assert sum(len(v) for v in groups.values()) == len(feature_cols), "Feature group mapping mismatch!"
    with open(MODELS_DIR / "unsw_feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2)

    print(f"\nEncoded feature count: {len(feature_cols)}")
    print(f"Split sizes -> Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    print(f"Saved splits to {OUTPUT_DIR}/ and schemas to {MODELS_DIR}/")


if __name__ == "__main__":
    clean_and_split_unsw()