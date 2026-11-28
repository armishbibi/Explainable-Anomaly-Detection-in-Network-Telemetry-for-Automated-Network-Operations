import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_DIR = Path("Dataset")
OUTPUT_DIR = Path("data/processed")
MODELS_DIR = Path("models")
RANDOM_STATE = 42


def clean_and_split() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATASET_DIR.resolve()}")

    print(f"Loading {len(csv_files)} CSV files...")
    dfs = []
    for f in csv_files:
        df_part = pd.read_csv(f, low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        dfs.append(df_part)

    df = pd.concat(dfs, ignore_index=True)
    del dfs
    print(f"Raw combined shape: {df.shape}")

    # 1. Drop duplicate header column if present
    if "Fwd Header Length.1" in df.columns:
        df.drop(columns=["Fwd Header Length.1"], inplace=True)

    # 2. Normalize corrupted label strings
    df["Label"] = (
        df["Label"]
        .astype(str)
        .str.strip()
        .str.replace("\ufffd", "-", regex=False)
        .str.replace("  ", " ", regex=False)
    )

    # 3. Replace Inf/-Inf with NaN and drop missing rows
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before_na = len(df)
    df.dropna(inplace=True)
    print(f"Dropped {before_na - len(df):,} rows containing NaN/Inf.")

    # 4. Drop exact duplicate flows BEFORE splitting (prevents data leakage)
    before_dup = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Dropped {before_dup - len(df):,} exact duplicate rows.")

    # 5. Drop zero-variance (constant) feature columns
    feature_cols = [c for c in df.columns if c != "Label"]
    constant_cols = [c for c in feature_cols if df[c].nunique() <= 1]
    if constant_cols:
        df.drop(columns=constant_cols, inplace=True)
        print(f"Dropped {len(constant_cols)} constant columns: {constant_cols}")

    feature_cols = [c for c in df.columns if c != "Label"]

    # 6. Downcast float64 -> float32 to save ~50% RAM
    float_cols = df[feature_cols].select_dtypes(include=["float64"]).columns
    df[float_cols] = df[float_cols].astype(np.float32)

    # 7. Create binary target (0 = BENIGN, 1 = ATTACK) while keeping original Label
    df["Binary_Label"] = (df["Label"] != "BENIGN").astype(np.int8)

    print(f"\nCleaned shape: {df.shape}")
    print("Binary class balance:")
    print(df["Binary_Label"].value_counts(normalize=True).mul(100).round(2).to_string())

    # 8. Stratified 70% Train / 15% Val / 15% Test split
    stratify_col = df["Label"] if df["Label"].value_counts().min() >= 10 else df["Binary_Label"]
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=RANDOM_STATE, stratify=stratify_col
    )
    stratify_temp = temp_df["Label"] if temp_df["Label"].value_counts().min() >= 4 else temp_df["Binary_Label"]
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=stratify_temp
    )

    print(f"\nSplit sizes -> Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # 9. Save as Parquet (fast & compact; ignored by Git)
    train_df.to_parquet(OUTPUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(OUTPUT_DIR / "val.parquet", index=False)
    test_df.to_parquet(OUTPUT_DIR / "test.parquet", index=False)

    # 10. Save exact feature schema for Zainab's SHAP/LIME module
    schema = {
        "dataset": "CIC-IDS2017",
        "num_features": len(feature_cols),
        "features": feature_cols,
        "dropped_constant_columns": constant_cols,
        "target_binary": "Binary_Label",
        "target_multiclass": "Label",
    }
    with open(MODELS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    print(f"\nSaved splits to {OUTPUT_DIR}/ and schema to {MODELS_DIR / 'feature_schema.json'}")


if __name__ == "__main__":
    clean_and_split()