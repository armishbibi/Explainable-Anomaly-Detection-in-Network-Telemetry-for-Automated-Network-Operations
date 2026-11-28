import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

DATA_DIR = Path("data/processed_unsw")
MODELS_DIR = Path("models")
METRICS_DIR = Path("results/metrics")
FIGURES_DIR = Path("results/figures")
RESULTS_DIR = Path("results")
RANDOM_STATE = 42


def compute_metrics(name: str, y_true, y_pred, y_score, elapsed_sec: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "fpr": round(float(fpr_val), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 5),
        "inference_ms_per_flow": round((elapsed_sec / len(y_true)) * 1000, 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "unsw_feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    feature_cols = schema["features"]

    print("Loading UNSW-NB15 Parquet splits...")
    train_df = pd.read_parquet(DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_train, y_train = train_df[feature_cols], train_df["Binary_Label"].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df["Binary_Label"].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df["Binary_Label"].to_numpy()

    results = []
    roc_data = {}
    cm_data = {}

    # ------------------------------------------------------------------
    # 1. XGBoost
    # ------------------------------------------------------------------
    print("\n[1/3] Training XGBoost on UNSW-NB15...")
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=25,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    t0 = time.perf_counter()
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    xgb_preds = (xgb_probs >= 0.5).astype(np.int8)
    xgb_time = time.perf_counter() - t0

    results.append(compute_metrics("XGBoost", y_test, xgb_preds, xgb_probs, xgb_time))
    roc_data["XGBoost"] = roc_curve(y_test, xgb_probs)
    cm_data["XGBoost"] = confusion_matrix(y_test, xgb_preds)
    joblib.dump(xgb_model, MODELS_DIR / "xgboost_unsw.joblib")
    print(f"  Best iteration: {xgb_model.best_iteration} | Saved models/xgboost_unsw.joblib")

    # ------------------------------------------------------------------
    # 2. Random Forest
    # ------------------------------------------------------------------
    print("\n[2/3] Training Random Forest on UNSW-NB15...")
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=25,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    t0 = time.perf_counter()
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    rf_preds = (rf_probs >= 0.5).astype(np.int8)
    rf_time = time.perf_counter() - t0

    results.append(compute_metrics("Random Forest", y_test, rf_preds, rf_probs, rf_time))
    roc_data["Random Forest"] = roc_curve(y_test, rf_probs)
    cm_data["Random Forest"] = confusion_matrix(y_test, rf_preds)
    joblib.dump(rf_model, MODELS_DIR / "random_forest_unsw.joblib")
    print("  Saved models/random_forest_unsw.joblib")

    # ------------------------------------------------------------------
    # 3. Isolation Forest (Unsupervised — trained on NORMAL flows only)
    # ------------------------------------------------------------------
    print("\n[3/3] Training Isolation Forest on UNSW-NB15 (normal-only)...")
    X_train_normal = X_train[y_train == 0]
    iso_model = IsolationForest(
        n_estimators=100,
        max_samples=256,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso_model.fit(X_train_normal)

    # Negate decision_function so higher score = more anomalous
    val_scores = -iso_model.decision_function(X_val)
    prec, rec, thresholds = precision_recall_curve(y_val, val_scores)
    f1s = (2 * prec[:-1] * rec[:-1]) / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_thresh = float(thresholds[np.argmax(f1s)])
    print(f"  Validation-tuned anomaly threshold: {best_thresh:.5f}")

    t0 = time.perf_counter()
    iso_scores = -iso_model.decision_function(X_test)
    iso_preds = (iso_scores >= best_thresh).astype(np.int8)
    iso_time = time.perf_counter() - t0

    results.append(compute_metrics("Isolation Forest", y_test, iso_preds, iso_scores, iso_time))
    roc_data["Isolation Forest"] = roc_curve(y_test, iso_scores)
    cm_data["Isolation Forest"] = confusion_matrix(y_test, iso_preds)
    joblib.dump(iso_model, MODELS_DIR / "isolation_forest_unsw.joblib")
    with open(MODELS_DIR / "isolation_forest_unsw_meta.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": best_thresh, "score_direction": "higher_is_anomalous"}, f, indent=2)
    print("  Saved models/isolation_forest_unsw.joblib")

    # ------------------------------------------------------------------
    # Save Metrics, Figures, and Compact XAI Sample
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_DIR / "unsw_model_comparison.csv", index=False)
    with open(METRICS_DIR / "unsw_model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Stratified sample across all 10 UNSW-NB15 categories for Zainab's XAI testing
    sample_parts = []
    for label, grp in test_df.groupby("Label"):
        n_take = min(len(grp), 200 if label == "Normal" else 100)
        sample_parts.append(grp.sample(n=n_take, random_state=RANDOM_STATE))
    unsw_sample = pd.concat(sample_parts, ignore_index=True)
    unsw_sample.to_csv(RESULTS_DIR / "xai_unsw_handover_sample.csv", index=False)

    # Plot Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, cm) in zip(axes, cm_data.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt=",",
            cmap="Blues",
            cbar=False,
            xticklabels=["NORMAL", "ATTACK"],
            yticklabels=["NORMAL", "ATTACK"],
            ax=ax,
        )
        ax.set_title(f"{name} (UNSW-NB15)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "unsw_confusion_matrices.png", dpi=150)
    plt.close()

    # Plot ROC Curves
    plt.figure(figsize=(7, 5.5))
    for row in results:
        name = row["model"]
        fpr_curve, tpr_curve, _ = roc_data[name]
        plt.plot(fpr_curve, tpr_curve, label=f"{name} (AUC = {row['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("UNSW-NB15 Test Set ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "unsw_roc_curves.png", dpi=150)
    plt.close()

    print("\n" + "=" * 95)
    print("UNSW-NB15 TEST SET COMPARISON")
    print("=" * 95)
    print(
        results_df[
            ["model", "precision", "recall", "f1_score", "fpr", "roc_auc", "inference_ms_per_flow"]
        ].to_string(index=False)
    )
    print(f"\nSaved metrics to {METRICS_DIR}/, plots to {FIGURES_DIR}/, and {len(unsw_sample):,}-row sample to results/xai_unsw_handover_sample.csv")


if __name__ == "__main__":
    main()