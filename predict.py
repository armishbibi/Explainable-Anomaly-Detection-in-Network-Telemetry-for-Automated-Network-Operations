import json
import time
from pathlib import Path
from typing import Dict, List, Union

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path("models")
DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

MODEL_FILES = {
    "xgboost": "xgboost_cicids2017.joblib",
    "xgboost_lab_adapted": "xgboost_lab_adapted.joblib",
    "random_forest": "random_forest_cicids2017.joblib",
    "isolation_forest": "isolation_forest_cicids2017.joblib",
}


def build_feature_groups(feature_names: List[str]) -> Dict[str, List[str]]:
    """Map CIC-IDS2017 flow features into 6 protocol/network-level groups for grouped XAI."""
    groups: Dict[str, List[str]] = {
        "TCP Flags & Handshake": [],
        "Flow Timing & IAT": [],
        "Active & Idle Bursts": [],
        "Port & Header Structure": [],
        "Packet Size & Payload": [],
        "Traffic Volume & Rate": [],
    }

    for col in feature_names:
        c = col.lower()
        if "flag" in c:
            groups["TCP Flags & Handshake"].append(col)
        elif "iat" in c or "duration" in c:
            groups["Flow Timing & IAT"].append(col)
        elif "active" in c or "idle" in c:
            groups["Active & Idle Bursts"].append(col)
        elif any(k in c for k in ("port", "header", "init_win", "min_seg_size")):
            groups["Port & Header Structure"].append(col)
        elif any(k in c for k in ("packet length", "packet size", "segment size")):
            groups["Packet Size & Payload"].append(col)
        else:
            groups["Traffic Volume & Rate"].append(col)

    return groups


class NetworkAnomalyDetector:
    """Unified prediction interface for SHAP, LIME, and live flow evaluation."""

    def __init__(self, model_name: str = "xgboost", models_dir: Union[str, Path] = MODELS_DIR):
        if model_name not in MODEL_FILES:
            raise ValueError(f"Unknown model '{model_name}'. Choose from {list(MODEL_FILES.keys())}")

        self.model_name = model_name
        self.models_dir = Path(models_dir)

        with open(self.models_dir / "feature_schema.json", "r", encoding="utf-8") as f:
            self.schema = json.load(f)
        self.feature_names: List[str] = self.schema["features"]
        self.class_names: List[str] = ["BENIGN", "ATTACK"]
        self.model = joblib.load(self.models_dir / MODEL_FILES[model_name])

        self.iso_threshold = 0.0
        if model_name == "isolation_forest":
            with open(self.models_dir / "isolation_forest_meta.json", "r", encoding="utf-8") as f:
                self.iso_threshold = float(json.load(f)["threshold"])

    def _to_dataframe(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[self.feature_names].astype(np.float32)
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return pd.DataFrame(arr, columns=self.feature_names)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return shape (N, 2) array of [P(BENIGN), P(ATTACK)] for LIME/SHAP compatibility."""
        df_X = self._to_dataframe(X)
        if self.model_name == "isolation_forest":
            scores = -self.model.decision_function(df_X)
            # Sigmoid centered at validation-tuned threshold so >= 0.5 aligns with predict()
            probs_attack = 1.0 / (1.0 + np.exp(-10.0 * (scores - self.iso_threshold)))
            return np.column_stack([1.0 - probs_attack, probs_attack])
        return self.model.predict_proba(df_X)

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (0 = BENIGN, 1 = ATTACK)."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(np.int8)

    def predict_with_timing(self, X: Union[pd.DataFrame, np.ndarray]) -> dict:
        """Run inference and measure per-flow detection latency."""
        t0 = time.perf_counter()
        probs = self.predict_proba(X)[:, 1]
        preds = (probs >= 0.5).astype(np.int8)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predictions": preds,
            "attack_probabilities": probs,
            "total_ms": round(elapsed_ms, 4),
            "ms_per_flow": round(elapsed_ms / len(preds), 6),
        }

    def get_model(self):
        """Expose underlying estimator for shap.TreeExplainer."""
        return self.model

    def get_feature_groups(self) -> Dict[str, List[str]]:
        groups_path = self.models_dir / "feature_groups.json"
        if groups_path.exists():
            with open(groups_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return build_feature_groups(self.feature_names)


def export_handover_artifacts() -> None:
    """Save feature_groups.json, a stratified XAI evaluation sample, and run smoke tests."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    feature_cols = schema["features"]

    # 1. Save protocol-level feature grouping
    groups = build_feature_groups(feature_cols)
    mapped_count = sum(len(v) for v in groups.values())
    assert mapped_count == len(feature_cols), f"Expected {len(feature_cols)} features, mapped {mapped_count}"

    groups_path = MODELS_DIR / "feature_groups.json"
    with open(groups_path, "w", encoding="utf-8") as f:
        json.dump(groups, f, indent=2)

    print("Feature groups saved to models/feature_groups.json:")
    for g_name, cols in groups.items():
        print(f"  - {g_name}: {len(cols)} features")

    # 2. Export a compact stratified test sample (up to 100 flows/class) for Zainab's XAI dev
    test_df = pd.read_parquet(DATA_DIR / "test.parquet")
    sample_parts = []
    for label, grp in test_df.groupby("Label"):
        n_take = min(len(grp), 200 if label == "BENIGN" else 80)
        sample_parts.append(grp.sample(n=n_take, random_state=42))
    xai_sample = pd.concat(sample_parts, ignore_index=True)

    sample_path = RESULTS_DIR / "xai_handover_sample.csv"
    xai_sample.to_csv(sample_path, index=False)
    print(f"\nSaved {len(xai_sample):,} stratified test flows across {xai_sample['Label'].nunique()} classes -> {sample_path}")

    # 3. Smoke-test all 3 models on both DataFrame and NumPy inputs (LIME compatibility check)
    X_df = xai_sample[feature_cols].head(20)
    X_np = X_df.to_numpy()
    y_true = xai_sample["Binary_Label"].head(20).to_numpy()

    print("\nRunning inference smoke tests (DataFrame + NumPy LIME-style input):")
    for name in MODEL_FILES:
        det = NetworkAnomalyDetector(model_name=name)
        res_df = det.predict_with_timing(X_df)
        probs_np = det.predict_proba(X_np)
        assert probs_np.shape == (20, 2), f"Bad predict_proba shape for {name}: {probs_np.shape}"
        assert np.allclose(res_df["attack_probabilities"], probs_np[:, 1], atol=1e-5)
        acc = (res_df["predictions"] == y_true).mean() * 100
        print(f"  [OK] {name:<17} | 20-flow sample acc: {acc:5.1f}% | latency: {res_df['ms_per_flow']:.4f} ms/flow")


if __name__ == "__main__":
    export_handover_artifacts()