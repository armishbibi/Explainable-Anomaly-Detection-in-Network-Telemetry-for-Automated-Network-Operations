import time
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from predict import NetworkAnomalyDetector


class ProtocolXAIExplainer:
    """Computes SHAP and LIME explanations and aggregates them into protocol behavior groups."""

    def __init__(self, model_name: str = "xgboost", background_df: pd.DataFrame | None = None):
        self.detector = NetworkAnomalyDetector(model_name)
        self.model = self.detector.get_model()
        self.feature_names = self.detector.feature_names
        self.feature_groups = self.detector.get_feature_groups()

        # SHAP TreeExplainer for fast, exact tree attributions
        self.shap_explainer = shap.TreeExplainer(self.model)

        # Optional LIME TabularExplainer (requires a small background dataset)
        self.lime_explainer = None
        if background_df is not None:
            X_bg = background_df[self.feature_names].values
            self.lime_explainer = LimeTabularExplainer(
                training_data=X_bg,
                feature_names=self.feature_names,
                class_names=["BENIGN", "ATTACK"],
                mode="classification",
                random_state=42,
            )

    def _extract_attack_shap(self, raw_shap) -> np.ndarray:
        """Normalizes SHAP output across SHAP versions into a 2D array (n_samples, n_features) for class 1 (ATTACK)."""
        if isinstance(raw_shap, list):
            return np.asarray(raw_shap[1])
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    def aggregate_to_groups(self, feature_scores: np.ndarray) -> dict[str, float]:
        """Sums individual feature attributions into the 6 protocol-level behavior groups."""
        score_map = dict(zip(self.feature_names, feature_scores))
        group_scores = {}
        for group_name, cols in self.feature_groups.items():
            group_scores[group_name] = float(sum(score_map.get(c, 0.0) for c in cols))
        return dict(sorted(group_scores.items(), key=lambda x: x[1], reverse=True))

    def explain_shap(self, X: pd.DataFrame) -> list[dict]:
        """Runs SHAP on a DataFrame of flows and returns feature + grouped attributions with latency."""
        X_ordered = X[self.feature_names]
        probs = self.detector.predict_proba(X_ordered)[:, 1]

        t0 = time.perf_counter()
        raw_shap = self.shap_explainer.shap_values(X_ordered)
        total_time = time.perf_counter() - t0
        per_flow_ms = (total_time / max(len(X_ordered), 1)) * 1000.0

        shap_matrix = self._extract_attack_shap(raw_shap)
        results = []

        for i in range(len(X_ordered)):
            row_scores = shap_matrix[i]
            group_scores = self.aggregate_to_groups(row_scores)
            top_group = next(iter(group_scores))

            # Top 5 raw features pushing toward ATTACK
            feat_pairs = sorted(
                zip(self.feature_names, row_scores),
                key=lambda x: x[1],
                reverse=True,
            )[:5]

            results.append({
                "flow_index": i,
                "attack_prob": float(probs[i]),
                "predicted_label": "ATTACK" if probs[i] >= 0.5 else "BENIGN",
                "top_group": top_group,
                "top_group_score": group_scores[top_group],
                "group_scores": group_scores,
                "top_raw_features": [(f, round(float(s), 4)) for f, s in feat_pairs],
                "latency_ms": round(per_flow_ms, 3),
            })
        return results

    def explain_lime_single(self, flow_row: pd.Series, num_features: int = 15) -> dict:
        """Runs LIME on a single flow Series and aggregates weights into protocol groups."""
        if self.lime_explainer is None:
            raise ValueError("Pass background_df when initializing ProtocolXAIExplainer to use LIME.")

        x_vec = flow_row[self.feature_names].values.astype(float)
        t0 = time.perf_counter()
        exp = self.lime_explainer.explain_instance(
            data_row=x_vec,
            predict_fn=self.detector.predict_proba,
            num_features=num_features,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        full_scores = np.zeros(len(self.feature_names))
        for feat_idx, weight in exp.as_map()[1]:
            full_scores[feat_idx] = weight

        group_scores = self.aggregate_to_groups(full_scores)
        top_group = next(iter(group_scores))
        return {
            "top_group": top_group,
            "top_group_score": group_scores[top_group],
            "group_scores": group_scores,
            "latency_ms": round(latency_ms, 3),
        }


if __name__ == "__main__":
    df = pd.read_csv("results/xai_handover_sample.csv")
    explainer = ProtocolXAIExplainer("xgboost", background_df=df.sample(200, random_state=42))

    # Test on the first 5 attack rows in the sample
    attacks = df[df["Binary_Label"] == 1].head(5).reset_index(drop=True)
    shap_out = explainer.explain_shap(attacks)

    for idx, res in enumerate(shap_out):
        true_type = attacks.loc[idx, "Label"]
        lime_res = explainer.explain_lime_single(attacks.loc[idx])
        print(f"\n--- Flow {idx} | True Attack: {true_type} | Prob: {res['attack_prob']:.4f} ---")
        print(f"SHAP Top Group : {res['top_group']} ({res['top_group_score']:+.3f}) [{res['latency_ms']} ms]")
        print(f"LIME Top Group : {lime_res['top_group']} ({lime_res['top_group_score']:+.3f}) [{lime_res['latency_ms']} ms]")
        print(f"Top 3 Raw SHAP : {res['top_raw_features'][:3]}")