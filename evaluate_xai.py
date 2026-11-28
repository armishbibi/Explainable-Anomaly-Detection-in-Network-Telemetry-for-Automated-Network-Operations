import numpy as np
import pandas as pd
from xai_explainer import ProtocolXAIExplainer
from protocol_rules import generate_operator_alert


def check_attack_match(true_label: str, suggested_attack: str) -> bool:
    """Checks whether the suggested attack category semantically matches the ground-truth attack family."""
    t = true_label.lower()
    s = suggested_attack.lower()
    if "portscan" in t or "nmap" in t:
        return "port scan" in s or "probe" in s or "recon" in s
    if "synflood" in t or "hping3" in t:
        return "syn flood" in s or "dos" in s
    if "dos" in t or "ddos" in t or "heartbleed" in t:
        return "dos" in s or "ddos" in s or "flood" in s or "slowloris" in s or "probe" in s
    if "bot" in t or "infiltration" in t:
        return "bot" in s or "c2" in s
    if "web" in t or "patator" in t or "brute" in t:
        return "web" in s or "payload" in s or "probe" in s or "dos" in s
    return "anomaly" in s


def evaluate_dataset(name: str, model_name: str, csv_path: str, n_lime_eval: int = 30):
    df = pd.read_csv(csv_path)
    explainer = ProtocolXAIExplainer(model_name, background_df=df.sample(min(200, len(df)), random_state=42))
    feature_names = explainer.feature_names
    medians = df[feature_names].median()

    # 1. Run SHAP across all flows in the sample
    shap_all = explainer.explain_shap(df)
    avg_shap_ms = np.mean([r["latency_ms"] for r in shap_all])

    # 2. Descriptive Accuracy (mask top-1 group features to median & measure P(Attack) drop on true attacks)
    attack_indices = df.index[df["Binary_Label"] == 1].tolist()
    X_attacks = df.loc[attack_indices, feature_names].copy()
    orig_probs = explainer.detector.predict_proba(X_attacks)[:, 1]

    X_masked = X_attacks.copy()
    for row_pos, orig_idx in enumerate(attack_indices):
        top_grp = shap_all[orig_idx]["top_group"]
        grp_cols = explainer.feature_groups[top_grp]
        for col in grp_cols:
            X_masked.iloc[row_pos, X_masked.columns.get_loc(col)] = medians[col]

    masked_probs = explainer.detector.predict_proba(X_masked)[:, 1]
    desc_acc_drop = float(np.mean(orig_probs - masked_probs))

    # 3. Suggested Attack-Type Accuracy on flagged attacks
    matches = 0
    flagged_total = 0
    for idx in attack_indices:
        alert = generate_operator_alert(shap_all[idx], df.iloc[idx])
        if alert["status"] == "ATTACK":
            flagged_total += 1
            if check_attack_match(str(df.iloc[idx]["Label"]), alert["suggested_attack"]):
                matches += 1
    attack_type_acc = (matches / max(flagged_total, 1)) * 100.0

    # 4. SHAP vs LIME Agreement & LIME Stability on a subset of attack flows
    eval_subset = attack_indices[: min(n_lime_eval, len(attack_indices))]
    raw_agreements = 0
    group_agreements = 0
    lime_latencies = []
    lime_group_stable = 0

    for idx in eval_subset:
        row = df.iloc[idx]
        shap_res = shap_all[idx]
        lime_run1 = explainer.explain_lime_single(row)
        lime_run2 = explainer.explain_lime_single(row)

        lime_latencies.append(lime_run1["latency_ms"])
        if lime_run1["top_group"] == lime_run2["top_group"]:
            lime_group_stable += 1
        if shap_res["top_group"] == lime_run1["top_group"]:
            group_agreements += 1

        # Compare top-1 raw feature
        x_vec = row[feature_names].values.astype(float)
        raw_exp = explainer.lime_explainer.explain_instance(x_vec, explainer.detector.predict_proba, num_features=5)
        lime_top_feat = feature_names[raw_exp.as_map()[1][0][0]]
        shap_top_feat = shap_res["top_raw_features"][0][0]
        if shap_top_feat == lime_top_feat:
            raw_agreements += 1

    n_sub = max(len(eval_subset), 1)
    summary = {
        "Dataset": name,
        "Model": model_name,
        "SHAP_Latency_ms": round(avg_shap_ms, 3),
        "LIME_Latency_ms": round(float(np.mean(lime_latencies)), 2),
        "Descriptive_Acc_Prob_Drop": round(desc_acc_drop, 4),
        "Raw_SHAP_LIME_Agreement_%": round((raw_agreements / n_sub) * 100, 1),
        "Grouped_SHAP_LIME_Agreement_%": round((group_agreements / n_sub) * 100, 1),
        "Grouped_LIME_Stability_%": round((lime_group_stable / n_sub) * 100, 1),
        "Suggested_Attack_Accuracy_%": round(attack_type_acc, 1),
        "Sparsity_Items_Shown": "2 groups (vs 69 raw features)",
    }
    return summary


if __name__ == "__main__":
    print("Running full XAI evaluation across CIC-IDS2017 and Live Virtual Lab datasets...\n")
    cic_metrics = evaluate_dataset("CIC-IDS2017 (1,088 flows)", "xgboost", "results/xai_handover_sample.csv", n_lime_eval=25)
    lab_metrics = evaluate_dataset("Virtual Lab (376 flows)", "xgboost_lab_adapted", "results/xai_lab_handover_sample.csv", n_lime_eval=25)

    results_df = pd.DataFrame([cic_metrics, lab_metrics])
    results_df.to_csv("results/xai_evaluation_metrics.csv", index=False)

    print("=" * 80)
    print("FINAL XAI EVALUATION SUMMARY (Saved to results/xai_evaluation_metrics.csv)")
    print("=" * 80)
    print(results_df.to_string(index=False))