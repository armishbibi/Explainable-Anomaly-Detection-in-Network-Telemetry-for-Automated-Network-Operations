import pandas as pd
from xai_explainer import ProtocolXAIExplainer
from protocol_rules import generate_operator_alert


def main():
    lab_df = pd.read_csv("results/xai_lab_handover_sample.csv")
    print(f"Loaded {len(lab_df)} live virtual lab flows.")
    print("Traffic breakdown:\n", lab_df["Label"].value_counts(), "\n")

    # Initialize explainer with the domain-adapted lab XGBoost model
    explainer = ProtocolXAIExplainer("xgboost_lab_adapted")
    shap_results = explainer.explain_shap(lab_df)

    records = []
    for i, exp in enumerate(shap_results):
        row = lab_df.iloc[i]
        alert = generate_operator_alert(exp, row)
        records.append({
            "flow_id": i,
            "true_label": row["Label"],
            "predicted_status": alert["status"],
            "attack_prob": alert["attack_prob"],
            "top_protocol_group": exp["top_group"],
            "top_group_score": round(exp["top_group_score"], 4),
            "suggested_attack": alert["suggested_attack"],
            "explanation": alert["explanation"],
            "recommended_action": alert["recommended_action"],
            "shap_latency_ms": exp["latency_ms"],
        })

    out_df = pd.DataFrame(records)
    out_path = "results/lab_xai_explanations.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved full live-lab XAI results to: {out_path}")
    print(f"Average SHAP explanation latency: {out_df['shap_latency_ms'].mean():.3f} ms/flow\n")

    # Print 1 representative demo alert for each traffic class
    print("=" * 75)
    print("LIVE VIRTUAL LAB DEMO — PROTOCOL-LEVEL EXPLANATIONS & OPERATOR ACTIONS")
    print("=" * 75)
    for label in lab_df["Label"].unique():
        sample = out_df[out_df["true_label"] == label].iloc[0]
        print(f"\n[Traffic Class: {label}]")
        print(f"Detector Decision : {sample['predicted_status']} (P(Attack) = {sample['attack_prob']:.4f})")
        print(f"Top Behavior Group: {sample['top_protocol_group']} ({sample['top_group_score']:+.3f})")
        print(f"Suggested Type    : {sample['suggested_attack']}")
        print(f"Alert Message     : {sample['explanation']}")
        print(f"Operator Action   : {sample['recommended_action']}")


if __name__ == "__main__":
    main()