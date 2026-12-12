import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from lab.extract_and_evaluate import extract_cic_flows, parse_pcap_packets
from protocol_rules import generate_operator_alert
from xai_explainer import ProtocolXAIExplainer

st.set_page_config(
    page_title="Protocol-Aware Network Anomaly XAI",
    page_icon="🛡️",
    layout="wide",
)

LAB_PCAPS = {
    "Normal HTTP Browsing (normal_browsing.pcap)": Path("lab/pcaps/normal_browsing.pcap"),
    "Normal Bulk Transfer (iperf_transfer.pcap)": Path("lab/pcaps/iperf_transfer.pcap"),
    "Nmap Port Scan Attack (nmap_scan.pcap)": Path("lab/pcaps/nmap_scan.pcap"),
    "hping3 SYN Flood Attack (hping3_synflood.pcap)": Path("lab/pcaps/hping3_synflood.pcap"),
}


@st.cache_resource
def load_explainer(model_name: str) -> ProtocolXAIExplainer:
    return ProtocolXAIExplainer(model_name)


@st.cache_data(show_spinner=False)
def run_pcap_pipeline(pcap_bytes: bytes, source_name: str, model_name: str):
    explainer = load_explainer(model_name)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pcap") as tmp:
        tmp.write(pcap_bytes)
        tmp_path = Path(tmp.name)

    try:
        t0 = time.perf_counter()
        packets = parse_pcap_packets(tmp_path)
        flows = extract_cic_flows(
            packets,
            label="LIVE_TELEMETRY",
            binary_label=0,
            source_pcap=source_name,
        )
        extract_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        tmp_path.unlink(missing_ok=True)

    if not flows:
        return len(packets), extract_ms, pd.DataFrame(), []

    flow_df = pd.DataFrame(flows)
    shap_results = explainer.explain_shap(flow_df)

    records = []
    for i, exp in enumerate(shap_results):
        alert = generate_operator_alert(exp, flow_df.iloc[i])
        records.append(
            {
                "Flow ID": i,
                "Dst Port": int(flow_df.iloc[i]["Destination Port"]),
                "Fwd Pkts": int(flow_df.iloc[i]["Total Fwd Packets"]),
                "Bwd Pkts": int(flow_df.iloc[i]["Total Backward Packets"]),
                "Duration (ms)": round(flow_df.iloc[i]["Flow Duration"] / 1000.0, 2),
                "Decision": alert["status"],
                "Attack Prob": round(float(alert["attack_prob"]), 4),
                "Top Protocol Group": exp["top_group"],
                "Group Score": round(float(exp["top_group_score"]), 4),
                "Suggested Attack": alert["suggested_attack"],
                "Explanation": alert["explanation"],
                "Operator Action": alert["recommended_action"],
                "SHAP Latency (ms)": round(float(exp["latency_ms"]), 4),
            }
        )

    return len(packets), extract_ms, pd.DataFrame(records), shap_results


# --- Sidebar ---
st.sidebar.title("Telemetry Controls")

available_models = [p.stem for p in sorted(Path("models").glob("*.joblib")) if "iso" not in p.name.lower()]
default_idx = available_models.index("xgboost_lab_adapted") if "xgboost_lab_adapted" in available_models else 0
selected_model = st.sidebar.selectbox("Detection Model", available_models, index=default_idx)

source_mode = st.sidebar.radio(
    "Packet Capture Source",
    ["Virtual Lab Scenario", "Upload Custom .pcap"],
)

pcap_bytes = None
source_label = ""

if source_mode == "Virtual Lab Scenario":
    choice = st.sidebar.selectbox("Select Lab Capture", list(LAB_PCAPS.keys()))
    pcap_path = LAB_PCAPS[choice]
    if pcap_path.exists():
        pcap_bytes = pcap_path.read_bytes()
        source_label = pcap_path.name
    else:
        st.sidebar.error(f"Missing file: {pcap_path}")
else:
    uploaded = st.sidebar.file_uploader("Upload .pcap file", type=["pcap", "cap"])
    if uploaded is not None:
        pcap_bytes = uploaded.getvalue()
        source_label = uploaded.name

filter_option = st.sidebar.selectbox("Table Filter", ["All Flows", "Flagged Attacks Only", "Benign Only"])

st.sidebar.divider()
st.sidebar.caption("EE-353 | Protocol-Aware Explainable Network Anomaly Detection (Armish & Zainab)")

# --- Header ---
st.title("Protocol-Aware Explainable Network Anomaly Detection")
st.markdown(
    "End-to-end telemetry pipeline: **Raw PCAP → Bidirectional Flow Features → ML Detector → "
    "Protocol-Grouped SHAP → Operator Action**"
)

tab_live, tab_bench = st.tabs(["Live Telemetry & XAI Console", "Validation & XAI Benchmarks"])

with tab_live:
    if pcap_bytes is None:
        st.info("Select a virtual lab capture or upload a `.pcap` file in the sidebar to begin.")
    else:
        with st.spinner(f"Parsing packets and computing protocol-level SHAP explanations for {source_label}..."):
            n_pkts, extract_ms, res_df, shap_results = run_pcap_pipeline(
                pcap_bytes, source_label, selected_model
            )

        if res_df.empty:
            st.warning("No IPv4 TCP/UDP flows were found in this capture.")
        else:
            n_flows = len(res_df)
            n_attacks = int((res_df["Decision"] == "ATTACK").sum())
            avg_shap = res_df["SHAP Latency (ms)"].mean()

            # KPI Row
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Packets Parsed", f"{n_pkts:,}", f"{extract_ms:.1f} ms extraction")
            k2.metric("Bidirectional Flows", f"{n_flows:,}")
            k3.metric(
                "Flagged Attack Flows",
                f"{n_attacks:,}",
                f"{(n_attacks / n_flows) * 100:.1f}% of traffic",
                delta_color="inverse" if n_attacks > 0 else "normal",
            )
            k4.metric("Avg SHAP Latency", f"{avg_shap:.3f} ms/flow")

            st.divider()

            # Flow Inspector
            st.subheader("Flow-Level Protocol Explanation & Operator Action")
            default_flow = (
                int(res_df[res_df["Decision"] == "ATTACK"].sort_values("Attack Prob", ascending=False)["Flow ID"].iloc[0])
                if n_attacks > 0
                else 0
            )
            selected_flow_id = st.selectbox(
                "Inspect Flow ID (auto-selected highest-confidence flow)",
                options=res_df["Flow ID"].tolist(),
                index=default_flow,
            )

            row = res_df.iloc[selected_flow_id]
            exp_obj = shap_results[selected_flow_id]

            col_alert, col_chart = st.columns([1.3, 1.0])

            with col_alert:
                if row["Decision"] == "ATTACK":
                    st.error(
                        f"**ALERT — {row['Suggested Attack']}** | "
                        f"Confidence: **{row['Attack Prob'] * 100:.2f}%** (Dst Port `{row['Dst Port']}`)"
                    )
                else:
                    st.success(
                        f"**BENIGN TRAFFIC** | "
                        f"Attack Probability: **{row['Attack Prob'] * 100:.2f}%** (Dst Port `{row['Dst Port']}`)"
                    )

                st.markdown(f"**Primary Protocol Behavior Group:** `{row['Top Protocol Group']}` (`{row['Group Score']:+.4f}`)")
                st.markdown(f"**Protocol-Level Explanation:** {row['Explanation']}")
                st.info(f"**Recommended Operator Action:** {row['Operator Action']}")

            with col_chart:
                st.markdown("**Protocol Behavior Group Attribution**")
                group_scores = None
                for key in ("group_scores", "protocol_scores", "all_groups", "scores"):
                    if isinstance(exp_obj.get(key), dict) and exp_obj[key]:
                        group_scores = exp_obj[key]
                        break

                if group_scores:
                    chart_df = pd.DataFrame(
                        {"Protocol Group": list(group_scores.keys()), "SHAP Contribution": list(group_scores.values())}
                    ).sort_values("SHAP Contribution", ascending=True)
                    st.bar_chart(chart_df.set_index("Protocol Group"), horizontal=True)
                else:
                    chart_df = pd.DataFrame(
                        {
                            "Protocol Group": [row["Top Protocol Group"]],
                            "SHAP Contribution": [row["Group Score"]],
                        }
                    )
                    st.bar_chart(chart_df.set_index("Protocol Group"), horizontal=True)

            st.divider()

            # Filtered Telemetry Table
            st.subheader("Extracted Flow Telemetry & Decisions")
            view_df = res_df.copy()
            if filter_option == "Flagged Attacks Only":
                view_df = view_df[view_df["Decision"] == "ATTACK"]
            elif filter_option == "Benign Only":
                view_df = view_df[view_df["Decision"] == "BENIGN"]

            st.dataframe(view_df, use_container_width=True, height=340)
            st.download_button(
                "Download Explanations CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(source_label).stem}_xai_report.csv",
                mime="text/csv",
            )

with tab_bench:
    st.subheader("Detection Performance: Zero-Shot vs. Domain-Adapted Live Lab")
    lab_eval_path = Path("results/metrics/lab_evaluation.csv")
    if lab_eval_path.exists():
        st.dataframe(pd.read_csv(lab_eval_path), use_container_width=True)

    st.subheader("Protocol-Grouped XAI Evaluation (Raw Features vs. 6 Protocol Domains)")
    xai_eval_path = Path("results/xai_evaluation_metrics.csv")
    if xai_eval_path.exists():
        st.dataframe(pd.read_csv(xai_eval_path), use_container_width=True)

    cm_fig_path = Path("results/figures/lab_confusion_matrices.png")
    if cm_fig_path.exists():
        st.subheader("Live Virtual Lab Confusion Matrices")
        st.image(str(cm_fig_path), use_container_width=True)