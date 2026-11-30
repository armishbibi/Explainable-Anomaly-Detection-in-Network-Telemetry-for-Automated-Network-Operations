import sys
import time
from pathlib import Path

import pandas as pd

from lab.extract_and_evaluate import extract_cic_flows, parse_pcap_packets
from protocol_rules import generate_operator_alert
from xai_explainer import ProtocolXAIExplainer

DEFAULT_PCAPS = [
    Path("lab/pcaps/normal_browsing.pcap"),
    Path("lab/pcaps/iperf_transfer.pcap"),
    Path("lab/pcaps/nmap_scan.pcap"),
    Path("lab/pcaps/hping3_synflood.pcap"),
]


def analyze_pcap(pcap_path: Path, explainer: ProtocolXAIExplainer) -> None:
    if not pcap_path.exists():
        print(f"[ERROR] PCAP file not found: {pcap_path}")
        return

    print("\n" + "=" * 82)
    print(f"END-TO-END TELEMETRY ANALYSIS: {pcap_path.name}")
    print("=" * 82)

    # 1. Packet Parsing & Bidirectional Flow Feature Extraction
    t0 = time.perf_counter()
    packets = parse_pcap_packets(pcap_path)
    flows = extract_cic_flows(packets, label="LIVE_CAPTURE", binary_label=0, source_pcap=pcap_path.name)
    extract_ms = (time.perf_counter() - t0) * 1000.0

    if not flows:
        print("No IPv4 TCP/UDP flows extracted.")
        return

    flow_df = pd.DataFrame(flows)

    # 2. ML Anomaly Detection + Protocol-Grouped SHAP Attribution
    shap_results = explainer.explain_shap(flow_df)

    # 3. Protocol Rule Engine & Operator Action Generation
    alerts = []
    for i, exp in enumerate(shap_results):
        alert = generate_operator_alert(exp, flow_df.iloc[i])
        alerts.append({
            "flow_id": i,
            "dst_port": int(flow_df.iloc[i]["Destination Port"]),
            "status": alert["status"],
            "attack_prob": alert["attack_prob"],
            "top_group": exp["top_group"],
            "top_group_score": exp["top_group_score"],
            "suggested_attack": alert["suggested_attack"],
            "explanation": alert["explanation"],
            "recommended_action": alert["recommended_action"],
            "shap_ms": exp["latency_ms"],
        })

    res_df = pd.DataFrame(alerts)
    n_total = len(res_df)
    n_attack = int((res_df["status"] == "ATTACK").sum())
    n_benign = n_total - n_attack
    avg_shap_ms = res_df["shap_ms"].mean()

    print(f"Packets Parsed     : {len(packets):,} packets -> {n_total:,} bidirectional flows ({extract_ms:.1f} ms)")
    print(f"Detection Summary  : {n_attack:,} ATTACK flows | {n_benign:,} BENIGN flows")
    print(f"Avg XAI Latency    : {avg_shap_ms:.3f} ms/flow (Protocol-Grouped SHAP)")

    if n_attack > 0:
        rep = res_df[res_df["status"] == "ATTACK"].sort_values("attack_prob", ascending=False).iloc[0]
        print("\n--- Representative Attack Alert & Operator Action ---")
    else:
        rep = res_df.iloc[0]
        print("\n--- Representative Benign Baseline Report ---")

    print(f"Sample Flow        : Flow #{rep['flow_id']} (Dst Port {rep['dst_port']})")
    print(f"Detector Decision  : {rep['status']} (P(Attack) = {rep['attack_prob']:.4f})")
    print(f"Top Protocol Group : {rep['top_group']} ({rep['top_group_score']:+.3f})")
    print(f"Suggested Attack   : {rep['suggested_attack']}")
    print(f"Plain Explanation  : {rep['explanation']}")
    print(f"Operator Action    : {rep['recommended_action']}")


def main() -> None:
    print("Initializing Protocol-Aware Explainable Network Anomaly Detector...")
    explainer = ProtocolXAIExplainer("xgboost_lab_adapted")

    pcap_targets = [Path(arg) for arg in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_PCAPS
    for pcap in pcap_targets:
        analyze_pcap(pcap, explainer)

    print("\n" + "=" * 82)
    print("END-TO-END DEMO COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    main()