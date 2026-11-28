import pandas as pd
from xai_explainer import ProtocolXAIExplainer


# Maps each protocol behavior group to domain semantics, likely attack family, and operator mitigation
GROUP_ACTION_RULES = {
    "TCP Flags & Handshake": {
        "behavior_summary": "Abnormal TCP control-flag distribution or incomplete connection handshakes",
        "default_attack": "SYN Flood / Port Scan",
        "action": "Enable SYN cookies, rate-limit half-open TCP connections, or temporarily block source IP.",
    },
    "Port & Header Structure": {
        "behavior_summary": "Unusual destination port targeting or anomalous packet header lengths",
        "default_attack": "Port Scan / Reconnaissance",
        "action": "Block probing source IP at perimeter firewall and alert on multi-port sweep activity.",
    },
    "Traffic Volume & Rate": {
        "behavior_summary": "Extreme packet-per-second or byte-per-second throughput spike",
        "default_attack": "Volumetric DoS / DDoS",
        "action": "Apply upstream rate-limiting / QoS throttling and divert traffic through DDoS scrubbing.",
    },
    "Flow Timing & IAT": {
        "behavior_summary": "Highly regular or abnormally compressed inter-arrival times (IAT) between packets",
        "default_attack": "DoS / Automated Beaconing",
        "action": "Throttle flow rate from source host and inspect endpoint for automated flood or C2 scripts.",
    },
    "Packet Size & Payload": {
        "behavior_summary": "Atypical payload lengths or uniform/oversized packet structures",
        "default_attack": "Bot / Web / Payload Exploit",
        "action": "Inspect payload via DPI/WAF rules, isolate suspected compromised host, and block C2 destination.",
    },
    "Active & Idle Bursts": {
        "behavior_summary": "Suspicious alternation between active transmission bursts and idle sleep intervals",
        "default_attack": "Bot / C2 Heartbeat",
        "action": "Quarantine internal host for malware triage and block outbound C2 session.",
    },
}


def refine_attack_type(top_group: str, second_group: str, flow_row: pd.Series) -> str:
    """Refines the suggested attack class using the top two protocol groups and key flow indicators."""
    syn_count = float(flow_row.get("SYN Flag Count", 0))
    pkt_rate = float(flow_row.get("Flow Packets/s", 0))
    fwd_pkts = float(flow_row.get("Total Fwd Packets", 0))

    if top_group == "TCP Flags & Handshake":
        if syn_count >= 1 and pkt_rate > 1000:
            return "SYN Flood (DoS)"
        return "Port Scan / TCP Probe"

    if top_group == "Port & Header Structure":
        if fwd_pkts <= 5:
            return "Port Scan / Reconnaissance"
        return "Service Probe / Header Anomaly"

    if top_group == "Traffic Volume & Rate":
        if syn_count >= 1:
            return "SYN Flood / High-Rate DoS"
        return "Volumetric DoS / DDoS"

    if top_group == "Flow Timing & IAT":
        if pkt_rate > 500:
            return "High-Frequency DoS Flood"
        return "Slowloris / Automated Beaconing"

    if top_group == "Packet Size & Payload":
        if second_group == "Flow Timing & IAT":
            return "Bot / C2 Beaconing"
        return "Web Attack / Payload Anomaly"

    if top_group == "Active & Idle Bursts":
        return "Botnet / Periodic C2 Traffic"

    return GROUP_ACTION_RULES.get(top_group, {}).get("default_attack", "Unknown Anomaly")


def generate_operator_alert(explanation: dict, flow_row: pd.Series) -> dict:
    """Converts a grouped SHAP/LIME explanation into a plain-English alert and operator action."""
    if explanation["predicted_label"] == "BENIGN":
        return {
            "status": "BENIGN",
            "attack_prob": round(explanation["attack_prob"], 4),
            "suggested_attack": "None (Normal Traffic)",
            "primary_behavior": explanation["top_group"],
            "explanation": "Traffic matches normal baseline protocol behavior.",
            "recommended_action": "No action required; continue standard monitoring.",
        }

    ranked_groups = list(explanation["group_scores"].items())
    top_group, top_score = ranked_groups[0]
    second_group, second_score = ranked_groups[1]

    rule = GROUP_ACTION_RULES[top_group]
    suggested_attack = refine_attack_type(top_group, second_group, flow_row)

    sentence = (
        f"ALERT ({explanation['attack_prob']*100:.1f}% confidence): "
        f"Flagged primarily due to '{top_group}' (score {top_score:+.2f}), "
        f"with secondary contribution from '{second_group}' ({second_score:+.2f}). "
        f"{rule['behavior_summary']} — likely {suggested_attack}."
    )

    return {
        "status": "ATTACK",
        "attack_prob": round(explanation["attack_prob"], 4),
        "suggested_attack": suggested_attack,
        "primary_behavior": top_group,
        "secondary_behavior": second_group,
        "explanation": sentence,
        "recommended_action": rule["action"],
    }


if __name__ == "__main__":
    df = pd.read_csv("results/xai_handover_sample.csv")
    explainer = ProtocolXAIExplainer("xgboost")

    # Test across 5 diverse attack rows in CIC-IDS2017
    sample_attacks = df[df["Binary_Label"] == 1].groupby("Label").head(1).head(5).reset_index(drop=True)
    shap_explanations = explainer.explain_shap(sample_attacks)

    for i, exp in enumerate(shap_explanations):
        alert = generate_operator_alert(exp, sample_attacks.loc[i])
        print(f"\n[Ground Truth: {sample_attacks.loc[i, 'Label']}]")
        print(f"Suggested Type : {alert['suggested_attack']}")
        print(f"Explanation    : {alert['explanation']}")
        print(f"Operator Action: {alert['recommended_action']}")