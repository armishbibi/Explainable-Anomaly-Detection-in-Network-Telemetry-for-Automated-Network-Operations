import pandas as pd
from xai_explainer import ProtocolXAIExplainer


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
        "default_attack": "DoS / Payload Exploit / Bot",
        "action": "Inspect payload via DPI/WAF rules, rate-limit offending flood, or isolate compromised host.",
    },
    "Active & Idle Bursts": {
        "behavior_summary": "Suspicious alternation between active transmission bursts and idle sleep intervals",
        "default_attack": "DoS / Periodic C2 Bursts",
        "action": "Throttle bursty flow rates at gateway and inspect host for automated DoS or C2 scripts.",
    },
}


def refine_attack_type(top_group: str, second_group: str, flow_row: pd.Series) -> tuple[str, str]:
    """Refines the suggested attack class and tailored operator action using top groups + flow stats."""
    syn_count = float(flow_row.get("SYN Flag Count", 0))
    psh_count = float(flow_row.get("PSH Flag Count", 0))
    pkt_rate = float(flow_row.get("Flow Packets/s", 0))
    fwd_pkts = float(flow_row.get("Total Fwd Packets", 0))
    bwd_pkts = float(flow_row.get("Total Backward Packets", 0))
    avg_pkt_size = float(flow_row.get("Average Packet Size", 0))

    if top_group == "TCP Flags & Handshake":
        # Repeated SYNs per flow (fwd_pkts >= 2 or syn_count >= 2) indicate SYN flooding; single-SYN probes indicate port scanning
        if syn_count >= 2 or fwd_pkts >= 2:
            return (
                "SYN Flood (DoS)",
                "Enable TCP SYN cookies, rate-limit half-open connections, and drop spoofed SYN bursts.",
            )
        return (
            "Port Scan / TCP Reconnaissance",
            "Block scanning source IP at perimeter firewall and enable port-scan threshold alerts.",
        )

    if top_group == "Port & Header Structure":
        if fwd_pkts <= 3 and avg_pkt_size < 100:
            return (
                "Port Scan / Reconnaissance",
                "Block probing source IP at perimeter firewall and alert on multi-port sweep activity.",
            )
        return (
            "DoS / Service Header Anomaly",
            "Filter malformed/repetitive service requests and rate-limit offending source host.",
        )

    if top_group == "Traffic Volume & Rate":
        if syn_count >= 2:
            return (
                "SYN Flood / High-Rate DoS",
                "Enable SYN cookies and apply upstream ingress rate-limiting on source prefix.",
            )
        return (
            "Volumetric DoS / DDoS",
            "Apply upstream rate-limiting / QoS throttling and divert traffic through DDoS scrubbing.",
        )

    if top_group == "Flow Timing & IAT":
        if pkt_rate > 500 or (fwd_pkts + bwd_pkts) >= 8:
            return (
                "High-Frequency DoS Flood",
                "Throttle packet rate from source host and enforce per-IP connection limits.",
            )
        return (
            "Slowloris / Automated Beaconing",
            "Lower idle connection timeouts on web/reverse proxy and inspect host for C2 scripts.",
        )

    if top_group == "Packet Size & Payload":
        if avg_pkt_size > 300 or (fwd_pkts + bwd_pkts) >= 6:
            return (
                "Volumetric DoS / HTTP Flood",
                "Apply WAF/ingress rate-limiting on repetitive oversized payloads and mitigate flood source.",
            )
        if psh_count >= 1 and avg_pkt_size <= 300:
            return (
                "Bot / C2 Beaconing",
                "Quarantine suspected internal host for malware triage and block outbound C2 destination.",
            )
        return (
            "Web Attack / Payload Anomaly",
            "Inspect payload via DPI/WAF rules, block offending session, and audit endpoint logs.",
        )

    if top_group == "Active & Idle Bursts":
        if avg_pkt_size > 300 or (fwd_pkts + bwd_pkts) >= 8:
            return (
                "Burst DoS / DDoS Flood",
                "Apply burst rate-limiting at perimeter router and block high-volume flood source.",
            )
        return (
            "Botnet / Periodic C2 Traffic",
            "Quarantine internal host for malware triage and block outbound C2 session.",
        )

    rule = GROUP_ACTION_RULES.get(top_group, {})
    return rule.get("default_attack", "Unknown Anomaly"), rule.get("action", "Investigate flagged flow.")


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
    suggested_attack, tailored_action = refine_attack_type(top_group, second_group, flow_row)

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
        "recommended_action": tailored_action,
    }


if __name__ == "__main__":
    df = pd.read_csv("results/xai_handover_sample.csv")
    explainer = ProtocolXAIExplainer("xgboost")
    sample_attacks = df[df["Binary_Label"] == 1].groupby("Label").head(1).head(5).reset_index(drop=True)
    shap_explanations = explainer.explain_shap(sample_attacks)

    for i, exp in enumerate(shap_explanations):
        alert = generate_operator_alert(exp, sample_attacks.loc[i])
        print(f"\n[Ground Truth: {sample_attacks.loc[i, 'Label']}] -> Suggested: {alert['suggested_attack']}")