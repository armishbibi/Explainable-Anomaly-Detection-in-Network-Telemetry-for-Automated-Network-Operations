import json
import socket
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

PCAP_DIR = Path("lab/pcaps")
LAB_OUT_CSV = Path("lab/lab_flows.csv")
MODELS_DIR = Path("models")
METRICS_DIR = Path("results/metrics")
FIGURES_DIR = Path("results/figures")
RESULTS_DIR = Path("results")

SCENARIOS = [
    ("normal_browsing.pcap", "BENIGN_HTTP", 0),
    ("iperf_transfer.pcap", "BENIGN_IPERF", 0),
    ("nmap_scan.pcap", "ATTACK_NMAP_PORTSCAN", 1),
    ("hping3_synflood.pcap", "ATTACK_HPING3_SYNFLOOD", 1),
]

ACTIVE_IDLE_THRESHOLD_US = 5_000_000.0
FLOW_TIMEOUT_US = 120_000_000.0


def parse_pcap_packets(pcap_path: Path) -> List[dict]:
    """Pure-Python classic libpcap parser for Ethernet/Linux-SLL IPv4 TCP/UDP packets."""
    packets = []
    with open(pcap_path, "rb") as f:
        ghdr = f.read(24)
        if len(ghdr) < 24:
            return packets

        magic = struct.unpack("<I", ghdr[:4])[0]
        if magic in (0xA1B2C3D4, 0xA1B23C4D):
            endian = "<"
            nano = magic == 0xA1B23C4D
        elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
            endian = ">"
            nano = magic == 0x4D3CB2A1
        else:
            raise ValueError(f"Unsupported PCAP magic {hex(magic)} in {pcap_path.name}")

        _, _, _, _, _, _, linktype = struct.unpack(endian + "IHHiIII", ghdr)

        while True:
            phdr = f.read(16)
            if len(phdr) < 16:
                break
            ts_sec, ts_sub, incl_len, orig_len = struct.unpack(endian + "IIII", phdr)
            raw = f.read(incl_len)
            if len(raw) < incl_len:
                break

            ts_us = ts_sec * 1_000_000.0 + (ts_sub / 1000.0 if nano else float(ts_sub))

            if linktype == 1:  # Ethernet II
                if len(raw) < 14:
                    continue
                ethertype = struct.unpack("!H", raw[12:14])[0]
                ip_off = 14
                if ethertype == 0x8100 and len(raw) >= 18:
                    ethertype = struct.unpack("!H", raw[16:18])[0]
                    ip_off = 18
                if ethertype != 0x0800:
                    continue
            elif linktype == 113:  # Linux SLL
                if len(raw) < 16 or struct.unpack("!H", raw[14:16])[0] != 0x0800:
                    continue
                ip_off = 16
            else:
                continue

            if len(raw) < ip_off + 20:
                continue

            ver_ihl = raw[ip_off]
            if (ver_ihl >> 4) != 4:
                continue
            ihl = (ver_ihl & 0x0F) * 4
            if ihl < 20 or len(raw) < ip_off + ihl:
                continue

            ip_total_len = struct.unpack("!H", raw[ip_off + 2 : ip_off + 4])[0]
            if ip_total_len == 0 or ip_total_len < ihl:
                ip_total_len = max(ihl, orig_len - ip_off)

            proto = raw[ip_off + 9]
            if proto not in (6, 17):
                continue

            src_ip = socket.inet_ntoa(raw[ip_off + 12 : ip_off + 16])
            dst_ip = socket.inet_ntoa(raw[ip_off + 16 : ip_off + 20])
            l4_off = ip_off + ihl

            if proto == 6:  # TCP
                if len(raw) < l4_off + 20:
                    continue
                src_port, dst_port = struct.unpack("!HH", raw[l4_off : l4_off + 4])
                l4_hdr_len = (raw[l4_off + 12] >> 4) * 4
                if l4_hdr_len < 20:
                    l4_hdr_len = 20
                flags = raw[l4_off + 13]
                win_size = struct.unpack("!H", raw[l4_off + 14 : l4_off + 16])[0]
            else:  # UDP
                if len(raw) < l4_off + 8:
                    continue
                src_port, dst_port = struct.unpack("!HH", raw[l4_off : l4_off + 4])
                l4_hdr_len = 8
                flags = 0
                win_size = -1

            payload_len = max(0, ip_total_len - ihl - l4_hdr_len)

            packets.append(
                {
                    "ts_us": ts_us,
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "src_port": src_port,
                    "dst_port": dst_port,
                    "proto": proto,
                    "payload_len": payload_len,
                    "l4_hdr_len": l4_hdr_len,
                    "flags": flags,
                    "win_size": win_size,
                }
            )
    return packets


def _stats(arr: List[float]) -> Tuple[float, float, float, float]:
    if not arr:
        return 0.0, 0.0, 0.0, 0.0
    a = np.asarray(arr, dtype=np.float64)
    std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    return float(np.mean(a)), std, float(np.max(a)), float(np.min(a))


def extract_cic_flows(packets: List[dict], label: str, binary_label: int, source_pcap: str) -> List[dict]:
    """Group packets into bidirectional flows and compute CICFlowMeter-compatible features."""
    packets.sort(key=lambda p: p["ts_us"])
    active_flows: Dict[tuple, List[dict]] = {}
    completed_flows: List[List[dict]] = []

    for pkt in packets:
        ep1 = (pkt["src_ip"], pkt["src_port"])
        ep2 = (pkt["dst_ip"], pkt["dst_port"])
        key = (ep1, ep2, pkt["proto"]) if ep1 <= ep2 else (ep2, ep1, pkt["proto"])

        if key in active_flows:
            if pkt["ts_us"] - active_flows[key][0]["ts_us"] > FLOW_TIMEOUT_US:
                completed_flows.append(active_flows.pop(key))
                active_flows[key] = [pkt]
            else:
                active_flows[key].append(pkt)
        else:
            active_flows[key] = [pkt]

    completed_flows.extend(active_flows.values())

    rows = []
    for pkts in completed_flows:
        first = pkts[0]
        fwd_ep = (first["src_ip"], first["src_port"])
        dst_port = first["dst_port"]

        all_ts = [p["ts_us"] for p in pkts]
        duration_us = max(0.0, all_ts[-1] - all_ts[0])
        duration_s = duration_us / 1_000_000.0

        fwd_pkts, bwd_pkts = [], []
        for p in pkts:
            if (p["src_ip"], p["src_port"]) == fwd_ep:
                fwd_pkts.append(p)
            else:
                bwd_pkts.append(p)

        fwd_lens = [p["payload_len"] for p in fwd_pkts]
        bwd_lens = [p["payload_len"] for p in bwd_pkts]
        all_lens = [p["payload_len"] for p in pkts]

        tot_fwd_pkts = len(fwd_pkts)
        tot_bwd_pkts = len(bwd_pkts)
        tot_pkts = len(pkts)
        tot_fwd_bytes = float(sum(fwd_lens))
        tot_bwd_bytes = float(sum(bwd_lens))
        tot_bytes = tot_fwd_bytes + tot_bwd_bytes

        fwd_mean, fwd_std, fwd_max, fwd_min = _stats(fwd_lens)
        bwd_mean, bwd_std, bwd_max, bwd_min = _stats(bwd_lens)
        pkt_mean, pkt_std, pkt_max, pkt_min = _stats(all_lens)

        flow_iats = [all_ts[i] - all_ts[i - 1] for i in range(1, len(all_ts))]
        fwd_ts = [p["ts_us"] for p in fwd_pkts]
        bwd_ts = [p["ts_us"] for p in bwd_pkts]
        fwd_iats = [fwd_ts[i] - fwd_ts[i - 1] for i in range(1, len(fwd_ts))]
        bwd_iats = [bwd_ts[i] - bwd_ts[i - 1] for i in range(1, len(bwd_ts))]

        fiat_mean, fiat_std, fiat_max, fiat_min = _stats(flow_iats)
        fwdiat_mean, fwdiat_std, fwdiat_max, fwdiat_min = _stats(fwd_iats)
        bwdiat_mean, bwdiat_std, bwdiat_max, bwdiat_min = _stats(bwd_iats)

        active_list, idle_list = [], []
        if len(all_ts) > 1:
            start_active = all_ts[0]
            end_active = all_ts[0]
            for t in all_ts[1:]:
                gap = t - end_active
                if gap > ACTIVE_IDLE_THRESHOLD_US:
                    if end_active > start_active:
                        active_list.append(end_active - start_active)
                    idle_list.append(gap)
                    start_active = t
                end_active = t
            if end_active > start_active and idle_list:
                active_list.append(end_active - start_active)

        act_mean, act_std, act_max, act_min = _stats(active_list)
        idle_mean, idle_std, idle_max, idle_min = _stats(idle_list)

        eff_dur_s = duration_s if duration_s > 0 else 1e-6
        flow_bytes_s = tot_bytes / eff_dur_s if duration_s > 0 else 0.0
        flow_pkts_s = tot_pkts / eff_dur_s if duration_s > 0 else 0.0
        fwd_pkts_s = tot_fwd_pkts / eff_dur_s if duration_s > 0 else 0.0
        bwd_pkts_s = tot_bwd_pkts / eff_dur_s if duration_s > 0 else 0.0

        fin_cnt = sum(1 for p in pkts if p["flags"] & 0x01)
        syn_cnt = sum(1 for p in pkts if p["flags"] & 0x02)
        rst_cnt = sum(1 for p in pkts if p["flags"] & 0x04)
        psh_cnt = sum(1 for p in pkts if p["flags"] & 0x08)
        ack_cnt = sum(1 for p in pkts if p["flags"] & 0x10)
        urg_cnt = sum(1 for p in pkts if p["flags"] & 0x20)
        ece_cnt = sum(1 for p in pkts if p["flags"] & 0x40)
        cwe_cnt = sum(1 for p in pkts if p["flags"] & 0x80)

        fwd_psh = sum(1 for p in fwd_pkts if p["flags"] & 0x08)
        bwd_psh = sum(1 for p in bwd_pkts if p["flags"] & 0x08)
        fwd_urg = sum(1 for p in fwd_pkts if p["flags"] & 0x20)
        bwd_urg = sum(1 for p in bwd_pkts if p["flags"] & 0x20)

        fwd_hdr_len = float(sum(p["l4_hdr_len"] for p in fwd_pkts))
        bwd_hdr_len = float(sum(p["l4_hdr_len"] for p in bwd_pkts))
        min_seg_fwd = float(min(p["l4_hdr_len"] for p in fwd_pkts)) if fwd_pkts else 0.0
        act_data_fwd = sum(1 for p in fwd_pkts if p["payload_len"] > 0)

        init_win_fwd = fwd_pkts[0]["win_size"] if fwd_pkts else -1
        init_win_bwd = bwd_pkts[0]["win_size"] if bwd_pkts else -1
        down_up_ratio = float(int(tot_bwd_pkts / tot_fwd_pkts)) if tot_fwd_pkts > 0 else 0.0

        rows.append(
            {
                "Destination Port": float(dst_port),
                "Flow Duration": duration_us,
                "Total Fwd Packets": float(tot_fwd_pkts),
                "Total Backward Packets": float(tot_bwd_pkts),
                "Total Length of Fwd Packets": tot_fwd_bytes,
                "Total Length of Bwd Packets": tot_bwd_bytes,
                "Fwd Packet Length Max": fwd_max,
                "Fwd Packet Length Min": fwd_min,
                "Fwd Packet Length Mean": fwd_mean,
                "Fwd Packet Length Std": fwd_std,
                "Bwd Packet Length Max": bwd_max,
                "Bwd Packet Length Min": bwd_min,
                "Bwd Packet Length Mean": bwd_mean,
                "Bwd Packet Length Std": bwd_std,
                "Flow Bytes/s": flow_bytes_s,
                "Flow Packets/s": flow_pkts_s,
                "Flow IAT Mean": fiat_mean,
                "Flow IAT Std": fiat_std,
                "Flow IAT Max": fiat_max,
                "Flow IAT Min": fiat_min,
                "Fwd IAT Total": float(sum(fwd_iats)),
                "Fwd IAT Mean": fwdiat_mean,
                "Fwd IAT Std": fwdiat_std,
                "Fwd IAT Max": fwdiat_max,
                "Fwd IAT Min": fwdiat_min,
                "Bwd IAT Total": float(sum(bwd_iats)),
                "Bwd IAT Mean": bwdiat_mean,
                "Bwd IAT Std": bwdiat_std,
                "Bwd IAT Max": bwdiat_max,
                "Bwd IAT Min": bwdiat_min,
                "Fwd PSH Flags": float(fwd_psh),
                "Bwd PSH Flags": float(bwd_psh),
                "Fwd URG Flags": float(fwd_urg),
                "Bwd URG Flags": float(bwd_urg),
                "Fwd Header Length": fwd_hdr_len,
                "Bwd Header Length": bwd_hdr_len,
                "Fwd Packets/s": fwd_pkts_s,
                "Bwd Packets/s": bwd_pkts_s,
                "Min Packet Length": pkt_min,
                "Max Packet Length": pkt_max,
                "Packet Length Mean": pkt_mean,
                "Packet Length Std": pkt_std,
                "Packet Length Variance": pkt_std ** 2,
                "FIN Flag Count": float(fin_cnt),
                "SYN Flag Count": float(syn_cnt),
                "RST Flag Count": float(rst_cnt),
                "PSH Flag Count": float(psh_cnt),
                "ACK Flag Count": float(ack_cnt),
                "URG Flag Count": float(urg_cnt),
                "CWE Flag Count": float(cwe_cnt),
                "ECE Flag Count": float(ece_cnt),
                "Down/Up Ratio": down_up_ratio,
                "Average Packet Size": tot_bytes / tot_pkts if tot_pkts > 0 else 0.0,
                "Avg Fwd Segment Size": fwd_mean,
                "Avg Bwd Segment Size": bwd_mean,
                "Fwd Header Length.1": fwd_hdr_len,
                "Fwd Avg Bytes/Bulk": 0.0,
                "Fwd Avg Packets/Bulk": 0.0,
                "Fwd Avg Bulk Rate": 0.0,
                "Bwd Avg Bytes/Bulk": 0.0,
                "Bwd Avg Packets/Bulk": 0.0,
                "Bwd Avg Bulk Rate": 0.0,
                "Subflow Fwd Packets": float(tot_fwd_pkts),
                "Subflow Fwd Bytes": tot_fwd_bytes,
                "Subflow Bwd Packets": float(tot_bwd_pkts),
                "Subflow Bwd Bytes": tot_bwd_bytes,
                "Init_Win_bytes_forward": float(init_win_fwd),
                "Init_Win_bytes_backward": float(init_win_bwd),
                "act_data_pkt_fwd": float(act_data_fwd),
                "min_seg_size_forward": min_seg_fwd,
                "Active Mean": act_mean,
                "Active Std": act_std,
                "Active Max": act_max,
                "Active Min": act_min,
                "Idle Mean": idle_mean,
                "Idle Std": idle_std,
                "Idle Max": idle_max,
                "Idle Min": idle_min,
                "Label": label,
                "Binary_Label": binary_label,
                "Source_PCAP": source_pcap,
            }
        )
    return rows


def find_cic_artifacts() -> Tuple[Path, Dict[str, Path], float]:
    """Auto-detect CIC-IDS2017 schema and trained .joblib models in models/."""
    schema_candidates = [
        p for p in sorted(MODELS_DIR.glob("*schema*.json")) if "unsw" not in p.name.lower()
    ]
    if not schema_candidates:
        raise FileNotFoundError("Could not find CIC-IDS2017 feature schema JSON in models/")
    schema_path = schema_candidates[0]

    models: Dict[str, Path] = {}
    for p in sorted(MODELS_DIR.glob("*.joblib")):
        lname = p.name.lower()
        if "unsw" in lname or "adapted" in lname:
            continue
        if "xgb" in lname:
            models["XGBoost"] = p
        elif "random_forest" in lname or "rf" in lname:
            models["Random Forest"] = p
        elif "iso" in lname:
            models["Isolation Forest"] = p

    iso_thresh = 0.0
    for p in sorted(MODELS_DIR.glob("*iso*meta*.json")):
        if "unsw" not in p.name.lower():
            with open(p, "r", encoding="utf-8") as f:
                iso_thresh = float(json.load(f).get("threshold", 0.0))
            break

    return schema_path, models, iso_thresh


def compute_metrics(name: str, eval_mode: str, y_true, y_pred, y_score, elapsed_sec: float) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "eval_mode": eval_mode,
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


def collect_scenario_breakdown(df_subset: pd.DataFrame, preds: np.ndarray, model_name: str, mode: str) -> List[dict]:
    rows = []
    for _, label, bin_lbl in SCENARIOS:
        mask = df_subset["Label"].to_numpy() == label
        n_total = int(mask.sum())
        if n_total == 0:
            continue
        grp_preds = preds[mask]
        n_flagged = int((grp_preds == 1).sum())
        correct = int((grp_preds == bin_lbl).sum())
        rows.append(
            {
                "eval_mode": mode,
                "model": model_name,
                "scenario": label,
                "ground_truth": "ATTACK" if bin_lbl == 1 else "BENIGN",
                "total_flows": n_total,
                "flagged_as_attack": n_flagged,
                "scenario_accuracy_pct": round((correct / n_total) * 100, 2),
            }
        )
    return rows


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Extract bidirectional flows from the 1500B-MTU virtual lab PCAPs
    # ------------------------------------------------------------------
    print("Extracting bidirectional CICFlowMeter features from virtual lab PCAPs...")
    all_rows = []
    for fname, label, bin_lbl in SCENARIOS:
        pcap_path = PCAP_DIR / fname
        if not pcap_path.exists():
            raise FileNotFoundError(f"Missing PCAP: {pcap_path}")
        pkts = parse_pcap_packets(pcap_path)
        flows = extract_cic_flows(pkts, label, bin_lbl, fname)
        max_payload = max((r["Max Packet Length"] for r in flows), default=0.0)
        print(
            f"  {fname:<25} -> {len(pkts):>5,} pkts -> {len(flows):>5,} flows "
            f"| max payload: {max_payload:>6.0f} B ({label})"
        )
        all_rows.extend(flows)

    lab_df = pd.DataFrame(all_rows)
    lab_df.to_csv(LAB_OUT_CSV, index=False)
    print(f"\nSaved {len(lab_df):,} extracted lab flows to {LAB_OUT_CSV}")

    # Align strictly to CIC-IDS2017 schema
    schema_path, model_paths, iso_thresh = find_cic_artifacts()
    with open(schema_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)["features"]

    X_lab_all = lab_df[feature_cols].astype(np.float32)
    y_lab_all = lab_df["Binary_Label"].to_numpy()

    # ------------------------------------------------------------------
    # 2. PHASE A: Zero-Shot Evaluation (Trained on CIC-IDS2017 Only)
    # ------------------------------------------------------------------
    zs_results = []
    zs_scenarios = []
    zs_cms = {}

    for name in ["XGBoost", "Random Forest", "Isolation Forest"]:
        if name not in model_paths:
            continue
        model = joblib.load(model_paths[name])
        t0 = time.perf_counter()
        if name == "Isolation Forest":
            scores = -model.decision_function(X_lab_all)
            preds = (scores >= iso_thresh).astype(np.int8)
        else:
            scores = model.predict_proba(X_lab_all)[:, 1]
            preds = (scores >= 0.5).astype(np.int8)
        elapsed = time.perf_counter() - t0

        zs_results.append(compute_metrics(name, "Zero-Shot (CIC->Lab)", y_lab_all, preds, scores, elapsed))
        zs_scenarios.extend(collect_scenario_breakdown(lab_df, preds, name, "Zero-Shot"))
        zs_cms[name] = confusion_matrix(y_lab_all, preds, labels=[0, 1])

    # ------------------------------------------------------------------
    # 3. PHASE B: Few-Shot Domain Adaptation (25% Lab + CIC Replay -> 75% Unseen Lab Test)
    # ------------------------------------------------------------------
    lab_adapt_df, lab_test_df = train_test_split(
        lab_df, test_size=0.75, random_state=42, stratify=lab_df["Label"]
    )
    X_lab_adapt = lab_adapt_df[feature_cols].astype(np.float32)
    y_lab_adapt = lab_adapt_df["Binary_Label"].to_numpy()
    X_lab_test = lab_test_df[feature_cols].astype(np.float32)
    y_lab_test = lab_test_df["Binary_Label"].to_numpy()

    # Load CIC-IDS2017 handover sample for replay (prevents catastrophic forgetting)
    cic_replay_path = RESULTS_DIR / "xai_handover_sample.csv"
    cic_df = pd.read_csv(cic_replay_path)
    cic_train_df, cic_val_df = train_test_split(
        cic_df, test_size=0.25, random_state=42, stratify=cic_df["Binary_Label"]
    )

    X_cic_train = cic_train_df[feature_cols].astype(np.float32)
    y_cic_train = cic_train_df["Binary_Label"].to_numpy()
    X_cic_val = cic_val_df[feature_cols].astype(np.float32)
    y_cic_val = cic_val_df["Binary_Label"].to_numpy()

    # Scenario-balanced sample weights so rare benign iperf/HTTP flows carry equal weight
    X_comb = pd.concat([X_cic_train, X_lab_adapt], ignore_index=True)
    y_comb = np.concatenate([y_cic_train, y_lab_adapt])

    lab_counts = lab_adapt_df["Label"].value_counts()
    n_scenarios = len(lab_counts)
    lab_weights = lab_adapt_df["Label"].map(lambda lbl: len(X_cic_train) / (n_scenarios * lab_counts[lbl])).to_numpy()
    cic_weights = np.ones(len(X_cic_train), dtype=np.float64)
    sample_weights = np.concatenate([cic_weights, lab_weights])

    da_results = []
    da_scenarios = []
    da_cms = {}

    # Adapted XGBoost
    xgb_da = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )
    xgb_da.fit(X_comb, y_comb, sample_weight=sample_weights)
    joblib.dump(xgb_da, MODELS_DIR / "xgboost_lab_adapted.joblib")

    t0 = time.perf_counter()
    xgb_scores = xgb_da.predict_proba(X_lab_test)[:, 1]
    xgb_preds = (xgb_scores >= 0.5).astype(np.int8)
    da_results.append(compute_metrics("XGBoost", "Domain-Adapted", y_lab_test, xgb_preds, xgb_scores, time.perf_counter() - t0))
    da_scenarios.extend(collect_scenario_breakdown(lab_test_df, xgb_preds, "XGBoost", "Domain-Adapted"))
    da_cms["XGBoost"] = confusion_matrix(y_lab_test, xgb_preds, labels=[0, 1])

    # Verify CIC-IDS2017 knowledge retention on held-out CIC flows
    cic_ret_preds = (xgb_da.predict_proba(X_cic_val)[:, 1] >= 0.5).astype(np.int8)
    cic_retention_f1 = f1_score(y_cic_val, cic_ret_preds)

    # Adapted Random Forest
    rf_da = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        random_state=42,
        n_jobs=-1,
    )
    rf_da.fit(X_comb, y_comb, sample_weight=sample_weights)
    t0 = time.perf_counter()
    rf_scores = rf_da.predict_proba(X_lab_test)[:, 1]
    rf_preds = (rf_scores >= 0.5).astype(np.int8)
    da_results.append(compute_metrics("Random Forest", "Domain-Adapted", y_lab_test, rf_preds, rf_scores, time.perf_counter() - t0))
    da_scenarios.extend(collect_scenario_breakdown(lab_test_df, rf_preds, "Random Forest", "Domain-Adapted"))
    da_cms["Random Forest"] = confusion_matrix(y_lab_test, rf_preds, labels=[0, 1])

    # Local-Calibrated Isolation Forest (trained strictly on local BENIGN adaptation flows only)
    X_lab_adapt_benign = X_lab_adapt[y_lab_adapt == 0]
    iso_da = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    iso_da.fit(X_lab_adapt_benign)
    local_iso_thresh = float(np.percentile(-iso_da.decision_function(X_lab_adapt_benign), 95))

    t0 = time.perf_counter()
    iso_scores = -iso_da.decision_function(X_lab_test)
    iso_preds = (iso_scores >= local_iso_thresh).astype(np.int8)
    da_results.append(compute_metrics("Isolation Forest", "Local-Benign Calibrated", y_lab_test, iso_preds, iso_scores, time.perf_counter() - t0))
    da_scenarios.extend(collect_scenario_breakdown(lab_test_df, iso_preds, "Isolation Forest", "Local-Benign Calibrated"))
    da_cms["Isolation Forest"] = confusion_matrix(y_lab_test, iso_preds, labels=[0, 1])

    # ------------------------------------------------------------------
    # 4. Save Metrics, Unseen Lab XAI Handover Sample, & Comparison Plot
    # ------------------------------------------------------------------
    all_eval_df = pd.DataFrame(zs_results + da_results)
    all_scen_df = pd.DataFrame(zs_scenarios + da_scenarios)

    all_eval_df.to_csv(METRICS_DIR / "lab_evaluation.csv", index=False)
    with open(METRICS_DIR / "lab_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "zero_shot": zs_results,
                "domain_adapted": da_results,
                "cic_ids2017_retention_f1": round(float(cic_retention_f1), 5),
            },
            f,
            indent=2,
        )
    all_scen_df.to_csv(METRICS_DIR / "lab_scenario_breakdown.csv", index=False)

    # Save unseen held-out live lab sample for Zainab's SHAP/LIME module
    sample_parts = []
    for _, label, _ in SCENARIOS:
        grp = lab_test_df[lab_test_df["Label"] == label]
        sample_parts.append(grp.sample(n=min(len(grp), 150), random_state=42))
    lab_sample = pd.concat(sample_parts, ignore_index=True)
    lab_sample[feature_cols + ["Label", "Binary_Label", "Source_PCAP"]].to_csv(
        RESULTS_DIR / "xai_lab_handover_sample.csv", index=False
    )

    # Plot 2x3 Confusion Matrix Grid (Top: Zero-Shot, Bottom: Domain-Adapted)
    model_order = ["XGBoost", "Random Forest", "Isolation Forest"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for col_idx, mname in enumerate(model_order):
        sns.heatmap(
            zs_cms[mname],
            annot=True,
            fmt=",",
            cmap="Oranges",
            cbar=False,
            xticklabels=["BENIGN", "ATTACK"],
            yticklabels=["BENIGN", "ATTACK"],
            ax=axes[0, col_idx],
        )
        axes[0, col_idx].set_title(f"{mname} — Zero-Shot (CIC -> Lab)")
        axes[0, col_idx].set_xlabel("Predicted")
        axes[0, col_idx].set_ylabel("Actual")

        sns.heatmap(
            da_cms[mname],
            annot=True,
            fmt=",",
            cmap="Blues",
            cbar=False,
            xticklabels=["BENIGN", "ATTACK"],
            yticklabels=["BENIGN", "ATTACK"],
            ax=axes[1, col_idx],
        )
        sub_lbl = "Local-Benign Calibrated" if mname == "Isolation Forest" else "Domain-Adapted (75% Unseen)"
        axes[1, col_idx].set_title(f"{mname} — {sub_lbl}")
        axes[1, col_idx].set_xlabel("Predicted")
        axes[1, col_idx].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "lab_confusion_matrices.png", dpi=150)
    plt.close()

    # Print clean summary tables
    print("\n" + "=" * 105)
    print("LIVE VIRTUAL LAB EVALUATION: ZERO-SHOT vs. DOMAIN-ADAPTED (25% ADAPT / 75% UNSEEN TEST)")
    print("=" * 105)
    print(
        all_eval_df[
            ["eval_mode", "model", "precision", "recall", "f1_score", "fpr", "roc_auc", "inference_ms_per_flow"]
        ].to_string(index=False)
    )
    print(f"\nCIC-IDS2017 Retention F1 (Domain-Adapted XGBoost on held-out CIC sample): {cic_retention_f1:.5f}")

    print("\n" + "=" * 105)
    print("PER-SCENARIO BREAKDOWN (DOMAIN-ADAPTED / LOCAL-CALIBRATED ON 75% UNSEEN LAB FLOWS)")
    print("=" * 105)
    da_scen_df = all_scen_df[all_scen_df["eval_mode"] != "Zero-Shot"]
    print(da_scen_df.to_string(index=False))
    print(f"\nSaved domain-adapted XGBoost to models/xgboost_lab_adapted.joblib")
    print(f"Saved {len(lab_sample):,}-row UNSEEN live-lab XAI handover sample to results/xai_lab_handover_sample.csv")


if __name__ == "__main__":
    main()