# Explainable Anomaly Detection in Network Telemetry

**EE-353 Computer Networks Project, NUST-SEECS**
Armish Bibi (CMS 540664) and Zainab Kamal (CMS 542595)

## Overview
Machine learning detectors can flag attacks such as port scans, SYN floods
and DDoS in network traffic, but explanations like "Flow IAT Mean was
important" mean little to a network operator. This project keeps the detector
unchanged and adds a **protocol-level explanation layer**:

1. Raw flow features are grouped into behaviour types: TCP flag usage,
   port/host spread, traffic volume and rate, packet size, and timing.
2. SHAP values are summed within each group, so the group with the largest
   contribution shows what kind of behaviour made the flow look abnormal.
3. A small set of rules converts the top group into a sentence and a suggested
   action (e.g. "likely port scan, consider rate-limiting the source").

Because the detector is identical in every comparison, any difference in the
results comes from the explanation layer alone.

## Approach
- **Detectors:** XGBoost, Random Forest, Isolation Forest
- **Explanations compared:** feature-level SHAP, LIME, and our grouped
  protocol-level explanation
- **Datasets:** CIC-IDS2017, UNSW-NB15, plus traffic captured in our own
  virtual lab (nmap scans, hping3 SYN floods vs. normal browsing and iperf)

## Evaluation
- **Detector:** precision, recall, F1, false positive rate, ROC-AUC
- **Explanations:** sparsity, stability, descriptive accuracy, SHAP/LIME
  agreement, correctness of the suggested attack type, and time per alert

## Repository structure
├── data/ # datasets (not tracked; see download notes below)
├── notebooks/ # cleaning, training, explanation experiments
├── src/ # feature grouping, rules, evaluation code
├── results/ # tables and figures
└── README.md

## Setup
```bash
pip install scikit-learn xgboost shap lime pandas numpy matplotlib
```
Download the CIC-IDS2017 CSV files from the
[Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html)
and place them in `data/`.

## Project status
- [x] Stage 1: Proposal
- [ ] Stage 2: Pipeline and baseline results (15 Nov 2026)
- [ ] Stage 3: Full evaluation, report and demo video (18 Dec 2026)

