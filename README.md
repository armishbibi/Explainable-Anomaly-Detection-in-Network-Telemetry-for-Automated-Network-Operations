# Explainable Anomaly Detection in Network Telemetry for Automated Network Operations

**A Protocol-Level Explanation Approach**

EE-353 Computer Networks, semester project, NUST-SEECS

**Team:** Armish Bibi (CMS 540664) and Zainab Kamal (CMS 542595)

## Objective

Most explainable intrusion detection systems report ranked flow features (for example "Flow IAT Mean"), which tell an operator little about what the traffic is actually doing. This project keeps the detector unchanged and adds an explanation layer that:

1. Groups flow features into network-behaviour categories (connection behaviour, scanning behaviour, traffic volume and rate, packet-size behaviour, timing behaviour, other).
2. Sums signed SHAP contributions per group to show which behaviour pushed a flow toward "malicious".
3. Turns the top group into a plain-language explanation and a suggested investigation action for the operator.

The system recommends actions only. It never blocks traffic automatically.

We compare this against feature-level SHAP and LIME on the same classifier, using explanation sparsity, stability, SHAP-LIME agreement, descriptive accuracy and explanation time.

## Dataset

CIC-IDS2017, MachineLearningCSV version (8 CSV files, 77 features plus a `Label` column after cleaning).

The dataset is not included in this repository because of its size. Download it from the Canadian Institute for Cybersecurity (University of New Brunswick) and place the 8 CSV files in a folder named `Dataset/` in the project root.

**Limitation:** the CSV version has no source/destination IP addresses or timestamps, so cross-flow analysis (such as detecting a port scan across many flows) is not possible. Each row is a single summarised flow.

## Repository structure

```
Network_Anomaly_Detection/
├── Dataset/          # raw CSVs (not tracked by git)
├── Notebooks/        # Jupyter notebooks, numbered by phase
├── processed/        # cleaned data files (not tracked by git)
├── docs/             # proposal and data-quality notes
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Then run the notebooks in `Notebooks/` in order.

## Progress

| Phase | Description | Status |
|---|---|---|
| 1 | Dataset quality inspection | Done |
| 2 | Cleaning and preprocessing | Done (cleaning rules in `docs/data_quality_notes.md`) |
| 3 | Exploratory data analysis | Not started |
| 4 | Train/test split, XGBoost and Random Forest, evaluation | Not started |
| 5 | SHAP, LIME and behaviour grouping | Not started |
| 6 | Explanation metrics, text generation, recommendations | Not started |
| 7 | Own lab capture, dashboard (optional), final report | Not started |

## Data cleaning summary

Details and justification are in `docs/data_quality_notes.md`. Starting from 2,830,743 raw rows, the cleaned dataset has 2,516,489 rows (16.88% attack traffic).

## Results

To be added as experiments are completed.

## Limitations

To be completed. Known so far:
- No IPs or timestamps in the CSV version.
- Some attack flows are statistically identical to benign flows in this feature space.
- DoS Hulk, PortScan and DDoS make up most attack rows, so per-attack claims for rare classes (Infiltration, SQL Injection, Heartbleed) are not possible.
