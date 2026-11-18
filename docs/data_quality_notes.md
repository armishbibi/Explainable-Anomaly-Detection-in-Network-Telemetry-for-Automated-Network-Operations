# Data Quality Notes: CIC-IDS2017 (MachineLearningCSV)

Documents every inspection and cleaning decision applied to the dataset, with the numbers found. The cleaning is reproducible from the raw CSVs (see `Notebooks/`).

## 1. Raw dataset

8 CSV files, 79 columns each (78 features plus `Label`), 2,830,743 rows in total. Each row is one summarised network flow, not a packet. The files contain no source/destination IPs or timestamps.

| File | Rows |
|---|---|
| Monday | 529,918 |
| Tuesday | 445,909 |
| Wednesday | 692,703 |
| Thursday Morning (Web Attacks) | 170,366 |
| Thursday Afternoon (Infiltration) | 288,602 |
| Friday Morning | 191,033 |
| Friday Afternoon (PortScan) | 286,467 |
| Friday Afternoon (DDoS) | 225,745 |

Column names are identical across all 8 files. Raw class totals: BENIGN 2,273,097; attacks 557,646 (about 19.7%).

## 2. Loading issues

- Column names carried stray leading spaces, so they were stripped.
- The Web Attack labels contained a corrupted character where a dash belongs (already present in the file). It was replaced with "-".
- Files were read with `latin-1` encoding.

## 3. Duplicate feature column

`Fwd Header Length.1` was verified to be identical to `Fwd Header Length` in all 8 files, then dropped. The data now has 77 features plus `Label`.

## 4. Zero-duration flows (undefined rates)

Missing and infinite values appeared only in `Flow Bytes/s` and `Flow Packets/s`. 2,867 rows were affected (0.10%), and all of them have `Flow Duration` = 0 and only 1 or 2 packets. The rates are packets (or bytes) divided by duration, so they are mathematically undefined for these flows. They were removed, since imputing a rate would invent a value.

Affected rows by class: BENIGN 1,777; DoS Hulk 949; PortScan 126; Bot 10; FTP-Patator 3; DDoS 2. No class lost more than about 0.5% of its rows.

Result: 2,827,876 rows.

Limitation: a live system would encounter zero-duration flows. They are excluded from training and evaluation here, not assumed to be absent in practice.

## 5. Exact duplicate rows

Rows with identical features and label were treated as redundant. 307,078 extra copies (10.86%) were found: 255,236 within a single file and 51,842 across files. Identical flows can arise because the CSV has no IPs or timestamps, so distinct connections with the same statistics look the same.

Duplicates were not spread evenly:

| Class | Extra copies | Share of class |
|---|---|---|
| SSH-Patator | 2,678 | 45.4% |
| PortScan | 68,110 | 42.9% |
| FTP-Patator | 2,004 | 25.3% |
| DoS Hulk | 57,278 | 24.9% |
| BENIGN | 176,263 | 7.8% |
| DDoS | 11 | under 0.01% |

Decision: keep the first copy and remove the rest, before any train/test split, so identical rows cannot appear on both sides of the split. Result: 2,520,798 rows, attack share 16.89%.

Consequences: frequency information is lost, so metrics describe performance on distinct flows. The `source_file` value of a deduplicated row records only the first file where the flow was seen.

## 6. Conflicting labels

After deduplication, 697 groups of rows had identical features but different labels, each group containing exactly two labels (one BENIGN, one attack): BENIGN vs PortScan 564, vs DoS Hulk 129, vs DDoS 3, vs DoS slowloris 1. That is 1,394 rows. No model can separate identical inputs, so both sides were removed. Result: 2,519,404 rows.

Likely cause (not verifiable from this CSV): the original labelling used IP addresses and time windows that are absent here, so some attack flows are indistinguishable from benign flows in this feature space.

## 7. Negative values

- `Init_Win_bytes_forward` (911,012 rows) and `Init_Win_bytes_backward` (1,215,365 rows) contain only the value -1. This is treated as a "no TCP window observed" marker, not an error. These values were kept. Explanations must describe -1 as "not observed", not as a size.
- Impossible negative values were found in timing and header columns:
  - Flow IAT Min: 2,880 rows (includes 107 rows with negative `Flow Duration`, `Flow IAT Mean`, `Flow IAT Max` and `Flow Packets/s`, all with exactly 1 forward and 1 backward packet).
  - Header lengths and `min_seg_size_forward`: 35 rows (no overlap with the timing rows).
  - Total: 2,915 rows (0.12%). A likely cause is a timestamp-ordering fault in the flow extractor, which we have not confirmed.

These were removed. Affected rows by class: BENIGN 2,722; DoS Hulk 158; DDoS 19; DoS GoldenEye 5; FTP-Patator 4; Heartbleed 4; SSH-Patator 2; Infiltration 1.

## 8. Final cleaned dataset

2,516,489 rows, 79 columns (77 features, `Label`, `source_file`). Attack share 16.88%.

| Class | Rows |
|---|---|
| BENIGN | 2,091,638 |
| DoS Hulk | 172,559 |
| DDoS | 127,992 |
| PortScan | 90,130 |
| DoS GoldenEye | 10,281 |
| FTP-Patator | 5,927 |
| DoS slowloris | 5,384 |
| DoS Slowhttptest | 5,228 |
| SSH-Patator | 3,217 |
| Bot | 1,948 |
| Web Attack - Brute Force | 1,470 |
| Web Attack - XSS | 652 |
| Infiltration | 35 |
| Web Attack - Sql Injection | 21 |
| Heartbleed | 7 |

Saved locally as `processed/cicids2017_clean_v2.pkl` (not tracked by git).

## 9. Implications for later phases

- DoS Hulk, DDoS and PortScan make up about 92% of attack rows. Claims about detecting other attacks must be limited, and Infiltration (35), SQL Injection (21) and Heartbleed (7) are too small to evaluate individually.
- Attacks are tied to specific days and files, and some flows repeat across files. The train/test split must be designed to avoid inflated results (to be decided in Phase 4).
- Accuracy alone is misleading (about 83% by predicting BENIGN everywhere), so precision, recall, F1 and PR-AUC will be reported.
- The CSV has no IPs or timestamps, so cross-flow port-scan detection is out of scope.