
import pandas as pd
import numpy as np

file_path = (
    "Dataset/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)

missing_counts = {}
infinite_counts = {}
total_rows = 0

# Read the file in manageable chunks
for chunk in pd.read_csv(file_path, chunksize=100_000):

    # Remove unnecessary spaces from column names
    chunk.columns = chunk.columns.str.strip()

    total_rows += len(chunk)

    # Count missing values in each column
    missing = chunk.isna().sum()

    for column, count in missing.items():
        missing_counts[column] = (
            missing_counts.get(column, 0) + int(count)
        )

    # Find infinite values in numeric columns
    numeric_data = chunk.select_dtypes(include="number")

    infinite = np.isinf(numeric_data).sum()

    for column, count in infinite.items():
        infinite_counts[column] = (
            infinite_counts.get(column, 0) + int(count)
        )

print("TOTAL ROWS:", total_rows)

print("\nCOLUMNS WITH MISSING VALUES:")
for column, count in missing_counts.items():
    if count > 0:
        print(column, ":", count)

print("\nCOLUMNS WITH INFINITE VALUES:")
for column, count in infinite_counts.items():
    if count > 0:
        print(column, ":", count)

print("\nINSPECTION COMPLETE")
