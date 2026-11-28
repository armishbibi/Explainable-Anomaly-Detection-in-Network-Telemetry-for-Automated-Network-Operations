
from pathlib import Path
import pandas as pd

dataset_folder = Path("Dataset")

# Check every CSV file
for csv_file in sorted(dataset_folder.glob("*.csv")):

    label_counts = {}

    # Read only the Label column in smaller chunks
    for chunk in pd.read_csv(
        csv_file,
        usecols=lambda column: column.strip() == "Label",
        chunksize=200_000
    ):
        labels = chunk.iloc[:, 0].astype(str).str.strip()

        counts = labels.value_counts()

        for label, count in counts.items():
            label_counts[label] = (
                label_counts.get(label, 0) + int(count)
            )

    print("\nFile:", csv_file.name)
    print("Label counts:")

    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count:,}")
