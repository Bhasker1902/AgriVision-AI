
import pandas as pd
import os

dataset_path = "dataset"

files = [
    "train-00000-of-00001.parquet",
    "validation-00000-of-00001.parquet",
    "test-00000-of-00001.parquet"
]

for file in files:
    path = os.path.join(dataset_path, file)

    print("\nFile:", file)

    df = pd.read_parquet(path)

    print("Total records:", len(df))
    print("Columns:", df.columns.tolist())
    print("\nFirst record:")
    print(df.iloc[0])
