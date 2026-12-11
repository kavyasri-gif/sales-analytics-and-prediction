import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    BASE_DIR,
    "dataset",
    "sales_data.xlsx"
)

df = pd.read_excel(file_path)

print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())