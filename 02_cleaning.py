
# ==========================================
# 02 - DATA CLEANING
# ==========================================

import pandas as pd
import os

print("\n========== DATA CLEANING STARTED ==========")

# 1. Get project folder location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Define dataset paths
input_file = os.path.join(
    BASE_DIR, "dataset", "sales_data.xlsx"
)

output_file = os.path.join(
    BASE_DIR, "dataset", "cleaned_sales_data.csv"
)

# 3. Load original dataset
df = pd.read_excel(input_file)

print("\nOriginal Dataset Shape:", df.shape)

# 4. Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# 5. Remove duplicate records
duplicates = df.duplicated().sum()

print("\nDuplicate Records Found:", duplicates)

df = df.drop_duplicates()

# 6. Convert Date column into datetime format
df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

# 7. Handle missing values
# Fill missing categorical values with mode
categorical_columns = [
    "Product",
    "Category",
    "Region",
    "Customer_Type"
]

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

# Fill missing numeric values with median
numeric_columns = ["Quantity", "Unit_Price"]

for column in numeric_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].median()
        )

# 8. Remove rows with missing critical values
df = df.dropna(subset=["Order_ID", "Date"])

# 9. Create Sales column
df["Sales"] = df["Quantity"] * df["Unit_Price"]

# 10. Save cleaned dataset
df.to_csv(output_file, index=False)

# 11. Display final results
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)

print("\nFirst 5 Cleaned Records:")
print(df.head())

print("\nTotal Sales:", df["Sales"].sum())

print("\nCleaned Dataset Saved Successfully!")
print("Saved Location:", output_file)

print("\n========== DATA CLEANING COMPLETED ==========")
