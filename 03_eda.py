
import pandas as pd
import os

# Get project folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Read cleaned dataset
file_path = os.path.join(
    BASE_DIR,
    "dataset",
    "cleaned_sales_data.csv"
)

df = pd.read_csv(file_path)

# Convert date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Basic information
print("\n1. DATASET INFORMATION")
print("Total Records:", len(df))
print("Total Columns:", len(df.columns))
print("\nColumn Names:")
print(df.columns.tolist())

# 2. Overall sales
print("\n2. OVERALL SALES")
print("Total Sales:", df["Sales"].sum())
print("Total Quantity Sold:", df["Quantity"].sum())
print("Average Sales:", round(df["Sales"].mean(), 2))
print("Number of Orders:", df["Order_ID"].nunique())

# 3. Sales by product
print("\n3. SALES BY PRODUCT")
product_sales = df.groupby("Product")["Sales"].sum().sort_values(ascending=False)
print(product_sales)

# 4. Sales by category
print("\n4. SALES BY CATEGORY")
category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
print(category_sales)

# 5. Sales by region
print("\n5. SALES BY REGION")
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
print(region_sales)

# 6. Sales by customer type
print("\n6. SALES BY CUSTOMER TYPE")
customer_sales = df.groupby("Customer_Type")["Sales"].sum().sort_values(ascending=False)
print(customer_sales)

# 7. Monthly sales
print("\n7. MONTHLY SALES")
df["Month"] = df["Date"].dt.to_period("M")
monthly_sales = df.groupby("Month")["Sales"].sum()
print(monthly_sales)

# 8. Top-selling product
print("\n8. TOP-SELLING PRODUCT")
print(product_sales.head(1))

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")
