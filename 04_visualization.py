
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
file_path = os.path.join(
    BASE_DIR,
    "dataset",
    "cleaned_sales_data.csv"
)

# Graphs folder
graphs_path = os.path.join(BASE_DIR, "graphs")
os.makedirs(graphs_path, exist_ok=True)

# Read dataset
df = pd.read_csv(file_path)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Graph style
sns.set_theme(style="darkgrid")
plt.rcParams["figure.figsize"] = (10, 6)

print("Creating sales visualization graphs...")

# 1. Sales by Product
product_sales = df.groupby("Product")["Sales"].sum().sort_values()

plt.figure()
product_sales.plot(kind="barh", color="skyblue")
plt.title("Sales by Product")
plt.xlabel("Total Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig(os.path.join(graphs_path, "sales_by_product.png"))
plt.show()
plt.close()

# 2. Sales by Category
category_sales = df.groupby("Category")["Sales"].sum()

plt.figure()
category_sales.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Sales by Category")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(graphs_path, "sales_by_category.png"))
plt.show()
plt.close()

# 3. Sales by Region
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)

plt.figure()
sns.barplot(
    x=region_sales.index,
    y=region_sales.values,
    hue=region_sales.index,
    palette="viridis",
    legend=False
)
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig(os.path.join(graphs_path, "sales_by_region.png"))
plt.show()
plt.close()

# 4. Sales by Customer Type
customer_sales = df.groupby("Customer_Type")["Sales"].sum()

plt.figure()
plt.pie(
    customer_sales.values,
    labels=customer_sales.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Sales by Customer Type")
plt.tight_layout()
plt.savefig(os.path.join(graphs_path, "sales_by_customer_type.png"))
plt.show()
plt.close()

# 5. Monthly Sales Trend
df["Month"] = df["Date"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Sales"].sum()

plt.figure()
plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o",
    linewidth=2,
    color="purple"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(graphs_path, "monthly_sales_trend.png"))
plt.show()
plt.close()

print("\nALL GRAPHS CREATED SUCCESSFULLY!")
print("Graphs saved inside the graphs folder.")
