
from flask import Flask, request, render_template_string, send_from_directory
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "cleaned_sales_data.csv")
ORIGINAL_DATA_PATH = os.path.join(BASE_DIR, "dataset", "sales_data.xlsx")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sales_prediction_model.joblib")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

model = joblib.load(MODEL_PATH)

PRODUCTS = [
    "Laptop", "Smartphone", "LED Monitor", "Study Desk",
    "Wireless Earbuds", "Office Chair", "Bookshelf",
    "Mixer Grinder", "A4 Paper Ream", "Table Fan",
    "Electric Kettle", "Notebook Set", "Gel Pen Pack"
]

CATEGORIES = ["Electronics", "Furniture", "Home Appliances", "Stationery"]
REGIONS = ["North", "South", "East", "West"]
CUSTOMER_TYPES = ["Corporate", "Retail", "Online"]

# Load project data
df = pd.read_csv(DATASET_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

total_sales = df["Sales"].sum()
total_orders = df["Order_ID"].nunique()
total_quantity = df["Quantity"].sum()
average_sales = df["Sales"].mean()

top_product = df.groupby("Product")["Sales"].sum().idxmax()
top_product_sales = df.groupby("Product")["Sales"].sum().max()

category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
customer_sales = df.groupby("Customer_Type")["Sales"].sum().sort_values(ascending=False)

monthly_sales = (
    df.dropna(subset=["Date"])
    .assign(Month=lambda x: x["Date"].dt.strftime("%B %Y"))
    .groupby("Month")["Sales"].sum()
)

highest_month = monthly_sales.idxmax() if len(monthly_sales) else "Not available"
highest_month_sales = monthly_sales.max() if len(monthly_sales) else 0

# Dataset information
try:
    original_df = pd.read_excel(ORIGINAL_DATA_PATH)
    original_rows, original_columns = original_df.shape
    missing_values = int(original_df.isnull().sum().sum())
except Exception:
    original_rows = len(df)
    original_columns = 8
    missing_values = "Not available"

cleaned_rows, cleaned_columns = df.shape
duplicate_count = int(df.duplicated().sum())

# Prepare table previews
preview_df = df.head(10).copy()
preview_df["Date"] = preview_df["Date"].dt.strftime("%d-%m-%Y")
preview_html = preview_df.to_html(
    classes="data-table", index=False, border=0, na_rep="-"
)

category_html = category_sales.to_frame("Sales").to_html(
    classes="data-table", border=0
)
region_html = region_sales.to_frame("Sales").to_html(
    classes="data-table", border=0
)
customer_html = customer_sales.to_frame("Sales").to_html(
    classes="data-table", border=0
)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sales Analytics | Smart Dashboard</title>

<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #0b1020;
    --panel: #131b31;
    --panel2: #18233d;
    --text: #f4f5ff;
    --muted: #9ba8c7;
    --purple: #a78bfa;
    --pink: #f472b6;
    --cyan: #67e8f9;
    --green: #6ee7b7;
    --border: rgba(255,255,255,.09);
}

* { box-sizing: border-box; margin: 0; padding: 0; }

html { scroll-behavior: smooth; scroll-padding-top: 25px; }

body {
    background:
        radial-gradient(circle at 80% 0%, rgba(111,66,193,.18), transparent 28%),
        radial-gradient(circle at 10% 30%, rgba(45,212,191,.08), transparent 25%),
        var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

a { color: inherit; text-decoration: none; }

.sidebar {
    width: 255px;
    position: fixed;
    inset: 0 auto 0 0;
    background: rgba(15,22,42,.96);
    border-right: 1px solid var(--border);
    padding: 28px 18px;
    z-index: 10;
    overflow-y: auto;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 0 8px 38px;
}

.brand-icon {
    width: 43px;
    height: 43px;
    display: grid;
    place-items: center;
    border-radius: 14px;
    background: linear-gradient(135deg,#8b5cf6,#ec4899);
    font-size: 22px;
}

.brand h2 { font: 700 17px 'Space Grotesk'; }
.brand small { color: var(--muted); font-size: 11px; }

.nav-title {
    color: #7482a4;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    margin: 25px 12px 10px;
}

.nav-link {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 12px 13px;
    border-radius: 11px;
    color: #aeb9d4;
    font-size: 13px;
    margin: 5px 0;
    transition: .2s;
}

.nav-link:hover, .nav-link.active {
    background: linear-gradient(90deg,rgba(139,92,246,.24),rgba(236,72,153,.10));
    color: white;
}

.nav-link span { font-size: 18px; width: 22px; }

.sidebar-note {
    margin: 35px 4px 0;
    padding: 16px;
    border: 1px solid var(--border);
    border-radius: 15px;
    background: linear-gradient(135deg,rgba(139,92,246,.16),rgba(236,72,153,.08));
}

.sidebar-note p { color: var(--muted); font-size: 11px; line-height: 1.7; margin-top: 7px; }

.main {
    margin-left: 255px;
    padding: 35px 4.5%;
    max-width: 1700px;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 15px;
    margin-bottom: 35px;
}

.eyebrow {
    color: var(--cyan);
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 800;
    text-transform: uppercase;
}

.topbar h1 {
    font: 700 clamp(24px,3vw,34px) 'Space Grotesk';
    margin-top: 7px;
}

.status {
    border: 1px solid rgba(110,231,183,.25);
    background: rgba(110,231,183,.08);
    color: var(--green);
    padding: 9px 13px;
    border-radius: 30px;
    font-size: 11px;
    white-space: nowrap;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px;
    border-radius: 23px;
    background: linear-gradient(115deg,#49318d,#773b9e 55%,#bd438b);
    margin-bottom: 28px;
    box-shadow: 0 20px 60px rgba(91,45,150,.2);
}

.hero:after {
    content: "✦";
    position: absolute;
    right: 7%;
    top: -35px;
    font-size: 190px;
    color: rgba(255,255,255,.09);
}

.hero h2 {
    font: 700 clamp(25px,3vw,38px) 'Space Grotesk';
    max-width: 650px;
    position: relative;
    z-index: 1;
}

.hero p {
    color: #f0defd;
    line-height: 1.8;
    max-width: 620px;
    margin-top: 13px;
    font-size: 14px;
    position: relative;
    z-index: 1;
}

.hero a {
    display: inline-block;
    margin-top: 22px;
    padding: 12px 18px;
    background: white;
    color: #542b83;
    border-radius: 10px;
    font-weight: 800;
    font-size: 12px;
    position: relative;
    z-index: 1;
}

.section { margin: 45px 0; }

.section-heading { margin-bottom: 20px; }

.section-heading small {
    color: var(--pink);
    letter-spacing: 2px;
    font-size: 10px;
    font-weight: 800;
    text-transform: uppercase;
}

.section-heading h2 {
    font: 700 25px 'Space Grotesk';
    margin-top: 6px;
}

.section-heading p {
    color: var(--muted);
    font-size: 13px;
    margin-top: 7px;
    line-height: 1.7;
}

.stats {
    display: grid;
    grid-template-columns: repeat(4,1fr);
    gap: 16px;
}

.stat-card, .panel {
    background: linear-gradient(145deg,rgba(24,35,61,.96),rgba(18,26,46,.96));
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 21px;
}

.stat-card { min-width: 0; }

.stat-icon {
    width: 39px;
    height: 39px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: rgba(167,139,250,.15);
    font-size: 19px;
    margin-bottom: 17px;
}

.stat-card:nth-child(2) .stat-icon { background: rgba(103,232,249,.12); }
.stat-card:nth-child(3) .stat-icon { background: rgba(244,114,182,.12); }
.stat-card:nth-child(4) .stat-icon { background: rgba(110,231,183,.12); }

.stat-card p { color: var(--muted); font-size: 12px; }
.stat-card h3 { font: 700 clamp(19px,2vw,27px) 'Space Grotesk'; margin-top: 7px; overflow-wrap: anywhere; }
.stat-card small { color: #8290af; font-size: 10px; display: block; margin-top: 8px; }

.two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
}

.panel h3 { font: 700 17px 'Space Grotesk'; margin-bottom: 15px; }
.panel p { color: var(--muted); font-size: 13px; line-height: 1.8; }

.info-grid {
    display: grid;
    grid-template-columns: repeat(2,1fr);
    gap: 12px;
    margin-top: 17px;
}

.info-box {
    background: rgba(255,255,255,.035);
    border: 1px solid var(--border);
    padding: 15px;
    border-radius: 12px;
}

.info-box small { color: var(--muted); display: block; font-size: 11px; }
.info-box strong { display: block; margin-top: 7px; font-size: 20px; color: var(--cyan); }

.process-list { display: grid; gap: 12px; }

.process {
    display: flex;
    gap: 13px;
    align-items: flex-start;
    background: rgba(255,255,255,.035);
    border: 1px solid var(--border);
    padding: 14px;
    border-radius: 12px;
}

.process b { color: var(--purple); font-size: 13px; }
.process p { margin-top: 4px; font-size: 12px; }

.data-table-wrap { overflow-x: auto; margin-top: 15px; }

.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    min-width: 450px;
}

.data-table th {
    text-align: left;
    background: rgba(167,139,250,.15);
    color: #d9ccff;
    padding: 13px;
}

.data-table td {
    padding: 12px 13px;
    border-bottom: 1px solid var(--border);
    color: #c2cce2;
}

.data-table tr:hover td { background: rgba(255,255,255,.035); }

.graph-grid {
    display: grid;
    grid-template-columns: repeat(2,minmax(0,1fr));
    gap: 18px;
}

.graph-card {
    background: linear-gradient(145deg,rgba(24,35,61,.96),rgba(18,26,46,.96));
    border: 1px solid var(--border);
    padding: 17px;
    border-radius: 17px;
    min-width: 0;
}

.graph-card h3 { font: 600 15px 'Space Grotesk'; margin-bottom: 14px; }
.graph-card img { width: 100%; height: 290px; object-fit: contain; background: #fff; border-radius: 10px; }
.graph-card.full { grid-column: 1 / -1; }

.prediction-layout {
    display: grid;
    grid-template-columns: 1.2fr .8fr;
    gap: 18px;
}

.form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
}

label { display: block; font-size: 12px; color: #c2cce2; margin-bottom: 8px; }

input, select {
    width: 100%;
    padding: 12px;
    border: 1px solid #394765;
    border-radius: 10px;
    outline: none;
    background: #0d1529;
    color: white;
    font-size: 13px;
}

input:focus, select:focus { border-color: var(--purple); }

.predict-btn {
    width: 100%;
    padding: 14px;
    margin-top: 21px;
    border: 0;
    border-radius: 11px;
    color: white;
    font-weight: 800;
    font-size: 14px;
    cursor: pointer;
    background: linear-gradient(90deg,#8b5cf6,#ec4899);
    transition: .2s;
}

.predict-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(139,92,246,.3); }

.result-panel {
    display: flex;
    flex-direction: column;
    justify-content: center;
    text-align: center;
    min-height: 300px;
}

.result-emoji { font-size: 45px; margin-bottom: 12px; }
.result-panel h3 { font: 700 19px 'Space Grotesk'; }
.result-panel .amount { color: var(--green); font: 700 clamp(25px,3vw,36px) 'Space Grotesk'; margin: 20px 0; overflow-wrap: anywhere; }
.result-panel p { color: var(--muted); font-size: 12px; line-height: 1.8; }

.error { color: #fda4af !important; margin-top: 14px; }

.notice {
    margin-top: 17px;
    padding: 14px;
    background: rgba(251,191,36,.07);
    border: 1px solid rgba(251,191,36,.18);
    color: #fcd58a;
    border-radius: 11px;
    font-size: 11px;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid var(--border);
    padding: 25px 0;
    margin-top: 55px;
    color: #7f8ba8;
    text-align: center;
    font-size: 11px;
}

@media(max-width:1050px) {
    .stats { grid-template-columns: repeat(2,1fr); }
}

@media(max-width:800px) {
    .sidebar { width: 70px; padding: 20px 9px; }
    .brand { margin: 0 4px 30px; justify-content: center; }
    .brand-text, .nav-link .nav-text, .nav-title, .sidebar-note { display: none; }
    .nav-link { justify-content: center; padding: 13px 5px; }
    .nav-link span { width: auto; }
    .main { margin-left: 70px; padding: 25px 4%; }
    .two-col, .prediction-layout { grid-template-columns: 1fr; }
}

@media(max-width:560px) {
    .stats, .graph-grid, .form-grid { grid-template-columns: 1fr; }
    .hero { padding: 25px; }
    .hero:after { font-size: 110px; }
    .graph-card.full { grid-column: auto; }
    .graph-card img { height: 230px; }
    .topbar { align-items: flex-start; flex-direction: column; }
}
</style>
</head>

<body>

<aside class="sidebar">
    <div class="brand">
        <div class="brand-icon">📊</div>
        <div class="brand-text">
            <h2>SalesVision</h2>
            <small>Analytics Platform</small>
        </div>
    </div>

    <div class="nav-title">MAIN MENU</div>
    <a class="nav-link active" href="#home"><span>⌂</span><div class="nav-text">Dashboard</div></a>
    <a class="nav-link" href="#understanding"><span>▤</span><div class="nav-text">Data Understanding</div></a>
    <a class="nav-link" href="#cleaning"><span>✦</span><div class="nav-text">Data Cleaning</div></a>
    <a class="nav-link" href="#eda"><span>◈</span><div class="nav-text">EDA & Insights</div></a>
    <a class="nav-link" href="#visualizations"><span>▥</span><div class="nav-text">Visualizations</div></a>

    <div class="nav-title">MACHINE LEARNING</div>
    <a class="nav-link" href="#prediction"><span>🧠</span><div class="nav-text">Sales Prediction</div></a>

    <div class="sidebar-note">
        <strong>✨ Project Status</strong>
        <p>Your sales analytics and machine learning project is ready to explore.</p>
    </div>
</aside>

<main class="main">

    <div class="topbar" id="home">
        <div>
            <div class="eyebrow">YOUR ANALYTICS WORKSPACE</div>
            <h1>Sales Dashboard</h1>
        </div>
        <div class="status">● Model Loaded</div>
    </div>

    <section class="hero">
        <h2>Understand your sales. Discover your growth. 🚀</h2>
        <p>
            Welcome to your complete Sales Analytics and Prediction System.
            Explore your dataset, understand business performance, view visual
            insights and predict sales using your machine learning model.
        </p>
        <a href="#prediction">Explore Sales Prediction →</a>
    </section>

    <section class="section">
        <div class="section-heading">
            <small>AT A GLANCE</small>
            <h2>Business Overview</h2>
            <p>A quick summary of your sales dataset.</p>
        </div>

        <div class="stats">
            <div class="stat-card">
                <div class="stat-icon">💰</div>
                <p>Total Sales</p>
                <h3>₹{{ "{:,.0f}".format(total_sales) }}</h3>
                <small>Total revenue in the dataset</small>
            </div>
            <div class="stat-card">
                <div class="stat-icon">📦</div>
                <p>Total Orders</p>
                <h3>{{ "{:,}".format(total_orders) }}</h3>
                <small>Unique order IDs</small>
            </div>
            <div class="stat-card">
                <div class="stat-icon">🛒</div>
                <p>Quantity Sold</p>
                <h3>{{ "{:,}".format(total_quantity) }}</h3>
                <small>Total units sold</small>
            </div>
            <div class="stat-card">
                <div class="stat-icon">📈</div>
                <p>Average Sales</p>
                <h3>₹{{ "{:,.0f}".format(average_sales) }}</h3>
                <small>Average sales per row</small>
            </div>
        </div>
    </section>

    <section class="section" id="understanding">
        <div class="section-heading">
            <small>STAGE 01</small>
            <h2>Data Understanding</h2>
            <p>Get familiar with the original sales dataset and its structure.</p>
        </div>

        <div class="two-col">
            <div class="panel">
                <h3>📁 Dataset Information</h3>
                <p>Your project uses a sales dataset containing order, product, customer and location information.</p>
                <div class="info-grid">
                    <div class="info-box"><small>Original Rows</small><strong>{{ original_rows }}</strong></div>
                    <div class="info-box"><small>Original Columns</small><strong>{{ original_columns }}</strong></div>
                    <div class="info-box"><small>Missing Values</small><strong>{{ missing_values }}</strong></div>
                    <div class="info-box"><small>Cleaned Rows</small><strong>{{ cleaned_rows }}</strong></div>
                </div>
            </div>

            <div class="panel">
                <h3>🧾 Dataset Columns</h3>
                <div class="process-list">
                    <div class="process"><b>01</b><div><strong>Order_ID & Date</strong><p>Order identification and purchase date.</p></div></div>
                    <div class="process"><b>02</b><div><strong>Product & Category</strong><p>Product name and product category.</p></div></div>
                    <div class="process"><b>03</b><div><strong>Quantity & Unit_Price</strong><p>Number of units and price per unit.</p></div></div>
                    <div class="process"><b>04</b><div><strong>Region & Customer_Type</strong><p>Sales region and customer segment.</p></div></div>
                </div>
            </div>
        </div>

        <div class="panel" style="margin-top:18px">
            <h3>🔍 Cleaned Dataset Preview</h3>
            <p>First 10 rows of the cleaned dataset.</p>
            <div class="data-table-wrap">{{ preview_html|safe }}</div>
        </div>
    </section>

    <section class="section" id="cleaning">
        <div class="section-heading">
            <small>STAGE 02</small>
            <h2>Data Cleaning</h2>
            <p>Preparing the dataset for analysis and machine learning.</p>
        </div>

        <div class="two-col">
            <div class="panel">
                <h3>🧹 Cleaning Operations</h3>
                <div class="process-list">
                    <div class="process"><b>01</b><div><strong>Duplicate Removal</strong><p>Checked and removed duplicate records.</p></div></div>
                    <div class="process"><b>02</b><div><strong>Missing Value Handling</strong><p>Filled missing values using suitable methods.</p></div></div>
                    <div class="process"><b>03</b><div><strong>Date Conversion</strong><p>Converted the Date column into a date format.</p></div></div>
                    <div class="process"><b>04</b><div><strong>Sales Calculation</strong><p>Created Sales using Quantity × Unit Price.</p></div></div>
                </div>
            </div>

            <div class="panel">
                <h3>✅ Cleaning Summary</h3>
                <div class="info-grid">
                    <div class="info-box"><small>Rows After Cleaning</small><strong>{{ cleaned_rows }}</strong></div>
                    <div class="info-box"><small>Columns After Cleaning</small><strong>{{ cleaned_columns }}</strong></div>
                    <div class="info-box"><small>Remaining Duplicates</small><strong>{{ duplicate_count }}</strong></div>
                    <div class="info-box"><small>Sales Column</small><strong style="font-size:15px">Created ✓</strong></div>
                </div>
                <div class="notice">Sales = Quantity × Unit Price. The cleaned file is stored as cleaned_sales_data.csv.</div>
            </div>
        </div>
    </section>

    <section class="section" id="eda">
        <div class="section-heading">
            <small>STAGE 03</small>
            <h2>Exploratory Data Analysis</h2>
            <p>Explore patterns and discover useful information from sales data.</p>
        </div>

        <div class="two-col">
            <div class="panel">
                <h3>🏆 Top Performing Product</h3>
                <h2 style="font:700 27px 'Space Grotesk';color:var(--green);margin:15px 0">{{ top_product }}</h2>
                <p>Total sales: ₹{{ "{:,.2f}".format(top_product_sales) }}</p>
            </div>
            <div class="panel">
                <h3>📅 Best Sales Month</h3>
                <h2 style="font:700 27px 'Space Grotesk';color:var(--cyan);margin:15px 0">{{ highest_month }}</h2>
                <p>Total sales: ₹{{ "{:,.2f}".format(highest_month_sales) }}</p>
            </div>
        </div>

        <div class="two-col" style="margin-top:18px">
            <div class="panel">
                <h3>Sales by Category</h3>
                <div class="data-table-wrap">{{ category_html|safe }}</div>
            </div>
            <div class="panel">
                <h3>Sales by Region</h3>
                <div class="data-table-wrap">{{ region_html|safe }}</div>
            </div>
            <div class="panel">
                <h3>Sales by Customer Type</h3>
                <div class="data-table-wrap">{{ customer_html|safe }}</div>
            </div>
            <div class="panel">
                <h3>📌 Key Finding</h3>
                <p>The dashboard compares sales across products, categories, regions and customer types. Use these insights to understand which segments contribute most to total sales.</p>
            </div>
        </div>
    </section>

    <section class="section" id="visualizations">
        <div class="section-heading">
            <small>STAGE 04</small>
            <h2>Sales Visualizations</h2>
            <p>Five charts generated by your data visualization Python file.</p>
        </div>

        <div class="graph-grid">
            <div class="graph-card">
                <h3>📊 Sales by Product</h3>
                <img src="/graphs/sales_by_product.png" alt="Sales by Product" onerror="this.alt='Graph not found. Check your graphs folder.';this.style.display='none';this.insertAdjacentHTML('afterend','<p>Graph not found. Check graphs/sales_by_product.png</p>')">
            </div>
            <div class="graph-card">
                <h3>🗂️ Sales by Category</h3>
                <img src="/graphs/sales_by_category.png" alt="Sales by Category" onerror="this.alt='Graph not found';this.style.display='none';this.insertAdjacentHTML('afterend','<p>Graph not found. Check your graphs folder.</p>')">
            </div>
            <div class="graph-card">
                <h3>🌍 Sales by Region</h3>
                <img src="/graphs/sales_by_region.png" alt="Sales by Region" onerror="this.style.display='none';this.insertAdjacentHTML('afterend','<p>Graph not found. Check your graphs folder.</p>')">
            </div>
            <div class="graph-card">
                <h3>👥 Sales by Customer Type</h3>
                <img src="/graphs/sales_by_customer_type.png" alt="Sales by Customer Type" onerror="this.style.display='none';this.insertAdjacentHTML('afterend','<p>Graph not found. Check your graphs folder.</p>')">
            </div>
            <div class="graph-card full">
                <h3>📅 Monthly Sales Trend</h3>
                <img src="/graphs/monthly_sales_trend.png" alt="Monthly Sales Trend" onerror="this.style.display='none';this.insertAdjacentHTML('afterend','<p>Graph not found. Check your graphs folder.</p>')">
            </div>
        </div>
    </section>

    <section class="section" id="prediction">
        <div class="section-heading">
            <small>STAGE 05</small>
            <h2>Machine Learning Sales Prediction</h2>
            <p>Enter product details and generate an estimated sales value using your trained Random Forest model.</p>
        </div>

        <div class="prediction-layout">
            <div class="panel">
                <h3>🚀 Enter Product Details</h3>

                <form method="POST" action="/#prediction">
                    <div class="form-grid">
                        <div>
                            <label>Product</label>
                            <select name="product" required>
                                {% for item in products %}
                                <option value="{{ item }}" {% if selected.product == item %}selected{% endif %}>{{ item }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <div>
                            <label>Category</label>
                            <select name="category" required>
                                {% for item in categories %}
                                <option value="{{ item }}" {% if selected.category == item %}selected{% endif %}>{{ item }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <div>
                            <label>Quantity</label>
                            <input type="number" name="quantity" min="1" required value="{{ selected.quantity }}" placeholder="Enter quantity">
                        </div>

                        <div>
                            <label>Unit Price (₹)</label>
                            <input type="number" name="unit_price" min="0.01" step="0.01" required value="{{ selected.unit_price }}" placeholder="Enter unit price">
                        </div>

                        <div>
                            <label>Region</label>
                            <select name="region" required>
                                {% for item in regions %}
                                <option value="{{ item }}" {% if selected.region == item %}selected{% endif %}>{{ item }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <div>
                            <label>Customer Type</label>
                            <select name="customer_type" required>
                                {% for item in customer_types %}
                                <option value="{{ item }}" {% if selected.customer_type == item %}selected{% endif %}>{{ item }}</option>
                                {% endfor %}
                            </select>
                        </div>
                    </div>

                    <button class="predict-btn" type="submit">✨ Predict Sales</button>
                </form>

                {% if error %}
                <p class="error">{{ error }}</p>
                {% endif %}
            </div>

            <div class="panel result-panel">
                {% if prediction is not none %}
                    <div class="result-emoji">🎯</div>
                    <h3>Prediction Result</h3>
                    <p>Estimated sales amount</p>
                    <div class="amount">₹{{ "{:,.2f}".format(prediction) }}</div>
                    <p>Your machine learning model generated this estimate from the details entered.</p>
                {% else %}
                    <div class="result-emoji">🧠</div>
                    <h3>Your Prediction Awaits!</h3>
                    <p>Fill in the product details and click Predict Sales to see your estimated sales amount here.</p>
                {% endif %}
            </div>
        </div>

        <div class="notice">
            Note: This model was trained on a small dataset of 100 records. Predictions are estimates and may not be accurate enough for real business decisions.
        </div>
    </section>

    <footer class="footer">
        SalesVision Dashboard · Built with Python, Flask, Pandas and Machine Learning ❤️
    </footer>

</main>

<script>
const navLinks = document.querySelectorAll(".nav-link");
navLinks.forEach(link => {
    link.addEventListener("click", () => {
        navLinks.forEach(item => item.classList.remove("active"));
        link.classList.add("active");
    });
});
</script>

</body>
</html>
"""


@app.route("/graphs/<path:filename>")
def graph_file(filename):
    return send_from_directory(GRAPHS_DIR, filename)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    selected = {
        "product": PRODUCTS[0],
        "category": CATEGORIES[0],
        "quantity": "",
        "unit_price": "",
        "region": REGIONS[0],
        "customer_type": CUSTOMER_TYPES[0]
    }

    if request.method == "POST":
        try:
            selected = {
                "product": request.form["product"],
                "category": request.form["category"],
                "quantity": request.form["quantity"],
                "unit_price": request.form["unit_price"],
                "region": request.form["region"],
                "customer_type": request.form["customer_type"]
            }

            quantity = int(selected["quantity"])
            unit_price = float(selected["unit_price"])

            if quantity <= 0 or unit_price <= 0:
                raise ValueError("Quantity and unit price must be positive.")

            if selected["product"] not in PRODUCTS:
                raise ValueError("Invalid product selected.")

            if selected["category"] not in CATEGORIES:
                raise ValueError("Invalid category selected.")

            if selected["region"] not in REGIONS:
                raise ValueError("Invalid region selected.")

            if selected["customer_type"] not in CUSTOMER_TYPES:
                raise ValueError("Invalid customer type selected.")

            input_data = pd.DataFrame([{
                "Product": selected["product"],
                "Category": selected["category"],
                "Quantity": quantity,
                "Unit_Price": unit_price,
                "Region": selected["region"],
                "Customer_Type": selected["customer_type"]
            }])

            prediction = float(model.predict(input_data)[0])

        except (ValueError, TypeError) as e:
            error = str(e) or "Please enter valid details."

    return render_template_string(
        HTML,
        products=PRODUCTS,
        categories=CATEGORIES,
        regions=REGIONS,
        customer_types=CUSTOMER_TYPES,
        selected=selected,
        prediction=prediction,
        error=error,
        total_sales=total_sales,
        total_orders=total_orders,
        total_quantity=total_quantity,
        average_sales=average_sales,
        top_product=top_product,
        top_product_sales=top_product_sales,
        highest_month=highest_month,
        highest_month_sales=highest_month_sales,
        original_rows=original_rows,
        original_columns=original_columns,
        missing_values=missing_values,
        cleaned_rows=cleaned_rows,
        cleaned_columns=cleaned_columns,
        duplicate_count=duplicate_count,
        preview_html=preview_html,
        category_html=category_html,
        region_html=region_html,
        customer_html=customer_html
    )


if __name__ == "__main__":
    app.run(debug=True)
