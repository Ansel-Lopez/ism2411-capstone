"""
ISM2411 Capstone - Retail Store Sales Analysis
Author: Ansel Lopez
Date: December 6, 2026

Business Questions:
1. Which product category generates the most revenue,
   and is it consistent across all four regions?

2. Which months generate the highest sales revenue,
   and how much do they exceed the monthly average?

3. Which customer segment has the highest average
   order-line value, and how does Corporate compare
   with Consumer?

AI Disclosure:
ChatGPT was used for syntax assistance, debugging,
and project development for practice.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. LOAD ---

DATA_FILE = "data/capstone_retail.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df["Product Category"].value_counts())
print("Duplicate rows:", df.duplicated().sum())

# Data quality observations:
# The raw dataset contains 5000 rows and 6 columns.
# Column names contain spaces and capital letters.
# Order Date has 17 missing values and inconsistent date formats.
# Some dates contain invalid text.
# Region has 134 missing values.
# Quantity Sold has 107 missing values.
# Unit Price is stored as text and contains dollar signs.
# Negative unit prices represent product returns.
# Product Category contains inconsistent capitalization,
# extra spaces, and misspellings.
# Quantity Sold contains unusual values of 0 and 9999.
# The dataset contains 40 exact duplicate rows.

# --- 2. CLEAN ---

# Standardize column names to make them easier to reference.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Record the original number of rows for comparison.
raw_rows = len(df)

# Remove duplicate rows to prevent double-counting sales.
df = df.drop_duplicates()

# Remove rows without dates because they cannot be used
# to accurately analyze monthly revenue.
df = df.dropna(subset=["order_date"])

# Convert mixed date formats and turn invalid dates into NaT.
df["order_date"] = pd.to_datetime(df["order_date"],
                                  format="mixed",
                                  errors="coerce")

# Remove invalid dates to ensure accurate time-based analysis.
df = df.dropna(subset=["order_date"])

# Remove dollar signs and commas so prices can be used
# in mathematical calculations.
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude product returns because the analysis focuses
# on forward sales rather than net revenue.
df = df[df["unit_price"] >= 0]

# Remove impossible quantities of 9999 and zero because
# they do not represent valid completed sales.
df = df[df["quantity_sold"] != 9999]
df = df[df["quantity_sold"] != 0]

# Fill missing quantities with the median because it
# represents a typical quantity without outlier influence.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Label missing regions as Unknown to preserve sales
# without incorrectly assigning them to another region.
df["region"] = df["region"].fillna("Unknown")

# Standardize capitalization and remove extra spaces
# to prevent the same category from appearing separately.
df["product_category"] = df["product_category"].str.strip().str.title()

# Correct misspelled categories to ensure accurate grouping.
df["product_category"] = df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

# Verify that cleaning resolved the data quality issues.
print("Raw rows:", raw_rows)
print("Clean shape:", df.shape)
print("Rows removed:", raw_rows - len(df))
print(df.isnull().sum())
print(df["product_category"].value_counts())
print(df["region"].value_counts())

print(df.describe())
df.info()

# Cleaning results:
# The dataset was reduced from 5000 to 4747 rows.
# A total of 253 rows were removed, retaining 94.94% of the data.
# All remaining columns have no missing values.
# Dates and monetary values now have appropriate data types.
# Missing regions were labeled Unknown rather than discarded.

# --- 3. DERIVED COLUMNS ---

# Calculate revenue for each order line.
df["revenue"] = df["unit_price"] * df["quantity_sold"]

# Extract the month to analyze monthly revenue trends.
df["month"] = df["order_date"].dt.month

# Extract the quarter to allow quarterly comparisons.
df["quarter"] = df["order_date"].dt.quarter

# Verify the calculated columns.
print(df.head())
print("Shape after derived columns:", df.shape)

# --- 4. DESCRIPTIVE SUMMARY ---

# Display descriptive statistics for the cleaned dataset.
print("\nDescriptive statistics:")
print(df.describe())

# Calculate overall sales revenue.
print("\nTotal revenue:", df["revenue"].sum())

# Calculate the average and median order-line value.
print("Average order-line value:", df["revenue"].mean())
print("Median order-line value:", df["revenue"].median())

# Calculate total units sold.
print("Total units sold:", df["quantity_sold"].sum())

# Compare total revenue across regions.
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# Descriptive summary:
# Total sales revenue was $2,027,118.34 across 4747 order lines.
# Total units sold were 16528.
# The average order-line value was $427.03,
# compared to a median of $159.96.
# The South region generated the highest regional revenue
# at $618,133.40.

# --- 5. BUSINESS QUESTION 1 ---
# Which product category generates the most revenue,
# and is it consistent across all four regions?

category_revenue = (df.groupby("product_category")["revenue"]
                    .sum()
                    .reset_index()
                    .sort_values("revenue", ascending=False))

print("\nTotal revenue by product category:")
print(category_revenue)

# Calculate each category's percentage of total revenue.
category_revenue["percentage"] = (
    category_revenue["revenue"] / df["revenue"].sum() * 100
)

print(category_revenue)

# Exclude Unknown because it is not a geographic region.
known_regions = df[df["region"] != "Unknown"]

regional_category = (known_regions.groupby(["region", "product_category"])["revenue"]
                     .sum()
                     .reset_index()
                     .sort_values("revenue", ascending=False))

print("\nProduct category revenue by region:")
print(regional_category)

# A grouped bar chart allows comparison of product
# category revenue across all four geographic regions.

plt.figure(figsize=(12, 6))

sns.barplot(data=regional_category,
            x="product_category",
            y="revenue",
            hue="region",
            palette="Set2")

plt.title("Product Category Revenue by Region",
          fontsize=14, fontweight="bold")
plt.xlabel("Product Category")
plt.ylabel("Revenue ($)")
plt.xticks(rotation=30, ha="right")
plt.legend(title="Region")
plt.tight_layout()
plt.savefig("charts/q1_category_revenue.png", dpi=150, bbox_inches="tight")
plt.show()

# Electronics generated 40.97% of total sales revenue
# and led all four regions, accounting for 56.95% of
# Western revenue compared to 30.91% of Southern revenue.