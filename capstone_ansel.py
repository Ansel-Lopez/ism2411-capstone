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
# Column names contain spaces and capitals.
# Dates contain missing values and inconsistent formats.
# Region and quantity_sold contain missing values.
# Unit prices contain dollar signs and negative values.
# Product categories contain typos and inconsistent capitalization.
# Quantities contain invalid values of 0 and 9999.
# The dataset contains 40 duplicate rows.

# --- 2. CLEAN ---

# Standardize column names for easier referencing.
df.columns = df.columns.str.lower().str.replace(" ", "_")

raw_rows = len(df)

# Remove duplicates to prevent double-counting sales.
df = df.drop_duplicates()

# Remove missing dates for accurate time analysis.
df = df.dropna(subset=["order_date"])

# Convert mixed date formats and flag invalid dates.
df["order_date"] = pd.to_datetime(df["order_date"],
                                  format="mixed",
                                  errors="coerce")

# Remove invalid dates.
df = df.dropna(subset=["order_date"])

# Convert currency text to numeric values for calculations.
df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns to focus on forward sales.
df = df[df["unit_price"] >= 0]

# Remove invalid quantities that distort sales totals.
df = df[df["quantity_sold"] != 9999]
df = df[df["quantity_sold"] != 0]

# Fill missing quantities with the median to limit outlier influence.
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Label missing regions as Unknown to preserve sales.
df["region"] = df["region"].fillna("Unknown")

# Standardize category names for accurate grouping.
df["product_category"] = df["product_category"].str.strip().str.title()

# Correct category misspellings.
df["product_category"] = df["product_category"].replace({
    "Electronix": "Electronics",
    "Furnitu Re": "Furniture"
})

# Verify the cleaning results.
print("Raw rows:", raw_rows)
print("Clean shape:", df.shape)
print("Rows removed:", raw_rows - len(df))
print(df.isnull().sum())
print(df["product_category"].value_counts())
print(df["region"].value_counts())
print(df.describe())
df.info()

# Cleaning retained 4747 of 5000 rows (94.94%),
# with no remaining missing values.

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
# Total sales revenue was $2,027,118.34 across 4747 order lines,
# with an average order-line value of $427.03.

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

# --- 6. BUSINESS QUESTION 2 ---
# Which months generate the highest revenue compared to average?

monthly_revenue = df.groupby("month")["revenue"].sum().reset_index()

print("\nMonthly revenue:")
print(monthly_revenue)

average = monthly_revenue["revenue"].mean()
peak = monthly_revenue["revenue"].max()
percentage = ((peak - average) / average) * 100

print("Average monthly revenue:", average)
print("Highest monthly revenue:", peak)
print("Percentage above average:", percentage)

# A line chart shows revenue changes over time.
plt.figure(figsize=(10, 5))

plt.plot(monthly_revenue["month"], monthly_revenue["revenue"],
         marker="o", color="steelblue", linewidth=2)

plt.axhline(average, color="red", linestyle="--", label="Monthly Average")

plt.title("Monthly Sales Revenue - 2025",
          fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Revenue ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_monthly_revenue.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: December generated $216,243.15 in revenue,
# 28.01% above the monthly average, followed closely by November.

# --- 7. BUSINESS QUESTION 3 ---
# Which customer segment has the highest average order-line value?

segment_revenue = (df.groupby("customer_segment")["revenue"]
                   .mean()
                   .reset_index()
                   .sort_values("revenue", ascending=False))

print("\nAverage order-line value by customer segment:")
print(segment_revenue)

corporate = df[df["customer_segment"] == "Corporate"]["revenue"].mean()
consumer = df[df["customer_segment"] == "Consumer"]["revenue"].mean()

difference = ((corporate - consumer) / consumer) * 100

print("Corporate average:", corporate)
print("Consumer average:", consumer)
print("Percentage difference:", difference)

# A bar chart compares average spending across customer segments.

plt.figure(figsize=(8, 5))

sns.barplot(data=segment_revenue,
            x="customer_segment",
            y="revenue",
            color="seagreen")

plt.title("Average Order-Line Value by Customer Segment",
          fontsize=14, fontweight="bold")
plt.xlabel("Customer Segment")
plt.ylabel("Average Order-Line Value ($)")
plt.tight_layout()
plt.savefig("charts/q3_customer_segment.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Corporate customers averaged $651.27 per order line,
# 104.06% more than Consumer customers at $319.15.

# --- 8. SAVE CLEAN DATA ---

# Save the cleaned dataset for future analysis.
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete. Clean data saved to data/clean_data.csv")