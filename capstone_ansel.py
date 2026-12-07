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