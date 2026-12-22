import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load CSV dataset
file_path = Path(__file__).with_name("sales_data.csv")
df = pd.read_csv(file_path)

# Data cleaning
df = df.drop_duplicates()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])

df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(0)
df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0)

df["Product"] = df["Product"].fillna("Unknown")
df["City"] = df["City"].fillna("Unknown")

# Calculate revenue
df["Revenue"] = df["Quantity"] * df["Price"]

# Display dataset
print("--- SALES DATA ---")
print(df)

# NumPy calculations
sales = df["Revenue"].to_numpy()

print("\n--- SALES SUMMARY ---")
print("Total Sales:", np.sum(sales))
print("Average Sales:", np.mean(sales))
print("Highest Sale:", np.max(sales))
print("Lowest Sale:", np.min(sales))

# Monthly sales analysis
df["Month"] = df["Date"].dt.strftime("%B")
monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\n--- MONTHLY SALES ---")
print(monthly_sales)

# City-wise sales analysis
city_sales = df.groupby("City")["Revenue"].sum()

print("\n--- CITY-WISE SALES ---")
print(city_sales)

# Top-selling products
product_sales = df.groupby("Product")["Quantity"].sum()
top_product = product_sales.idxmax()

print("\n--- TOP SELLING PRODUCT ---")
print(top_product)

# Save cleaned data
df.to_csv(
    Path(__file__).with_name("cleaned_sales_data.csv"),
    index=False
)

print("\nCleaned data saved successfully!")

# Create graphs
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
monthly_sales.plot(kind="bar")
plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Revenue")

plt.subplot(1, 2, 2)
city_sales.plot(kind="bar")
plt.title("City-wise Sales")
plt.xlabel("City")
plt.ylabel("Revenue")

plt.tight_layout()
plt.show()