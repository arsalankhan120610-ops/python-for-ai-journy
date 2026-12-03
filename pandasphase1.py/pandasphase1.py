import pandas as pd

df = pd.DataFrame({
    "order_date": ["2024-01-15", "2024-02-20", "2024-03-10", "2024-03-25"],
    "amount": [100, 200, 150, 300]
})

# Convert string to datetime
df["order_date"] = pd.to_datetime(df["order_date"])

# Extract parts
df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month
df["day_of_week"] = df["order_date"].dt.day_name()

print(df)

# Filter by date range
march = df[df["order_date"] >= "2024-03-01"]
print("\nMarch orders:\n", march)