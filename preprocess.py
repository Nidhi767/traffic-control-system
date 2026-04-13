import pandas as pd

df = pd.read_excel("traffic_data.xlsx")

# Rename columns (important for coding)
df.columns = [
    "time",
    "period",
    "lane1",
    "lane2",
    "lane3",
    "lane4",
    "density",
    "green_time",
    "green_lane"
]

# Convert categorical column
df["period"] = df["period"].astype("category").cat.codes

print(df.head())