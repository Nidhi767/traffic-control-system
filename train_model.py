import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_excel("traffic_data.xlsx")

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

df["period"] = df["period"].astype("category").cat.codes

# FEATURES
X = df[["lane1", "lane2", "lane3", "lane4", "density", "period"]]

# TARGETS
y_time = df["green_time"]
y_lane = df["green_lane"]

# Split
X_train, X_test, y_time_train, y_time_test = train_test_split(X, y_time, test_size=0.2)
_, _, y_lane_train, y_lane_test = train_test_split(X, y_lane, test_size=0.2)

# Model 1: Green Time
time_model = LinearRegression()
time_model.fit(X_train, y_time_train)

# Model 2: Green Lane
lane_model = RandomForestClassifier()
lane_model.fit(X_train, y_lane_train)

# Save models
with open("models/time_model.pkl", "wb") as f:
    pickle.dump(time_model, f)

with open("models/lane_model.pkl", "wb") as f:
    pickle.dump(lane_model, f)

print("Both models trained and saved!")