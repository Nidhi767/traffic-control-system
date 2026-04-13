import pickle

# Load models
time_model = pickle.load(open("models/time_model.pkl", "rb"))
lane_model = pickle.load(open("models/lane_model.pkl", "rb"))

# Example input
lane1 = int(input("Lane 1 vehicles: "))
lane2 = int(input("Lane 2 vehicles: "))
lane3 = int(input("Lane 3 vehicles: "))
lane4 = int(input("Lane 4 vehicles: "))
density = float(input("Density: "))
period = int(input("Period (0/1/2): "))

data = [[lane1, lane2, lane3, lane4, density, period]]

green_time = time_model.predict(data)[0]
green_lane = lane_model.predict(data)[0]

print(f"\n🚦 Green Lane: {green_lane}")
print(f"⏱️ Green Time: {int(green_time)} sec")