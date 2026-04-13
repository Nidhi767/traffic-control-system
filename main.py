import cv2
import pickle
from vehicle_counter import count_lanes, calculate_density

# Load models
time_model = pickle.load(open("models/time_model.pkl", "rb"))
lane_model = pickle.load(open("models/lane_model.pkl", "rb"))

cap = cv2.VideoCapture("traffic.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    lanes = count_lanes(frame)
    density = calculate_density(lanes)

    # Dummy period (you can improve later)
    period = 1

    data = [[lanes[0], lanes[1], lanes[2], lanes[3], density, period]]

    green_time = int(time_model.predict(data)[0])
    green_lane = int(lane_model.predict(data)[0])

    # Display
    cv2.putText(frame, f"L1:{lanes[0]} L2:{lanes[1]} L3:{lanes[2]} L4:{lanes[3]}",
                (20,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Green Lane: {green_lane}",
                (20,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.putText(frame, f"Time: {green_time} sec",
                (20,150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Traffic System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()