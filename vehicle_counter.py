import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def count_lanes(frame):
    h, w, _ = frame.shape

    lane_counts = [0, 0, 0, 0]

    results = model(frame)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            if cls in [2, 3, 5, 7]:
                x1, y1, x2, y2 = box.xyxy[0]

                center_x = int((x1 + x2) / 2)

                if center_x < w/4:
                    lane_counts[0] += 1
                elif center_x < w/2:
                    lane_counts[1] += 1
                elif center_x < 3*w/4:
                    lane_counts[2] += 1
                else:
                    lane_counts[3] += 1

    return lane_counts

def calculate_density(lanes):
    total = sum(lanes)
    return total / 4