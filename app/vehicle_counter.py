import cv2
import numpy as np

def count_lanes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Background subtractor (detect moving objects)
    fg = cv2.createBackgroundSubtractorMOG2()
    mask = fg.apply(gray)

    # Remove noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find contours (vehicles)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]

    lanes = [0, 0, 0, 0]

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area > 500:  # filter small objects
            x, y, cw, ch = cv2.boundingRect(cnt)

            cx = x + cw // 2

            # Assign to lanes
            if cx < w/4:
                lanes[0] += 1
            elif cx < w/2:
                lanes[1] += 1
            elif cx < 3*w/4:
                lanes[2] += 1
            else:
                lanes[3] += 1

            # Draw box
            cv2.rectangle(frame, (x,y), (x+cw,y+ch), (0,255,0), 2)

    return lanes


def calculate_density(lanes):
    return sum(lanes) / 4