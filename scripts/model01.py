import cv2
import time
import threading
import numpy as np
from collections import Counter
from ultralytics import YOLO

# Load models
variety_model = YOLO('models\best variety finalist.pt')
red_lady_ripeness_model = YOLO('models\bestRed Lady RipenessFinal.pt')
solo_ripeness_model = YOLO('models\solo ripeness.pt')
quality_model = YOLO('models\quality.pt')

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

# Parameters
CONF_THRESHOLD = 0.5
SCAN_DURATION = 10

# Prediction lists
variety_preds, ripeness_preds, quality_preds = [], [], []
scanning = True
start_time = time.time()

# Labels
variety_label = "Variety: ..."
ripeness_label = "Ripeness: ..."
quality_label = "Quality: ..."

# Predict functions
def predict_variety(frame):
    global variety_label
    results = variety_model.predict(source=frame, imgsz=224, verbose=False)[0]
    probs = results.probs
    if probs:
        idx = probs.top1
        conf = probs.data[idx].item()
        name = variety_model.names[idx]
        if conf >= CONF_THRESHOLD:
            label = f"{name} ({conf:.2f})"
            variety_preds.append(label)
            variety_label = f"Variety: {label}"
        else:
            variety_preds.append("Null")
            variety_label = "Variety: Null"
    else:
        variety_preds.append("Null")
        variety_label = "Variety: Null"

def predict_ripeness(frame, selected_model):
    global ripeness_label
    results = selected_model.predict(source=frame, imgsz=224, verbose=False)[0]
    probs = results.probs
    if probs:
        idx = probs.top1
        conf = probs.data[idx].item()
        name = selected_model.names[idx]
        if conf >= CONF_THRESHOLD:
            label = f"{name} ({conf:.2f})"
            ripeness_preds.append(label)
            ripeness_label = f"Ripeness: {label}"
        else:
            ripeness_preds.append("Null")
            ripeness_label = "Ripeness: Null"
    else:
        ripeness_preds.append("Null")
        ripeness_label = "Ripeness: Null"

def predict_quality(frame):
    global quality_label
    results = quality_model.predict(source=frame, imgsz=224, verbose=False)[0]
    probs = results.probs
    if probs:
        idx = probs.top1
        conf = probs.data[idx].item()
        name = quality_model.names[idx]
        if conf >= CONF_THRESHOLD:
            label = f"{name} ({conf:.2f})"
            quality_preds.append(label)
            quality_label = f"Quality: {label}"
        else:
            quality_preds.append("Null")
            quality_label = "Quality: Null"
    else:
        quality_preds.append("Null")
        quality_label = "Quality: Null"

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    if scanning:
        # Predict variety first
        t1 = threading.Thread(target=predict_variety, args=(frame,))
        t1.start()
        t1.join()

        # Only continue if variety is not null
        if len(variety_preds) >= 3:
            most_common_variety = Counter(variety_preds).most_common(1)[0][0]

            if "Null" not in most_common_variety:
                # Choose ripeness model
                selected_model = None
                if "red" in most_common_variety.lower():
                    selected_model = red_lady_ripeness_model
                elif "solo" in most_common_variety.lower():
                    selected_model = solo_ripeness_model

                # Run ripeness and quality prediction
                if selected_model:
                    t2 = threading.Thread(target=predict_ripeness, args=(frame, selected_model))
                    t3 = threading.Thread(target=predict_quality, args=(frame,))
                    t2.start()
                    t3.start()
                    t2.join()
                    t3.join()

        # Stop scanning after duration
        if time.time() - start_time >= SCAN_DURATION:
            scanning = False

    # Frame for variety and ripeness
    left_frame = frame.copy()
    cv2.putText(left_frame, variety_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    if "Null" not in variety_label:
        cv2.putText(left_frame, ripeness_label, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Frame for quality
    right_frame = frame.copy()
    if "Null" not in variety_label:
        cv2.putText(right_frame, quality_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)

    # Combine and show
    combined_frame = np.hstack((left_frame, right_frame))
    cv2.imshow("Fruit Classification", combined_frame)

    # Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('n'):
        # Reset for new scan
        scanning = True
        start_time = time.time()
        variety_preds.clear()
        ripeness_preds.clear()
        quality_preds.clear()
        variety_label = "Variety: ..."
        ripeness_label = "Ripeness: ..."
        quality_label = "Quality: ..."

cap.release()
cv2.destroyAllWindows()