import cv2
import time
from ultralytics import YOLO
from datetime import datetime
import os

# MODEL_PATH = r"model\best.pt"
# VIDEO_PATH = r"Test_videos\video.mp4"
MODEL_PATH = os.environ.get("MODEL_PATH", "models/best.pt")
VIDEO_PATH = os.environ.get("VIDEO_PATH", "videos/input.mp4")
HEADLESS = os.environ.get("HEADLESS", "false").lower() == "true"
CONF = 0.3
ALERT_COOLDOWN = 5

PERSON_ID = 6
NONE_ID = 5

PPE_CLASSES = {
    0: "Helmet",
    1: "Gloves",
    2: "Vest",
    3: "Boots",
    4: "Goggles",
}


VIOLATION_CLASSES = {
    7: "Helmet",   # no_helmet
    8: "Goggles",  # no_goggle
    9: "Gloves",   # no_gloves
    10: "Boots",   # no_boots
}

os.makedirs("outputs", exist_ok=True)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
out_path = f"outputs/ppe_output_{timestamp}.mp4"
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

last_alert_time = {}
frame_count = 0

print(f"Processing: {VIDEO_PATH}")
print(f"Output will be saved to: {out_path}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=CONF, verbose=False, device="cpu")[0]
    now = time.time()

    persons = []      
    ppe_found = set()  
    violations = []    

    if results.boxes is not None:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(c) for c in box.xyxy[0].tolist()]

            if cls_id == NONE_ID:
                continue

            elif cls_id == PERSON_ID:
                persons.append((x1, y1, x2, y2, conf))

            elif cls_id in PPE_CLASSES:
                ppe_found.add(cls_id)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(frame, f"{PPE_CLASSES[cls_id]} {conf:.2f}",
                            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 200, 0), 2)

            elif cls_id in VIOLATION_CLASSES:
                violations.append({
                    "cls_id": cls_id,
                    "label": VIOLATION_CLASSES[cls_id],
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2)
                })

    
    if persons:
        
        for (x1, y1, x2, y2, conf) in persons:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
            cv2.putText(frame, f"Person {conf:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 165, 0), 2)

        active_alerts = []
        for v in violations:
            x1, y1, x2, y2 = v["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"NO {v['label'].upper()} {v['conf']:.2f}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)

            key = f"no_{v['label']}"
            if now - last_alert_time.get(key, 0) > ALERT_COOLDOWN:
                print(f"[ALERT] Frame {frame_count} | NO {v['label'].upper()} detected | conf={v['conf']:.2f}")
                last_alert_time[key] = now
                active_alerts.append(f"NO {v['label'].upper()}")


        if active_alerts or violations:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            all_violation_labels = [f"NO {v['label'].upper()}" for v in violations]
            banner_text = f"PPE VIOLATION: {', '.join(all_violation_labels)}"
            cv2.putText(frame, banner_text,
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 255, 255), 2)

    cv2.putText(frame, f"Frame: {frame_count} | Persons: {len(persons)}",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (150, 150, 150), 1)

    writer.write(frame)

    if not HEADLESS:
        cv2.imshow("PPE Detection | Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    frame_count += 1

cap.release()
writer.release()
cv2.destroyAllWindows()
print(f"\nDone. {frame_count} frames processed.")
print(f"Output saved: {out_path}")