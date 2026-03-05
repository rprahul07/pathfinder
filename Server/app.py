"""
PathFinder FastAPI server — main entry point.

/predict endpoint now does three passes:
  1. YOLOv8   → bounding boxes + obstacle avoidance command
  2. BLIP      → richer caption per detected object crop
  3. InsightFace → face recognition → "Rahul is 2 m ahead" if matched

The combined response is consumed by both RoamMode and NavigationMode.
"""

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

from static.distances import KNOWN_WIDTHS, FOCAL_LENGTH
from routes.auth import router as auth_router
from routes.friends import router as friends_router

# ── AI services ──────────────────────────────────────────────────────────────
from services.captioning_service import caption_crop_cv2, BLIP_AVAILABLE
from services.face_service import identify_faces, DEEPFACE_AVAILABLE
from services.friend_service import get_all_embeddings

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="PathFinder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(friends_router)

# ── YOLO ─────────────────────────────────────────────────────────────────────
model = YOLO("assets/yolov8n.pt")

classNames = [
    'person', 'bicycle', 'car', 'motorbike', 'aeroplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'sofa', 'pottedplant',
    'bed', 'diningtable', 'toilet', 'tvmonitor', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush',
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def calculate_distance(actual_width: float, px_width: int, focal_length: float) -> float:
    return (actual_width * focal_length) / px_width


def _build_description(object_name: str, blip_caption: str | None) -> str:
    """
    Combine YOLO class label with BLIP caption into a single TTS-friendly phrase.

    Examples:
        YOLO="chair",  BLIP="a wooden dining chair near a wall"
          → "Wooden dining chair near a wall"
        YOLO="bottle", BLIP=None
          → "bottle"
    """
    if blip_caption:
        # Strip leading articles the model often adds ("a ", "an ", "the ")
        for prefix in ("a ", "an ", "the "):
            if blip_caption.lower().startswith(prefix):
                blip_caption = blip_caption[len(prefix):]
                break
        return blip_caption.capitalize()
    return object_name


# ── Main endpoint ─────────────────────────────────────────────────────────────

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()

    if not contents:
        return {"error": "Empty image received"}

    np_arr = np.frombuffer(contents, np.uint8)
    if np_arr.size == 0:
        return {"error": "Invalid image buffer"}

    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Failed to decode image"}

    try:
        height, width, _ = frame.shape

        # ── PASS 1 : YOLO obstacle detection ─────────────────────────────────
        results = model(frame)

        zones: dict[str, list] = {"left": [], "center": [], "right": []}
        center_clear_distance = float("inf")
        detected_objects = []          # enriched list for the response

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                px_width = x2 - x1
                x_center = (x1 + x2) // 2

                cls = int(box.cls[0])
                object_name = classNames[cls]

                known_width = KNOWN_WIDTHS.get(object_name)
                if known_width and px_width > 0:
                    distance = calculate_distance(known_width, px_width, FOCAL_LENGTH)
                else:
                    distance = 999.0

                # Zone allocation
                if x_center < width / 3:
                    zone = "left"
                elif x_center < 2 * width / 3:
                    zone = "center"
                else:
                    zone = "right"

                zones[zone].append({"name": object_name, "distance": round(distance)})

                if zone == "center" and distance < center_clear_distance:
                    center_clear_distance = distance

                # ── PASS 2 : BLIP captioning (only for close objects) ─────
                blip_caption = None
                if BLIP_AVAILABLE and distance < 300:          # cap to nearby objects
                    # Clamp crop to frame bounds
                    cx1 = max(0, x1); cy1 = max(0, y1)
                    cx2 = min(width, x2); cy2 = min(height, y2)
                    crop = frame[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        blip_caption = caption_crop_cv2(crop)

                description = _build_description(object_name, blip_caption)

                detected_objects.append({
                    "label": object_name,
                    "description": description,
                    "distance": round(distance),
                    "zone": zone,
                    "bbox": [x1, y1, x2, y2],
                })

        # ── PASS 3 : Face / friend recognition ────────────────────────────────
        friend_alerts: list[dict] = []
        if DEEPFACE_AVAILABLE:
            known_friends = get_all_embeddings()
            if known_friends:
                friend_alerts = identify_faces(frame, known_friends)

        # ── DECISION LOGIC ────────────────────────────────────────────────────
        command = "go_straight"
        safe_threshold = 80   # inches ≈ 2 m

        if center_clear_distance < 40:
            left_blocked  = any(o["distance"] < 40 for o in zones["left"])
            right_blocked = any(o["distance"] < 40 for o in zones["right"])
            command = "turn_left" if not left_blocked else ("turn_right" if not right_blocked else "stop")

        elif center_clear_distance < safe_threshold:
            left_blocked  = len(zones["left"]) > 0
            right_blocked = len(zones["right"]) > 0
            command = "turn_left" if not left_blocked else ("turn_right" if not right_blocked else "stop")

        else:
            command = "go_straight"

        response = {
            "command": command,
            "center_clear_distance": round(center_clear_distance) if center_clear_distance != float("inf") else 200,
            "zones": zones,
            "detected_objects": detected_objects,   # enriched with BLIP descriptions
            "friend_alerts": friend_alerts,          # face recognition results
        }

        print(response)
        return response

    except Exception as exc:
        return {"error": str(exc)}


# ── Dev runner ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
