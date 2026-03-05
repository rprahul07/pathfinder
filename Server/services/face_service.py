"""
Face recognition service using DeepFace (already installed).

Pipeline:
  1. Detect all faces in a frame using DeepFace's built-in detector.
  2. For each face: produce a 512-d L2-normalised embedding (Facenet512 backend).
  3. Compare against stored friend embeddings via cosine similarity.
  4. Return match results with name + estimated distance.

Why DeepFace instead of InsightFace:
  - InsightFace requires Microsoft C++ Build Tools to compile on Windows.
  - DeepFace is already in requirements.txt and works out-of-the-box.
  - Facenet512 gives a 512-d embedding with accuracy comparable to ArcFace.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ── Lazy import ──────────────────────────────────────────────────────────────
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    logger.info("DeepFace loaded successfully.")
except Exception as exc:
    DEEPFACE_AVAILABLE = False
    logger.warning("DeepFace not available (%s). Friend detection disabled.", exc)

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME   = "Facenet512"   # 512-d embedding, high accuracy
DETECTOR     = "opencv"       # fast detector; alternatives: "retinaface", "mtcnn"
COSINE_THRESHOLD = 0.40       # cosine distance < threshold → match (lower = stricter)


# ── Embedding helpers ─────────────────────────────────────────────────────────

def embedding_from_bytes(image_bytes: bytes) -> list[dict[str, Any]]:
    """
    Detect all faces in raw JPEG/PNG bytes and return their embeddings.

    Returns:
        List of dicts: {
            "bbox": [x, y, w, h],
            "embedding": np.ndarray (512-d, L2-normalised),
        }
    """
    if not DEEPFACE_AVAILABLE:
        return []

    try:
        import cv2
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return []
        return compute_embedding(frame)
    except Exception as exc:
        logger.error("embedding_from_bytes failed: %s", exc)
        return []


def compute_embedding(bgr_frame: np.ndarray) -> list[dict[str, Any]]:
    """
    Detect all faces in an OpenCV BGR frame and return their embeddings.

    Returns:
        List of dicts: {
            "bbox": [x, y, w, h],
            "embedding": np.ndarray (512-d, L2-normalised),
        }
    """
    if not DEEPFACE_AVAILABLE:
        return []

    try:
        import cv2
        # Convert BGR → RGB (DeepFace expects RGB)
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        results = DeepFace.represent(
            img_path       = rgb,
            model_name     = MODEL_NAME,
            detector_backend = DETECTOR,
            enforce_detection = False,   # don't crash if no face found
        )

        output = []
        for r in results:
            raw_emb = np.array(r["embedding"], dtype=np.float32)
            norm    = np.linalg.norm(raw_emb)
            emb     = raw_emb / norm if norm > 0 else raw_emb

            # DeepFace returns facial_area dict: {x, y, w, h}
            fa   = r.get("facial_area", {})
            bbox = [fa.get("x", 0), fa.get("y", 0),
                    fa.get("w", 0), fa.get("h", 0)]

            output.append({"bbox": bbox, "embedding": emb})

        return output

    except Exception as exc:
        logger.error("compute_embedding failed: %s", exc)
        return []


def average_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    """
    Compute the mean of multiple embeddings, re-normalised to unit length.
    Used when registering a friend from 5-10 reference images.
    """
    stacked = np.stack(embeddings, axis=0)
    mean    = stacked.mean(axis=0)
    norm    = np.linalg.norm(mean)
    return mean / norm if norm > 0 else mean


# ── Similarity ────────────────────────────────────────────────────────────────

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine distance (0 = identical). Both vectors must be unit-norm."""
    return float(1.0 - float(np.dot(a, b)))


# ── Live recognition ──────────────────────────────────────────────────────────

def identify_faces(
    bgr_frame: np.ndarray,
    known_friends: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Detect faces in the frame and match each against known_friends.

    Args:
        bgr_frame:     OpenCV BGR image.
        known_friends: list of {
            "name": str,
            "embedding": np.ndarray or list (512-d, unit-norm)
        }

    Returns:
        list of {
            "name": str | "Unknown",
            "distance_m": float,    # rough estimate in metres
            "bbox": [x, y, w, h],
            "confidence": float,    # 1 - cosine_distance to best match
            "speech": str,          # ready-to-speak sentence
        }
    """
    faces = compute_embedding(bgr_frame)
    if not faces:
        return []

    recognised = []

    for face in faces:
        emb  = face["embedding"]
        bbox = face["bbox"]          # [x, y, w, h]

        # ── rough distance from face bounding-box height ──────────────────
        face_h_px  = bbox[3]  # height in pixels
        # Real average face height ≈ 23 cm; focal length ≈ 500 px
        distance_m = float(round((0.23 * 500) / face_h_px, 1)) if face_h_px > 0 else 99.0

        # ── cosine matching ───────────────────────────────────────────────
        best_name = "Unknown"
        best_sim  = 0.0

        for friend in known_friends:
            ref_emb = np.array(friend["embedding"], dtype=np.float32)
            dist    = cosine_distance(emb, ref_emb)
            sim     = 1.0 - dist
            if dist < COSINE_THRESHOLD and sim > best_sim:
                best_sim  = sim
                best_name = friend["name"]

        speech = (
            f"{best_name} is {distance_m} meters ahead"
            if best_name != "Unknown"
            else "Unknown person ahead"
        )

        recognised.append({
            "name":       best_name,
            "distance_m": distance_m,
            "bbox":       bbox,
            "confidence": float(round(best_sim, 3)),
            "speech":     speech,
        })

    return recognised
