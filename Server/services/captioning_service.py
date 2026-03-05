"""
BLIP-based captioning service.

For each detected object crop (from YOLO bounding box), this service
generates a short natural-language description using BLIP.
The model is loaded once at module import to avoid reloading on every request.
"""

from __future__ import annotations

import io
import logging
from functools import lru_cache

from PIL import Image

logger = logging.getLogger(__name__)

# ── lazy import so the server still starts even if transformers is missing ──
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    import torch

    _PROCESSOR = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    _MODEL = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL.to(_DEVICE)
    _MODEL.eval()
    BLIP_AVAILABLE = True
    logger.info("BLIP captioning model loaded on %s", _DEVICE)

except Exception as exc:  # broad catch – transformers not installed etc.
    BLIP_AVAILABLE = False
    logger.warning("BLIP not available (%s). Falling back to YOLO class names.", exc)


def caption_crop(image_bytes: bytes, max_new_tokens: int = 30) -> str | None:
    """
    Generate a short caption for a raw image crop (JPEG/PNG bytes).

    Returns:
        A caption string like "a wooden dining chair near a wall",
        or None if BLIP is unavailable or the model fails.
    """
    if not BLIP_AVAILABLE:
        return None

    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = _PROCESSOR(pil_image, return_tensors="pt").to(_DEVICE)

        with __import__("torch").no_grad():
            output_ids = _MODEL.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=4,
            )

        caption: str = _PROCESSOR.decode(output_ids[0], skip_special_tokens=True)
        return caption.strip()

    except Exception as exc:
        logger.error("BLIP captioning failed: %s", exc)
        return None


def caption_crop_cv2(bgr_crop, max_new_tokens: int = 30) -> str | None:
    """
    Convenience wrapper that accepts an OpenCV BGR numpy array.
    """
    if not BLIP_AVAILABLE:
        return None
    try:
        import cv2
        import numpy as np

        _, buf = cv2.imencode(".jpg", bgr_crop)
        return caption_crop(bytes(buf), max_new_tokens=max_new_tokens)
    except Exception as exc:
        logger.error("BLIP crop encode failed: %s", exc)
        return None
