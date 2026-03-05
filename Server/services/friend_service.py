"""
Friend management service — thin layer over FriendDAO.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from config import config
from dao.friend_dao import FriendDAO
from services.face_service import average_embedding, embedding_from_bytes

logger = logging.getLogger(__name__)

# ── singleton DAO ────────────────────────────────────────────────────────────
friend_dao = FriendDAO(
    host=config.get("database", "database.host"),
    user=config.get("database", "database.user"),
    password=config.get("database", "database.password"),
    database=config.get("database", "database.dbname"),
)

try:
    friend_dao.connect()
    logger.info("Friend DB connection successful")
except Exception as exc:
    logger.error("Friend DB connection error: %s", exc)


# ── public API ───────────────────────────────────────────────────────────────

def register_friend(user_id: int, name: str, image_bytes_list: list[bytes]) -> dict[str, Any]:
    """
    Register a new friend by computing the average embedding from 1-10 photos.

    Args:
        user_id:          The app user's id.
        name:             Friend's display name.
        image_bytes_list: Raw JPEG/PNG bytes for each uploaded photo.

    Returns:
        {"success": True, "friend_id": int}  or  {"success": False, "error": str}
    """
    embeddings: list[np.ndarray] = []

    for img_bytes in image_bytes_list:
        faces = embedding_from_bytes(img_bytes)
        if faces:
            embeddings.append(faces[0]["embedding"])  # take the first detected face

    if not embeddings:
        return {"success": False, "error": "No faces detected in any of the uploaded images."}

    avg_emb = average_embedding(embeddings)
    friend_id = friend_dao.add_friend(user_id, name, avg_emb)
    return {"success": True, "friend_id": friend_id}


def list_friends(user_id: int) -> list[dict[str, Any]]:
    """
    Return ALL friends in the database (ignoring user_id for shared access).
    """
    rows = friend_dao.get_all_friends()
    return [{"id": r["id"], "name": r["name"]} for r in rows]


def remove_friend(friend_id: int, user_id: int) -> bool:
    return friend_dao.delete_friend(friend_id, user_id)


def get_all_embeddings() -> list[dict[str, Any]]:
    """
    Return all friend embeddings (name + np.ndarray) for use in live detection.
    """
    return friend_dao.get_all_friends()
