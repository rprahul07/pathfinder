"""
Friend management API routes.

Endpoints:
    POST /api/friends/register  — register a new friend (multipart, up to 10 photos)
    GET  /api/friends/          — list friends for a user
    DELETE /api/friends/{friend_id} — remove a friend
"""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from services.friend_service import get_all_embeddings, list_friends, register_friend, remove_friend

router = APIRouter(
    prefix="/api/friends",
    tags=["friends"],
    responses={404: {"description": "Not found"}},
)


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register_friend_endpoint(
    user_id: int = Form(...),
    friend_name: str = Form(...),
    photos: List[UploadFile] = File(...),
):
    """
    Register a close friend by uploading 1-10 photos of their face.

    - **user_id**: the logged-in user's id
    - **friend_name**: display name (e.g. "Rahul")
    - **photos**: 1-10 JPEG/PNG images
    """
    if len(photos) > 10:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 10 photos allowed per registration.",
        )

    image_bytes_list = [await p.read() for p in photos]
    result = register_friend(user_id, friend_name, image_bytes_list)

    if not result["success"]:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=result.get("error", "Registration failed."),
        )

    return {"message": f"Friend '{friend_name}' registered.", "friend_id": result["friend_id"]}


@router.get("/")
async def list_friends_endpoint(user_id: int):
    """List all registered friends for a user (returns id + name only)."""
    return {"friends": list_friends(user_id)}


@router.delete("/{friend_id}")
async def delete_friend_endpoint(friend_id: int, user_id: int):
    """Remove a registered friend."""
    deleted = remove_friend(friend_id, user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Friend not found or does not belong to this user.",
        )
    return {"message": "Friend removed successfully."}
