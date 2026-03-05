"""
Data Access Object for the `friends` table.

Schema (MySQL):
    CREATE TABLE IF NOT EXISTS friends (
        id          INT AUTO_INCREMENT PRIMARY KEY,
        user_id     INT          NOT NULL,
        name        VARCHAR(128) NOT NULL,
        embedding   LONGTEXT     NOT NULL,   -- JSON array of 512 floats
        created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
"""

from __future__ import annotations

import json
import logging
from typing import Any

import mysql.connector
from mysql.connector import errorcode
import numpy as np

logger = logging.getLogger(__name__)


class FriendDAO:
    def __init__(self, host: str, user: str, password: str, database: str):
        self.host = host
        self.user = user
        self.password = password
        self.database = database
        self.cnx = None

    # ── connection ───────────────────────────────────────────────────────────

    def connect(self):
        try:
            self.cnx = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database,
            )
            self._ensure_table()
        except mysql.connector.Error as err:
            if err.errno == errorcode.ER_ACCESS_DENIED_ERROR:
                logger.error("DB access denied (bad credentials)")
            elif err.errno == errorcode.ER_BAD_DB_ERROR:
                logger.error("Database does not exist")
            else:
                logger.error("DB error: %s", err)

    def disconnect(self):
        if self.cnx and self.cnx.is_connected():
            self.cnx.close()

    # ── schema bootstrap ─────────────────────────────────────────────────────

    def _ensure_table(self):
        """Create the friends table if it doesn't already exist."""
        cursor = self.cnx.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS friends (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                user_id     INT          NOT NULL,
                name        VARCHAR(128) NOT NULL,
                embedding   LONGTEXT     NOT NULL,
                created_at  DATETIME     DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.cnx.commit()
        cursor.close()

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def add_friend(self, user_id: int, name: str, embedding: np.ndarray) -> int:
        """
        Insert a new friend embedding row.

        Args:
            user_id:   The app user who owns this friend entry.
            name:      Human-readable name of the friend.
            embedding: 512-d numpy array (unit-normalised).

        Returns:
            The newly inserted row id.
        """
        cursor = self.cnx.cursor()
        emb_json = json.dumps(embedding.tolist())
        cursor.execute(
            "INSERT INTO friends (user_id, name, embedding) VALUES (%s, %s, %s)",
            (user_id, name, emb_json),
        )
        self.cnx.commit()
        row_id = cursor.lastrowid
        cursor.close()
        return row_id

    def get_friends_for_user(self, user_id: int) -> list[dict[str, Any]]:
        """
        Fetch all friend embeddings for a given user.

        Returns:
            list of { "id": int, "name": str, "embedding": np.ndarray }
        """
        cursor = self.cnx.cursor()
        cursor.execute(
            "SELECT id, name, embedding FROM friends WHERE user_id = %s",
            (user_id,),
        )
        rows = cursor.fetchall()
        cursor.close()

        results = []
        for row in rows:
            fid, name, emb_json = row
            emb = np.array(json.loads(emb_json), dtype=np.float32)
            results.append({"id": fid, "name": name, "embedding": emb})
        return results

    def delete_friend(self, friend_id: int, user_id: int) -> bool:
        """Delete a friend record (scoped to user_id for safety)."""
        cursor = self.cnx.cursor()
        cursor.execute(
            "DELETE FROM friends WHERE id = %s AND user_id = %s",
            (friend_id, user_id),
        )
        self.cnx.commit()
        affected = cursor.rowcount
        cursor.close()
        return affected > 0

    def get_all_friends(self) -> list[dict[str, Any]]:
        """Fetch every friend embedding (used by /predict which is user-agnostic for now)."""
        cursor = self.cnx.cursor()
        cursor.execute("SELECT id, name, embedding FROM friends")
        rows = cursor.fetchall()
        cursor.close()

        results = []
        for row in rows:
            fid, name, emb_json = row
            emb = np.array(json.loads(emb_json), dtype=np.float32)
            results.append({"id": fid, "name": name, "embedding": emb})
        return results
