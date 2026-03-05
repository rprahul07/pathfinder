from config import config
from models.user_model import User

from dao.user_dao import UserDAO

dao = UserDAO(
    host=config.get("database", "database.host"),
    user=config.get("database", "database.user"),
    password=config.get("database", "database.password"),
    database=config.get("database", "database.dbname")
)
try:
    dao.connect()
    print("User DB connection successful")
    
    # ── SEED DEFAULT USER ─────────────────────────────────────────────────────
    # Since we are bypassing login, we ensure user_id=1 exists so friend 
    # registration doesn't fail on foreign key constraints.
    cursor = dao.cnx.cursor()
    cursor.execute("SELECT id FROM users WHERE id = 1")
    if not cursor.fetchone():
        print("Seeding default user (id=1)...")
        cursor.execute(
            "INSERT INTO users (id, username, email, hashed_password) VALUES (%s, %s, %s, %s)",
            (1, "pathfinder_user", "user@pathfinder.ai", "default_hash")
        )
        dao.cnx.commit()
    cursor.close()

except Exception as e:
    print("User DB (user) connection error:", e)
