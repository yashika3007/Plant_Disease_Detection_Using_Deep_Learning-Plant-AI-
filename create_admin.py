
import sqlite3
from getpass import getpass
from werkzeug.security import generate_password_hash

conn = sqlite3.connect("plantai.db")

try:
    name = input("Admin name: ").strip()
    email = input("Admin email: ").strip().lower()
    password = getpass("Admin password: ")

    if not name or not email or len(password) < 6:
        raise ValueError(
            "Name and email are required; password must be at least 6 characters."
        )

    existing = conn.execute(
        "SELECT id, role FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    if existing:
        print(f"Email already exists with role: {existing[1]}")
        print("Choose a different email for the admin account.")
    else:
        conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role)
            VALUES (?, ?, ?, 'admin')
            """,
            (name, email, generate_password_hash(password))
        )
        conn.commit()
        print("Admin account created successfully!")

finally:
    conn.close()
