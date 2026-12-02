
from flask import Flask, render_template, request, session
import os
import json
import uuid
import sqlite3
import logging
import numpy as np
import tensorflow as tf
from werkzeug.security import generate_password_hash
from werkzeug.security import check_password_hash
from flask import redirect, url_for
from flask import Flask, render_template, request, session, redirect, url_for, flash


from werkzeug.utils import secure_filename

# =========================
# APP CONFIGURATION
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE = os.path.join(BASE_DIR, "plantai.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "plant_disease_model_mobilenet.keras"
)
CLASS_PATH = os.path.join(
    BASE_DIR, "model", "class_names_mobilenet.json"
)

IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

app = Flask(__name__)

app.secret_key = os.environ.get("FLASK_SECRET_KEY")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Temporary local testing only. Keep disabled in production.
TEST_MODE = os.environ.get("PLANTAI_TEST_MODE") == "1"
TEST_USER_EMAIL = "plantai-test@localhost.invalid"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================
# DATABASE CONNECTION
# =========================

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def add_prediction_date_column():
    conn = get_db_connection()

    try:
        columns = conn.execute(
            "PRAGMA table_info(detection_history)"
        ).fetchall()

        column_names = [column["name"] for column in columns]

        if "created_at" not in column_names:
            conn.execute(
                "ALTER TABLE detection_history "
                "ADD COLUMN created_at DATETIME"
            )
            conn.commit()

    finally:
        conn.close()

# =========================
# TEMPORARY TEST USER
# =========================

def get_test_user_id():
    conn = get_db_connection()

    try:
        user = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (TEST_USER_EMAIL,)
        ).fetchone()

        if user:
            return user["id"]

        conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role)
            VALUES (?, ?, ?, ?)
            """,
            (
                "PlantAI Test User",
                TEST_USER_EMAIL,
                "TEST_ONLY_NO_LOGIN",
                "test"
            )
        )
        conn.commit()

        user = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (TEST_USER_EMAIL,)
        ).fetchone()

        return user["id"]

    finally:
        conn.close()


# =========================
# LOAD TRAINED MODEL
# =========================

print("Loading MobileNetV2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

print("Model loaded successfully!")
print("Number of classes:", len(class_names))


# =========================
# HELPER FUNCTIONS
# =========================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =========================
# HOME PAGE
# =========================

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/login")
def login():
    return render_template("login.html")
@app.route("/about")
def about():
    return render_template("about.html")
@app.route("/user-login", methods=["GET", "POST"])
def user_login():
    if request.method == "GET":
        return render_template("user_login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not email or not password:
        return "Please enter email and password.", 400

    conn = get_db_connection()

    try:
        user = conn.execute(
            """
            SELECT id, name, email, password_hash, role
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()

    finally:
        conn.close()

    if not user or not check_password_hash(
        user["password_hash"], password
    ):
        return "Invalid email or password. Please try again.", 401

    if user["role"] != "user":
        return "This account cannot access user login.", 403

    session.clear()
    session["user_id"] = user["id"]
    session["user_name"] = user["name"]
    session["role"] = user["role"]

    return redirect(url_for("user_dashboard"))
@app.route("/check-session")
def check_session():
    if "user_id" not in session:
        return {"logged_in": False}, 401

    return {"logged_in": True}, 200


@app.route("/user-dashboard")
def user_dashboard():
    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("user_login"))

    conn = get_db_connection()

    try:
        history = conn.execute(
            """
            SELECT id, image_path, predicted_disease, confidence, created_at
            FROM detection_history
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (session["user_id"],)
        ).fetchall()
    finally:
        conn.close()

    total_predictions = len(history)

    healthy_count = sum(
        1 for item in history
        if "healthy" in item["predicted_disease"].lower()
    )

    disease_count = total_predictions - healthy_count

    last_confidence = (
        history[0]["confidence"] if history else None
    )

    return render_template(
        "user_dashboard.html",
        history=history,
        total_predictions=total_predictions,
        healthy_count=healthy_count,
        disease_count=disease_count,
        last_confidence=last_confidence
    )


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")

    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    phone = request.form.get("phone", "").strip()
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")

    if not all([name, email, phone, password, confirm_password]):
        return "Please fill all fields.", 400

    if password != confirm_password:
        return "Passwords do not match. Please try again.", 400

    if len(password) < 6:
        return "Password must contain at least 6 characters.", 400

    conn = get_db_connection()

    try:
        existing_user = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        if existing_user:
            return "This email is already registered.", 409

        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }

        if not {"name", "email", "password_hash", "role"}.issubset(columns):
            return "Users table schema does not match the application.", 500

        user_data = {
            "name": name,
            "email": email,
            "password_hash": generate_password_hash(password),
            "role": "user"
        }
        
        # Save phone only if the existing database has this column.
        if "phone" in columns:
            user_data["phone"] = phone

        fields = list(user_data.keys())
        placeholders = ", ".join(["?"] * len(fields))
        field_names = ", ".join(fields)

        conn.execute(
            f"INSERT INTO users ({field_names}) VALUES ({placeholders})",
            tuple(user_data[field] for field in fields)
        )
        conn.commit()

        return (
            "Account created successfully! "
            '<a href="/user-login">Login here</a>'
        )

    except sqlite3.Error:
        app.logger.exception("Signup database error")
        return "Account could not be created. Check the terminal error.", 500

    finally:
        conn.close()


@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():
    if request.method == "GET":
        return render_template("admin_login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not email or not password:
        flash("Please enter email and password.")
        return redirect(url_for("admin_login"))

    conn = get_db_connection()
    try:
        admin = conn.execute(
            """
            SELECT id, name, email, password_hash, role
            FROM users
            WHERE email = ?
            """,
            (email,)
        ).fetchone()
    finally:
        conn.close()

    if (
        not admin
        or admin["role"] != "admin"
        or not check_password_hash(admin["password_hash"], password)
    ):
        flash("Invalid admin email or password.")
        return redirect(url_for("admin_login"))

    session.clear()
    session["user_id"] = admin["id"]
    session["user_name"] = admin["name"]
    session["role"] = "admin"

    return redirect(url_for("admin_dashboard"))


@app.route("/admin-dashboard")
def admin_dashboard():
    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("admin_login"))

    conn = get_db_connection()

    try:
        # Total registered normal users
        total_users = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'user'"
        ).fetchone()[0]

        # Total predictions saved in history
        total_predictions = conn.execute(
            "SELECT COUNT(*) FROM detection_history"
        ).fetchone()[0]

        # Healthy predictions
        healthy_plants = conn.execute(
            """
            SELECT COUNT(*)
            FROM detection_history
            WHERE LOWER(predicted_disease) LIKE '%healthy%'
            """
        ).fetchone()[0]

        # Latest registered users
        recent_users = conn.execute(
            """
            SELECT name, email
            FROM users
            WHERE role = 'user'
            ORDER BY id DESC
            LIMIT 10
            """
        ).fetchall()

        # Latest predictions with user names
        recent_predictions = conn.execute(
            """
            SELECT
                detection_history.id,
                users.name AS user_name,
                detection_history.predicted_disease,
                detection_history.confidence,
                detection_history.created_at
            FROM detection_history
            LEFT JOIN users
                ON users.id = detection_history.user_id
            ORDER BY detection_history.id DESC
            LIMIT 10
            """
        ).fetchall()

    finally:
        conn.close()

    return render_template(
        "admin_dashboard.html",
        total_users=total_users,
        total_predictions=total_predictions,
        disease_classes=len(class_names),
        healthy_plants=healthy_plants,
        recent_users=recent_users,
        recent_predictions=recent_predictions
    )

# =========================
# ADMIN: MANAGE USERS
# =========================

@app.route("/admin-users")
def admin_users():
    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("admin_login"))

    conn = get_db_connection()
    try:
        users = conn.execute(
            """
            SELECT id, name, email, role
            FROM users
            WHERE role = 'user'
            ORDER BY id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    return render_template("admin_users.html", users=users)


# =========================
# ADMIN: VIEW PREDICTIONS
# =========================

@app.route("/admin-predictions")
def admin_predictions():
    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("admin_login"))

    conn = get_db_connection()
    try:
        predictions = conn.execute(
            """
            SELECT
                detection_history.id,
                users.name AS user_name,
                users.email AS user_email,
                detection_history.predicted_disease,
                detection_history.confidence,
                detection_history.created_at
            FROM detection_history
            LEFT JOIN users
                ON users.id = detection_history.user_id
            ORDER BY detection_history.id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    return render_template(
        "admin_predictions.html",
        predictions=predictions
    )


# =========================
# ADMIN: MANAGE DISEASE CLASSES
# =========================

@app.route("/admin-diseases")
def admin_diseases():
    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("admin_login"))

    diseases = [
        str(name).replace("___", " - ").replace("_", " ")
        for name in class_names
    ]

    return render_template(
        "admin_diseases.html",
        diseases=diseases
    )

@app.route("/admin-settings", methods=["GET", "POST"])
def admin_settings():
    if "user_id" not in session or session.get("role") != "admin":
        return redirect(url_for("admin_login"))

    conn = get_db_connection()

    try:
        admin = conn.execute(
            """
            SELECT id, name, email, password_hash
            FROM users
            WHERE id = ? AND role = 'admin'
            """,
            (session["user_id"],)
        ).fetchone()

        if not admin:
            session.clear()
            flash("Admin account not found. Please log in again.")
            return redirect(url_for("admin_login"))

        if request.method == "POST":
            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")

            if not all([current_password, new_password, confirm_password]):
                flash("Please fill in all password fields.", "error")

            elif not check_password_hash(
                admin["password_hash"], current_password
            ):
                flash("Current password is incorrect.", "error")

            elif len(new_password) < 8:
                flash("New password must be at least 8 characters.", "error")

            elif new_password != confirm_password:
                flash("New passwords do not match.", "error")

            elif current_password == new_password:
                flash("Choose a password different from your current one.", "error")

            else:
                new_hash = generate_password_hash(new_password)

                conn.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (new_hash, admin["id"])
                )
                conn.commit()

                flash("Admin password updated successfully!", "success")
                return redirect(url_for("admin_settings"))

        return render_template(
            "admin_settings.html",
            admin=admin
        )

    except sqlite3.Error:
        conn.rollback()
        app.logger.exception("Admin settings database error")
        flash("Could not update settings. Please try again.", "error")
        return redirect(url_for("admin_settings"))

    finally:
        conn.close()


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("user_login"))
@app.route("/change-password", methods=["GET", "POST"])
def change_password():
    if "user_id" not in session or session.get("role") != "user":
        return redirect(url_for("user_login"))

    if request.method == "GET":
        return render_template("change_password.html")

    current_password = request.form.get("current_password", "")
    new_password = request.form.get("new_password", "")
    confirm_password = request.form.get("confirm_password", "")

    if not current_password or not new_password or not confirm_password:
        flash("Please fill all fields.")
        return redirect(url_for("change_password"))

    if len(new_password) < 6:
        flash("New password must contain at least 6 characters.")
        return redirect(url_for("change_password"))

    if new_password != confirm_password:
        flash("New passwords do not match.")
        return redirect(url_for("change_password"))

    conn = get_db_connection()

    try:
        user = conn.execute(
            "SELECT password_hash FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

        if not user or not check_password_hash(
            user["password_hash"], current_password
        ):
            flash("Current password is incorrect.")
            return redirect(url_for("change_password"))

        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), session["user_id"])
        )
        conn.commit()

        flash("Password changed successfully.")

    except sqlite3.Error:
        conn.rollback()
        app.logger.exception("Change password failed")
        flash("Could not change password. Please try again.")

    finally:
        conn.close()

    return redirect(url_for("change_password"))
@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "GET":
        return render_template("forgot_password.html")

    email = request.form.get("email", "").strip().lower()

    if not email:
        flash("Please enter your registered email.")
        return redirect(url_for("forgot_password"))

    # Password reset logic will be added next.
    flash("Password reset is not configured yet.")
    return redirect(url_for("forgot_password"))
# =========================
# PREDICTION
# =========================

@app.route("/predict", methods=["POST"])
def predict():

    if "leaf_image" not in request.files:
        return "No image selected.", 400

    file = request.files["leaf_image"]

    if not file or file.filename == "":
        return "No image selected.", 400

    if not allowed_file(file.filename):
        return "Invalid file format. Upload JPG, JPEG or PNG.", 400

    filename = secure_filename(file.filename)

    if not filename:
        return "Invalid filename.", 400

    unique_filename = f"{uuid.uuid4().hex}_{filename}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        # Save uploaded image
        file.save(filepath)

        # =========================
        # IMAGE PREPROCESSING
        # =========================

        image = tf.keras.utils.load_img(
            filepath,
            target_size=IMG_SIZE,
            color_mode="rgb"
        )

        image_array = tf.keras.utils.img_to_array(image)
        image_array = np.expand_dims(image_array, axis=0)

        # The trained MobileNetV2 model includes preprocessing.
        predictions = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        disease_name = predicted_class.replace(
            "___", " - "
        ).replace("_", " ")

        # =========================
        # SAVE PREDICTION HISTORY
        # =========================

        user_id = session.get("user_id")

        # Use a dedicated test user only in local test mode.
        if user_id is None and TEST_MODE:
            user_id = get_test_user_id()

        if user_id is not None:
            conn = get_db_connection()

            try:
                # Verify that this user exists.
                user = conn.execute(
                    "SELECT id FROM users WHERE id = ?",
                    (user_id,)
                ).fetchone()

                if user:
                    
                    conn.execute(
                        """
                        INSERT INTO detection_history
                        (user_id, image_path, predicted_disease, confidence)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            user_id,
                            os.path.relpath(filepath, BASE_DIR),
                            disease_name,
                            round(confidence, 2)
                        )
                    )
                    conn.commit()
                else:
                    app.logger.warning(
                        "History not saved: user ID does not exist."
                    )

            finally:
                conn.close()

        # =========================
        # RESULT PAGE
        # =========================

        return render_template(
            "result.html",
            filename=unique_filename,
            disease=disease_name,
            confidence=round(confidence, 2)
        )

    except Exception:
        app.logger.exception("Prediction failed")
        return "Prediction failed. Please check the application logs.", 500


# =========================
# RUN APPLICATION
# =========================

if __name__ == "__main__":
    if not app.secret_key:
        raise RuntimeError(
            "Set the FLASK_SECRET_KEY environment variable first."
        )

    add_prediction_date_column()

    app.run(debug=True)
