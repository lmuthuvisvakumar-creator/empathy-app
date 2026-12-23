"""
app.py — Main Flask backend for EMPATHIX (AI-Powered Inclusive Assistance System).

Beginner-friendly architecture:
- Uses `database/db.py` for all SQLite operations (parameterized queries).
- Uses `ai_modules/` for real MediaPipe HandLandmarker, EfficientDet-Lite0, and gTTS.
- Uses Flask sessions + CSRF token validation + Werkzeug password hashing.
- Sends emergency emails ONLY when explicitly confirmed AND SMTP env vars are set;
  otherwise logs alerts honestly in SQLite without claiming external delivery.
"""

from __future__ import annotations

import hmac
import re
import secrets
import smtplib
from email.message import EmailMessage
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from ai_modules.object_detection import EverydayObjectDetector
from ai_modules.sign_language import (
    GESTURE_VOCABULARY,
    SignLanguageRecognizer,
    decode_data_url,
    decode_image_bytes,
)
from ai_modules.tts_engine import is_gtts_available, synthesize_mp3_bytes
from config import Config
from database.db import (
    get_accessibility_prefs,
    get_connection,
    init_db,
    save_accessibility_prefs,
)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_REGEX = re.compile(r"^\+?[\d\s\-()]{7,20}$")

STATUS_LABELS = {
    "sent_email": "Sent via Email (SMTP)",
    "logged_local": "Logged Locally (SMTP not configured)",
    "failed": "Delivery Failed",
}


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    # Ensure SQLite database and tables exist
    db_path = Path(app.config["DATABASE_PATH"])
    init_db(db_path)

    # Initialize real MediaPipe AI wrappers (models load lazily on first inference)
    sign_recognizer = SignLanguageRecognizer(app.config["HAND_MODEL_PATH"])
    object_detector = EverydayObjectDetector(app.config["OBJECT_MODEL_PATH"])

    # ---------- Database Lifecycle ----------
    def get_db():
        if "db" not in g:
            g.db = get_connection(Path(app.config["DATABASE_PATH"]))
        return g.db

    @app.teardown_appcontext
    def close_db(_exc=None):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    # ---------- Security & CSRF Helpers ----------
    def get_csrf_token() -> str:
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(32)
        return session["csrf_token"]

    def validate_csrf() -> bool:
        expected = session.get("csrf_token", "")
        provided = (
            request.headers.get("X-CSRF-Token")
            or request.form.get("csrf_token")
            or (request.get_json(silent=True) or {}).get("csrf_token")
            or ""
        )
        return bool(expected and provided and hmac.compare_digest(expected, str(provided)))

    def get_current_user():
        user_id = session.get("user_id")
        if not user_id:
            return None
        if "current_user" not in g:
            g.current_user = get_db().execute(
                "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if g.current_user is None:
                session.pop("user_id", None)
        return g.current_user

    def api_login_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if get_current_user() is None:
                return jsonify({"ok": False, "error": "Please log in to continue."}), 401
            return fn(*args, **kwargs)

        return wrapper

    @app.context_processor
    def inject_globals():
        user = get_current_user()
        prefs = (
            get_accessibility_prefs(get_db(), user["id"])
            if user
            else {"text_size": "normal", "contrast_mode": "standard", "motion_mode": "full"}
        )
        return {
            "current_user": user,
            "csrf_token": get_csrf_token(),
            "accessibility_prefs": prefs,
        }

    # ---------- Friendly Error Handlers ----------
    @app.errorhandler(413)
    def too_large(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Image is too large (maximum 8 MB)."}), 413
        flash("Uploaded file is too large (maximum 8 MB).", "error")
        return redirect(request.referrer or url_for("dashboard"))

    @app.errorhandler(404)
    def not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Endpoint not found."}), 404
        flash("The requested page was not found.", "warning")
        return redirect(url_for("welcome"))

    # =====================================================================
    # PAGE ROUTES (All 10 Required Pages)
    # =====================================================================

    @app.route("/")
    def welcome():
        return render_template("welcome.html")

    @app.route("/favicon.ico")
    def favicon():
        return ("", 204)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if get_current_user():
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            if not validate_csrf():
                flash("Security token expired. Please try again.", "error")
                return redirect(url_for("register"))

            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")
            form_data = {"full_name": full_name, "email": email}

            if len(full_name) < 2 or len(full_name) > 80:
                flash("Please enter your full name (2–80 characters).", "error")
                return render_template("register.html", form_data=form_data), 400
            if not EMAIL_REGEX.match(email):
                flash("Please enter a valid email address.", "error")
                return render_template("register.html", form_data=form_data), 400
            if len(password) < 8:
                flash("Password must be at least 8 characters long.", "error")
                return render_template("register.html", form_data=form_data), 400
            if password != confirm:
                flash("Passwords do not match.", "error")
                return render_template("register.html", form_data=form_data), 400

            db = get_db()
            existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                flash("An account with that email already exists. Please log in.", "warning")
                return redirect(url_for("login"))

            password_hash = generate_password_hash(password)
            cur = db.execute(
                "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
                (full_name, email, password_hash),
            )
            user_id = cur.lastrowid
            save_accessibility_prefs(db, user_id, "normal", "standard", "full")

            session["user_id"] = user_id
            session["csrf_token"] = secrets.token_hex(32)
            flash("Welcome to EMPATHIX! Your account has been created.", "success")
            return redirect(url_for("dashboard"))

        return render_template("register.html", form_data=None)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if get_current_user():
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            if not validate_csrf():
                flash("Security token expired. Please try again.", "error")
                return redirect(url_for("login"))

            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            if not email or not password:
                flash("Please enter both your email address and password.", "error")
                return render_template("login.html", email=email), 400

            user = get_db().execute(
                "SELECT id, full_name, email, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()

            if user is None or not check_password_hash(user["password_hash"], password):
                flash("Invalid email or password.", "error")
                return render_template("login.html", email=email), 401

            session["user_id"] = user["id"]
            session["csrf_token"] = secrets.token_hex(32)
            flash(f"Welcome back, {user['full_name'].split(' ')[0]}!", "success")
            return redirect(url_for("dashboard"))

        return render_template("login.html", email="")

    @app.route("/logout", methods=["POST"])
    def logout():
        if not validate_csrf():
            flash("Security check failed. Please try again.", "error")
            return redirect(url_for("dashboard"))
        session.clear()
        flash("You have been logged out safely.", "info")
        return redirect(url_for("welcome"))

    @app.route("/dashboard")
    def dashboard():
        user = get_current_user()
        stats = {"contacts_count": 0, "tts_count": 0}
        if user:
            db = get_db()
            stats["contacts_count"] = db.execute(
                "SELECT COUNT(*) FROM trusted_contacts WHERE user_id = ?",
                (user["id"],),
            ).fetchone()[0]
            stats["tts_count"] = db.execute(
                "SELECT COUNT(*) FROM tts_history WHERE user_id = ?",
                (user["id"],),
            ).fetchone()[0]
        return render_template("dashboard.html", stats=stats)

    @app.route("/sign-language")
    def sign_language():
        return render_template(
            "sign_language.html",
            model_ready=sign_recognizer.is_ready,
            vocabulary=GESTURE_VOCABULARY,
        )

    @app.route("/text-to-speech")
    def text_to_speech():
        user = get_current_user()
        history = []
        if user:
            history = get_db().execute(
                "SELECT id, text, language, created_at FROM tts_history "
                "WHERE user_id = ? ORDER BY id DESC LIMIT 15",
                (user["id"],),
            ).fetchall()
        return render_template(
            "text_to_speech.html",
            gtts_available=is_gtts_available(),
            history=history,
        )

    @app.route("/object-detection")
    def object_detection():
        return render_template(
            "object_detection.html",
            model_ready=object_detector.is_ready,
        )

    @app.route("/emergency")
    def emergency():
        user = get_current_user()
        contacts = []
        logs = []
        if user:
            db = get_db()
            contacts = db.execute(
                "SELECT id, name, relationship, phone, email, is_primary "
                "FROM trusted_contacts WHERE user_id = ? "
                "ORDER BY is_primary DESC, id DESC",
                (user["id"],),
            ).fetchall()
            raw_logs = db.execute(
                "SELECT id, contact_name, contact_phone, contact_email, message, status, status_detail, created_at "
                "FROM emergency_logs WHERE user_id = ? ORDER BY id DESC LIMIT 20",
                (user["id"],),
            ).fetchall()
            logs = [
                {**dict(row), "status_label": STATUS_LABELS.get(row["status"], row["status"])}
                for row in raw_logs
            ]

        smtp_configured = bool(
            app.config["SMTP_HOST"]
            and app.config["SMTP_USER"]
            and app.config["SMTP_PASSWORD"]
        )
        return render_template(
            "emergency.html",
            contacts=contacts,
            logs=logs,
            smtp_configured=smtp_configured,
        )

    @app.route("/accessibility")
    def accessibility():
        return render_template("accessibility.html")

    @app.route("/about")
    def about():
        return render_template("about.html")

    # =====================================================================
    # REST API ROUTES (AI, TTS History, Emergency Help, Accessibility)
    # =====================================================================

    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "ok": True,
                "service": "EMPATHIX",
                "sign_language_model_ready": sign_recognizer.is_ready,
                "object_detection_model_ready": object_detector.is_ready,
                "gtts_available": is_gtts_available(),
            }
        )

    def _extract_frame_from_request():
        """Accept either multipart image upload (`file`) or JSON base64 (`image`)."""
        if "file" in request.files:
            uploaded = request.files["file"]
            return decode_image_bytes(uploaded.read())
        payload = request.get_json(silent=True) or {}
        if payload.get("image"):
            return decode_data_url(str(payload["image"]))
        return None

    @app.route("/api/sign-language/detect", methods=["POST"])
    def api_sign_detect():
        frame = _extract_frame_from_request()
        if frame is None:
            return jsonify({"ok": False, "error": "Please provide a valid image frame."}), 400
        result = sign_recognizer.detect_frame(frame)
        status_code = 200 if result.get("ok") else 503
        return jsonify(result), status_code

    @app.route("/api/object-detection/detect", methods=["POST"])
    def api_object_detect():
        frame = _extract_frame_from_request()
        if frame is None:
            return jsonify({"ok": False, "error": "Please provide a valid image frame."}), 400

        min_conf = 0.40
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            try:
                min_conf = float(payload.get("min_confidence", 0.40))
            except (TypeError, ValueError):
                min_conf = 0.40
        elif request.form.get("min_confidence"):
            try:
                min_conf = float(request.form.get("min_confidence"))
            except (TypeError, ValueError):
                min_conf = 0.40

        result = object_detector.detect_frame(frame, min_confidence=min_conf)
        status_code = 200 if result.get("ok") else 503
        return jsonify(result), status_code

    @app.route("/api/tts/speak", methods=["POST"])
    def api_tts_speak():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        language = str(payload.get("language", "en-IN")).strip()

        if not text:
            return jsonify({"ok": False, "error": "Please enter some text to speak."}), 400
        if len(text) > 1000:
            return jsonify({"ok": False, "error": "Text must be 1000 characters or fewer."}), 400
        if not is_gtts_available():
            return jsonify({"ok": False, "error": "Server gTTS library is not installed."}), 503

        try:
            mp3_bytes = synthesize_mp3_bytes(text, language)
            return Response(
                mp3_bytes,
                mimetype="audio/mpeg",
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            return jsonify(
                {
                    "ok": False,
                    "error": f"Server TTS could not reach speech service ({exc}). Try the browser Play button instead.",
                }
            ), 502

    @app.route("/api/tts/history", methods=["POST"])
    @api_login_required
    def api_tts_save_history():
        if not validate_csrf():
            return jsonify({"ok": False, "error": "Invalid CSRF token."}), 403
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        language = str(payload.get("language", "en-IN")).strip()
        if not text or len(text) > 1000:
            return jsonify({"ok": False, "error": "Text must be 1–1000 characters."}), 400
        if language not in {"en-IN", "en-US", "ta-IN"}:
            language = "en-IN"

        user = get_current_user()
        db = get_db()
        cur = db.execute(
            "INSERT INTO tts_history (user_id, text, language) VALUES (?, ?, ?)",
            (user["id"], text, language),
        )
        db.commit()
        row = db.execute(
            "SELECT id, text, language, created_at FROM tts_history WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return jsonify({"ok": True, "item": dict(row)}), 201

    @app.route("/api/tts/history/<int:item_id>", methods=["DELETE"])
    @api_login_required
    def api_tts_delete_history(item_id: int):
        if not validate_csrf():
            return jsonify({"ok": False, "error": "Invalid CSRF token."}), 403
        user = get_current_user()
        db = get_db()
        cur = db.execute(
            "DELETE FROM tts_history WHERE id = ? AND user_id = ?",
            (item_id, user["id"]),
        )
        db.commit()
        if cur.rowcount == 0:
            return jsonify({"ok": False, "error": "History item not found."}), 404
        return jsonify({"ok": True})

    # ---------- Emergency Contacts & Confirmation Send ----------
    @app.route("/api/emergency/contacts", methods=["POST"])
    @api_login_required
    def api_add_contact():
        if not validate_csrf():
            return jsonify({"ok": False, "error": "Invalid CSRF token."}), 403
        payload = request.get_json(silent=True) or {}
        name = str(payload.get("name", "")).strip()
        relationship = str(payload.get("relationship", "")).strip()
        phone = str(payload.get("phone", "")).strip()
        email = str(payload.get("email", "")).strip().lower()

        if len(name) < 2 or len(name) > 80:
            return jsonify({"ok": False, "error": "Contact name must be 2–80 characters."}), 400
        if not relationship or len(relationship) > 40:
            return jsonify({"ok": False, "error": "Please enter a relationship (up to 40 chars)."}), 400
        if not PHONE_REGEX.match(phone):
            return jsonify({"ok": False, "error": "Please enter a valid phone number."}), 400
        if email and not EMAIL_REGEX.match(email):
            return jsonify({"ok": False, "error": "Please enter a valid email address or leave it blank."}), 400

        user = get_current_user()
        db = get_db()
        count = db.execute(
            "SELECT COUNT(*) FROM trusted_contacts WHERE user_id = ?", (user["id"],)
        ).fetchone()[0]
        is_primary = 1 if count == 0 else 0

        cur = db.execute(
            "INSERT INTO trusted_contacts (user_id, name, relationship, phone, email, is_primary) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (user["id"], name, relationship, phone, email, is_primary),
        )
        db.commit()
        contact = db.execute(
            "SELECT id, name, relationship, phone, email, is_primary FROM trusted_contacts WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return jsonify({"ok": True, "contact": dict(contact)}), 201

    @app.route("/api/emergency/contacts/<int:contact_id>/primary", methods=["PUT"])
    @api_login_required
    def api_set_primary_contact(contact_id: int):
        if not validate_csrf():
            return jsonify({"ok": False, "error": "Invalid CSRF token."}), 403
        user = get_current_user()
        db = get_db()
        exists = db.execute(
            "SELECT id FROM trusted_contacts WHERE id = ? AND user_id = ?",
            (contact_id, user["id"]),
        ).fetchone()
        
