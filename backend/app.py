import json
import math
import os
import uuid
from datetime import date, datetime, timedelta
from functools import wraps

import numpy as np
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from pymysql.err import IntegrityError, MySQLError
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from audio_utils import (
    allowed_file,
    extract_mfcc,
    get_audio_duration,
    save_mfcc_plot,
)
from config import Config
from db import get_conn, init_db
from otp_utils import generate_otp, send_otp_email

app = Flask(
    __name__,
    template_folder=Config.TEMPLATE_FOLDER,
    static_folder=Config.STATIC_FOLDER,
)
app.config.from_object(Config)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["MFCC_FOLDER"], exist_ok=True)

_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(Config.MODEL_PATH):
            raise FileNotFoundError(
                "Trained model not found. Add WAV/MP3 files to dataset/real and dataset/fake, then run 'python train_model.py'."
            )
        from tensorflow.keras.models import load_model

        _model = load_model(Config.MODEL_PATH)
    return _model


def load_model_metrics():
    metrics_path = os.path.join(Config.REPORTS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login_page"))
        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("is_admin"):
            flash("Admin login required.", "warning")
            return redirect(url_for("adminlogin"))
        return view(*args, **kwargs)

    return wrapped


def format_duration(sec):
    total = int(round(float(sec or 0)))
    mins, rem = divmod(total, 60)
    return f"{mins}:{rem:02d}"


app.jinja_env.filters["fmt_duration"] = format_duration


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


# Auth (Login + Register tabs in one split-screen card)
@app.route("/login", methods=["GET"])
@app.route("/userlogin", methods=["GET"])
def login_page():
    return render_template("auth.html", active_tab="login")


@app.route("/register", methods=["GET"])
@app.route("/newuser", methods=["GET"])
def register_page():
    return render_template("auth.html", active_tab="register")


def _issue_otp(email, name):
    """Store a fresh hashed OTP in MySQL and send it via email (or console in dev)."""
    otp_code = generate_otp()
    otp_hash = generate_password_hash(otp_code)
    now = datetime.now()
    expires_at = now + timedelta(minutes=Config.OTP_EXPIRY_MINUTES)

    sent, err = send_otp_email(email, name, otp_code)
    if err:
        return False, False, err

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO otp_verifications (email, otp_hash, expires_at, attempts, last_sent_at)
                VALUES (%s, %s, %s, 0, %s)
                ON DUPLICATE KEY UPDATE
                    otp_hash = VALUES(otp_hash),
                    expires_at = VALUES(expires_at),
                    attempts = 0,
                    last_sent_at = VALUES(last_sent_at)
                """,
                (email, otp_hash, expires_at, now),
            )
    finally:
        conn.close()

    return True, sent, None


@app.route("/register", methods=["POST"])
@app.route("/NEWUSER", methods=["POST"])
@app.route("/newuser", methods=["POST"])
def handle_register():
    name = request.form.get("name", "").strip()
    mobile = request.form.get("mobile", "").strip()
    email = request.form.get("email", "").strip().lower()
    address = request.form.get("address", "").strip() or "-"
    username = request.form.get("username", "").strip() or email.split("@")[0]
    password = request.form.get("password", "")

    if not all([name, email, password]):
        flash("Please fill in your name, email, and password.", "error")
        return redirect(url_for("register_page"))

    if "@" not in email or "." not in email.split("@")[-1]:
        flash("Please enter a valid email address.", "error")
        return redirect(url_for("register_page"))

    if len(password) < 4:
        flash("Password must be at least 4 characters.", "error")
        return redirect(url_for("register_page"))

    # Make sure email/username aren't already taken before sending OTP
    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM users WHERE email = %s OR username = %s LIMIT 1",
                    (email, username),
                )
                if cur.fetchone():
                    flash("An account with that email or username already exists.", "error")
                    return redirect(url_for("register_page"))
        finally:
            conn.close()
    except MySQLError as err:
        flash(f"Database error: {err}", "error")
        return redirect(url_for("register_page"))

    pw_hash = generate_password_hash(password)
    try:
        ok, sent_via_email, err = _issue_otp(email, name)
    except MySQLError as db_err:
        flash(f"Database error: {db_err}", "error")
        return redirect(url_for("register_page"))

    if not ok:
        flash(f"Could not send OTP email: {err}", "error")
        return redirect(url_for("register_page"))

    session["pending_reg"] = {
        "name": name,
        "mobile": mobile,
        "email": email,
        "address": address,
        "username": username,
        "password_hash": pw_hash,
    }

    if sent_via_email:
        flash(f"A 6-digit OTP has been sent to {email}.", "success")
    else:
        flash("Dev mode: check your Flask terminal for the 6-digit OTP.", "warning")

    return redirect(url_for("verify_otp_page"))


@app.route("/verify-otp", methods=["GET"])
def verify_otp_page():
    pending = session.get("pending_reg")
    if not pending:
        flash("Please complete the registration form first.", "warning")
        return redirect(url_for("register_page"))
    return render_template(
        "verify_otp.html",
        email=pending["email"],
        expiry_minutes=Config.OTP_EXPIRY_MINUTES,
        cooldown_sec=Config.OTP_RESEND_COOLDOWN_SEC,
    )


@app.route("/verify-otp", methods=["POST"])
def handle_verify_otp():
    pending = session.get("pending_reg")
    if not pending:
        flash("Registration session expired. Please register again.", "warning")
        return redirect(url_for("register_page"))

    entered = request.form.get("otp", "").strip()
    if len(entered) != 6 or not entered.isdigit():
        flash("Please enter the 6-digit numeric OTP.", "error")
        return redirect(url_for("verify_otp_page"))

    email = pending["email"]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM otp_verifications WHERE email = %s", (email,))
            row = cur.fetchone()

            if not row:
                flash("No OTP found for this email. Please resend OTP.", "error")
                return redirect(url_for("verify_otp_page"))

            if datetime.now() > row["expires_at"]:
                flash("OTP has expired. Click Resend OTP to get a new code.", "error")
                return redirect(url_for("verify_otp_page"))

            if row["attempts"] >= Config.OTP_MAX_ATTEMPTS:
                flash("Too many wrong attempts. Click Resend OTP to get a new code.", "error")
                return redirect(url_for("verify_otp_page"))

            if not check_password_hash(row["otp_hash"], entered):
                cur.execute(
                    "UPDATE otp_verifications SET attempts = attempts + 1 WHERE email = %s",
                    (email,),
                )
                remaining = Config.OTP_MAX_ATTEMPTS - (row["attempts"] + 1)
                flash(f"Invalid OTP. {remaining} attempt(s) left.", "error")
                return redirect(url_for("verify_otp_page"))

            # OTP verified — create the user account and clear the OTP record
            try:
                cur.execute(
                    """
                    INSERT INTO users (name, mobile, email, address, username, password_hash)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        pending["name"],
                        pending["mobile"],
                        pending["email"],
                        pending["address"],
                        pending["username"],
                        pending["password_hash"],
                    ),
                )
            except IntegrityError:
                cur.execute("DELETE FROM otp_verifications WHERE email = %s", (email,))
                session.pop("pending_reg", None)
                flash("An account with that email or username already exists.", "error")
                return redirect(url_for("register_page"))

            cur.execute("DELETE FROM otp_verifications WHERE email = %s", (email,))
    except MySQLError as err:
        flash(f"Database error: {err}", "error")
        return redirect(url_for("verify_otp_page"))
    finally:
        conn.close()

    session.pop("pending_reg", None)
    flash("Email verified! Your account has been created. Please log in.", "success")
    return redirect(url_for("login_page"))


@app.route("/resend-otp", methods=["POST"])
def resend_otp():
    pending = session.get("pending_reg")
    if not pending:
        flash("Please complete the registration form first.", "warning")
        return redirect(url_for("register_page"))

    email = pending["email"]
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT last_sent_at FROM otp_verifications WHERE email = %s",
                (email,),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row:
        elapsed = (datetime.now() - row["last_sent_at"]).total_seconds()
        wait = int(Config.OTP_RESEND_COOLDOWN_SEC - elapsed)
        if wait > 0:
            flash(f"Please wait {wait} seconds before requesting a new OTP.", "warning")
            return redirect(url_for("verify_otp_page"))

    ok, sent_via_email, err = _issue_otp(email, pending["name"])
    if not ok:
        flash(f"Could not resend OTP: {err}", "error")
    elif sent_via_email:
        flash(f"A new OTP has been sent to {email}.", "success")
    else:
        flash("Dev mode: a new 6-digit OTP was printed in your Flask terminal.", "warning")

    return redirect(url_for("verify_otp_page"))


@app.route("/login", methods=["POST"])
@app.route("/USERLOGIN", methods=["POST"])
@app.route("/userlogin", methods=["POST"])
def handle_login():
    identifier = request.form.get("identifier", "").strip() or request.form.get("username", "").strip()
    password = request.form.get("password", "")
    remember = bool(request.form.get("remember"))

    if not identifier or not password:
        flash("Please enter your email/username and password.", "error")
        return redirect(url_for("login_page"))

    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM users WHERE email = %s OR username = %s LIMIT 1",
                    (identifier.lower(), identifier),
                )
                user = cur.fetchone()
        finally:
            conn.close()
    except MySQLError as err:
        flash(f"Database connection failed: {err}", "error")
        return redirect(url_for("login_page"))

    if not user or not check_password_hash(user["password_hash"], password):
        flash("Invalid email/username or password.", "error")
        return redirect(url_for("login_page"))

    session.clear()
    session.permanent = remember
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["display_name"] = user["name"]
    return redirect(url_for("dashboard"))


# Dashboard (KPI cards + 7-day Detection Overview chart + Quick Actions)
@app.route("/dashboard")
@app.route("/userhome")
@login_required
def dashboard():
    user_id = session["user_id"]
    today = date.today()
    days = [today - timedelta(days=i) for i in range(6, -1, -1)]
    day_labels = [d.strftime("%a") for d in days]
    day_keys = [d.isoformat() for d in days]
    real_series = {k: 0 for k in day_keys}
    fake_series = {k: 0 for k in day_keys}

    total_audios = 0
    real_count = 0
    fake_count = 0

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN label = 'Real' THEN 1 ELSE 0 END) AS real_c,
                       SUM(CASE WHEN label = 'Fake' THEN 1 ELSE 0 END) AS fake_c
                FROM predictions
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            total_audios = int(row["total"] or 0)
            real_count = int(row["real_c"] or 0)
            fake_count = int(row["fake_c"] or 0)

            cur.execute(
                """
                SELECT DATE(created_at) AS d, label, COUNT(*) AS cnt
                FROM predictions
                WHERE user_id = %s AND created_at >= %s
                GROUP BY DATE(created_at), label
                """,
                (user_id, days[0].isoformat()),
            )
            for item in cur.fetchall():
                key = item["d"].isoformat()
                if key in real_series:
                    if item["label"] == "Real":
                        real_series[key] = int(item["cnt"])
                    else:
                        fake_series[key] = int(item["cnt"])
    finally:
        conn.close()

    metrics = load_model_metrics()
    accuracy_display = f"{metrics['accuracy'] * 100:.1f}%" if metrics else "N/A"

    chart_data = {
        "labels": day_labels,
        "real": [real_series[k] for k in day_keys],
        "fake": [fake_series[k] for k in day_keys],
    }

    return render_template(
        "dashboard.html",
        stats={
            "total": total_audios,
            "real": real_count,
            "fake": fake_count,
            "accuracy": accuracy_display,
        },
        chart_data=chart_data,
        model_ready=os.path.exists(Config.MODEL_PATH),
    )


# Upload Audio File (drag & drop + browse)
@app.route("/upload", methods=["GET"])
@app.route("/Sound", methods=["GET"])
@login_required
def upload_page():
    return render_template(
        "upload.html",
        model_ready=os.path.exists(Config.MODEL_PATH),
    )


@app.route("/analyze", methods=["POST"])
@app.route("/testsound", methods=["POST"])
@login_required
def analyze_audio():
    file = request.files.get("audio_file")
    if not file or file.filename == "":
        flash("Please choose an audio file to upload.", "error")
        return redirect(url_for("upload_page"))

    if not allowed_file(file.filename):
        flash("Supported formats: MP3, WAV, M4A, OGG, FLAC.", "error")
        return redirect(url_for("upload_page"))

    token = uuid.uuid4().hex[:10]
    original_name = secure_filename(file.filename)
    stored_name = f"{token}_{original_name}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], stored_name)
    file.save(save_path)

    mfcc_name = f"mfcc_{token}.png"
    mfcc_path = os.path.join(app.config["MFCC_FOLDER"], mfcc_name)

    try:
        duration_sec = get_audio_duration(save_path)
        model = get_model()
        features = extract_mfcc(save_path)
        batch = np.expand_dims(features, axis=0)
        fake_prob = float(model.predict(batch, verbose=0)[0][0])
        mfcc_saved = save_mfcc_plot(save_path, mfcc_path) is not None
    except FileNotFoundError as err:
        if os.path.exists(save_path):
            os.remove(save_path)
        flash(str(err), "error")
        return redirect(url_for("upload_page"))
    except Exception as err:
        if os.path.exists(save_path):
            os.remove(save_path)
        flash(f"Could not analyze audio file: {err}", "error")
        return redirect(url_for("upload_page"))

    if fake_prob >= 0.5:
        label = "Fake"
        confidence = round(fake_prob * 100, 1)
    else:
        label = "Real"
        confidence = round((1.0 - fake_prob) * 100, 1)

    pred_id = None
    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO predictions
                        (user_id, username, original_filename, stored_filename,
                         mfcc_filename, duration_sec, label, confidence, fake_probability)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        session["user_id"],
                        session["username"],
                        original_name,
                        stored_name,
                        mfcc_name if mfcc_saved else None,
                        duration_sec,
                        label,
                        confidence,
                        round(fake_prob, 4),
                    ),
                )
                pred_id = cur.lastrowid
        finally:
            conn.close()
    except MySQLError:
        pass

    record = {
        "id": pred_id,
        "original_filename": original_name,
        "stored_filename": stored_name,
        "mfcc_filename": mfcc_name if mfcc_saved else None,
        "duration_sec": duration_sec,
        "label": label,
        "confidence": confidence,
    }
    return render_template("analysis.html", record=record)


@app.route("/result/<int:pred_id>")
@login_required
def result_page(pred_id):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            if session.get("is_admin"):
                cur.execute("SELECT * FROM predictions WHERE id = %s", (pred_id,))
            else:
                cur.execute(
                    "SELECT * FROM predictions WHERE id = %s AND user_id = %s",
                    (pred_id, session["user_id"]),
                )
            record = cur.fetchone()
    finally:
        conn.close()

    if not record:
        flash("Prediction record not found.", "error")
        return redirect(url_for("history_page"))

    return render_template("result.html", record=record)


@app.route("/history")
@login_required
def history_page():
    per_page = 8
    page = max(request.args.get("page", 1, type=int), 1)
    offset = (page - 1) * per_page

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS total FROM predictions WHERE user_id = %s",
                (session["user_id"],),
            )
            total = int(cur.fetchone()["total"] or 0)

            cur.execute(
                """
                SELECT id, original_filename, label, confidence, duration_sec, created_at
                FROM predictions
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                (session["user_id"], per_page, offset),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    total_pages = max(math.ceil(total / per_page), 1)
    if page > total_pages:
        page = total_pages

    return render_template(
        "history.html",
        rows=rows,
        page=page,
        total_pages=total_pages,
        start_index=offset,
    )


# Admin Login & Panel
@app.route("/adminlogin", methods=["GET"])
def adminlogin():
    return render_template("adminlogin.html")


@app.route("/ADMINLOGIN", methods=["POST"])
@app.route("/adminlogin", methods=["POST"])
def handle_admin_login():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    if not username or not password:
        flash("Please enter admin credentials.", "error")
        return redirect(url_for("adminlogin"))

    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM admins WHERE username = %s", (username,))
                admin = cur.fetchone()
        finally:
            conn.close()
    except MySQLError as err:
        flash(f"Database connection failed: {err}", "error")
        return redirect(url_for("adminlogin"))

    if not admin or not check_password_hash(admin["password_hash"], password):
        flash("Invalid admin username or password.", "error")
        return redirect(url_for("adminlogin"))

    session.clear()
    session["is_admin"] = True
    session["admin_username"] = admin["username"]
    session["display_name"] = admin["username"]
    return redirect(url_for("adminhome"))


@app.route("/adminhome")
@admin_required
def adminhome():
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, name, mobile, email, username, created_at "
                "FROM users ORDER BY created_at DESC"
            )
            users = cur.fetchall()

            cur.execute(
                "SELECT id, username, original_filename, label, confidence, created_at "
                "FROM predictions ORDER BY created_at DESC LIMIT 100"
            )
            logs = cur.fetchall()

            cur.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN label = 'Fake' THEN 1 ELSE 0 END) AS fake_c "
                "FROM predictions"
            )
            counts = cur.fetchone()
    finally:
        conn.close()

    total_preds = int(counts["total"] or 0)
    fake_count = int(counts["fake_c"] or 0)
    real_count = total_preds - fake_count

    return render_template(
        "adminhome.html",
        users=users,
        logs=logs,
        stats={
            "users": len(users),
            "predictions": total_preds,
            "real": real_count,
            "fake": fake_count,
        },
        metrics=load_model_metrics(),
    )


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.errorhandler(413)
def file_too_large(_):
    flash("Uploaded file is too large (max 10 MB).", "error")
    return redirect(url_for("upload_page"))


if __name__ == "__main__":
    try:
        init_db()
        print("Database ready.")
    except MySQLError as err:
        print(f"[warning] Could not initialize MySQL yet: {err}")
        print("Start MySQL Server / XAMPP and check credentials in config.py.")

    if Config.SMTP_USER and Config.SMTP_PASSWORD:
        print(f"Email OTP ready (sender: {Config.SMTP_USER})")
    else:
        print("[info] Email OTP in Dev mode (set SMTP_USER & SMTP_PASSWORD in backend/.env).")

    app.run(host="127.0.0.1", port=5000, debug=True)
