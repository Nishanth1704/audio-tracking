import json
import math
import os
import uuid
from datetime import date, timedelta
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

    if len(password) < 4:
        flash("Password must be at least 4 characters.", "error")
        return redirect(url_for("register_page"))

    pw_hash = generate_password_hash(password)
    try:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO users (name, mobile, email, address, username, password_hash)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (name, mobile, email, address, username, pw_hash),
                )
        finally:
            conn.close()
    except IntegrityError:
        flash("An account with that email or username already exists.", "error")
        return redirect(url_for("register_page"))
    except MySQLError as err:
        flash(f"Database error: {err}", "error")
        return redirect(url_for("register_page"))

    flash("Account created successfully! Please log in.", "success")
    return redirect(url_for("login_page"))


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

    app.run(host="127.0.0.1", port=5000, debug=True)
