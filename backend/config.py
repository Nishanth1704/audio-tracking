import os

BACKEND_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")


def _load_env_file(path):
    """Lightweight .env loader so credentials stay out of Git without extra packages."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file(os.path.join(BACKEND_DIR, ".env"))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "speaksafe-dev-key-change-me")

    # MySQL settings loaded from backend/.env (safe for GitHub sharing)
    DB_HOST = os.environ.get("DB_HOST", "127.0.0.1")
    DB_PORT = int(os.environ.get("DB_PORT", 3306))
    DB_USER = os.environ.get("DB_USER", "root")
    DB_PASSWORD = os.environ.get("DB_PASSWORD", "")
    DB_NAME = os.environ.get("DB_NAME", "speaksafe_db")

    # Email OTP settings (Gmail SMTP + App Password)
    SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))
    SMTP_USER = os.environ.get("SMTP_USER", "")
    SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
    OTP_EXPIRY_MINUTES = 5
    OTP_MAX_ATTEMPTS = 5
    OTP_RESEND_COOLDOWN_SEC = 30

    # Frontend paths (HTML templates + CSS/JS/images/uploads)
    TEMPLATE_FOLDER = os.path.join(FRONTEND_DIR, "templates")
    STATIC_FOLDER = os.path.join(FRONTEND_DIR, "static")
    UPLOAD_FOLDER = os.path.join(STATIC_FOLDER, "uploads")
    MFCC_FOLDER = os.path.join(UPLOAD_FOLDER, "mfcc")

    # Backend ML paths
    MODEL_PATH = os.path.join(BACKEND_DIR, "model", "speaksafe_cnn.keras")
    DATASET_DIR = os.path.join(BACKEND_DIR, "dataset")
    REPORTS_DIR = os.path.join(BACKEND_DIR, "model", "reports")

    # Upload limits
    ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "flac"}
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

    # Audio & MFCC parameters (2 sec clips at 16 kHz, 40 MFCCs)
    SAMPLE_RATE = 16000
    DURATION = 2.0
    N_MFCC = 40
    N_FFT = 512
    HOP_LENGTH = 256
    MAX_FRAMES = 126
