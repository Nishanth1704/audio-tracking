import pymysql
from pymysql.cursors import DictCursor
from werkzeug.security import generate_password_hash
from config import Config


def get_conn():
    return pymysql.connect(
        host=Config.DB_HOST,
        port=Config.DB_PORT,
        user=Config.DB_USER,
        password=Config.DB_PASSWORD,
        database=Config.DB_NAME,
        cursorclass=DictCursor,
        autocommit=True,
    )


def _ensure_column(cur, table, column, definition):
    cur.execute(f"SHOW COLUMNS FROM `{table}` LIKE %s", (column,))
    if not cur.fetchone():
        cur.execute(f"ALTER TABLE `{table}` ADD COLUMN `{column}` {definition}")


def init_db():
    """Creates the database, tables, missing columns, and default admin."""
    server_conn = pymysql.connect(
        host=Config.DB_HOST,
        port=Config.DB_PORT,
        user=Config.DB_USER,
        password=Config.DB_PASSWORD,
        autocommit=True,
    )
    try:
        with server_conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{Config.DB_NAME}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
    finally:
        server_conn.close()

    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    name VARCHAR(100) NOT NULL,
                    mobile VARCHAR(20) NOT NULL DEFAULT '',
                    email VARCHAR(120) NOT NULL UNIQUE,
                    address TEXT NOT NULL,
                    username VARCHAR(60) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS admins (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(60) NOT NULL UNIQUE,
                    password_hash VARCHAR(255) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NULL,
                    username VARCHAR(60) NOT NULL,
                    original_filename VARCHAR(255) NOT NULL,
                    stored_filename VARCHAR(255) NOT NULL,
                    mfcc_filename VARCHAR(255) NULL,
                    duration_sec DECIMAL(6, 2) NOT NULL DEFAULT 0.00,
                    label VARCHAR(10) NOT NULL,
                    confidence DECIMAL(5, 2) NOT NULL,
                    fake_probability DECIMAL(5, 4) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT fk_predictions_user
                        FOREIGN KEY (user_id) REFERENCES users(id)
                        ON DELETE SET NULL
                )
                """
            )

            # Safe upgrade if an older predictions table already exists
            _ensure_column(cur, "predictions", "mfcc_filename", "VARCHAR(255) NULL")
            _ensure_column(cur, "predictions", "duration_sec", "DECIMAL(6, 2) NOT NULL DEFAULT 0.00")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS otp_verifications (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    email VARCHAR(120) NOT NULL UNIQUE,
                    otp_hash VARCHAR(255) NOT NULL,
                    expires_at DATETIME NOT NULL,
                    attempts INT NOT NULL DEFAULT 0,
                    last_sent_at DATETIME NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            cur.execute("SELECT COUNT(*) AS total FROM admins")
            if cur.fetchone()["total"] == 0:
                cur.execute(
                    "INSERT INTO admins (username, password_hash) VALUES (%s, %s)",
                    ("admin", generate_password_hash("admin123")),
                )
    finally:
        conn.close()
