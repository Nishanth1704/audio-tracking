import secrets
import smtplib
from email.message import EmailMessage

from config import Config


def generate_otp():
    """Cryptographically strong 6-digit numeric OTP."""
    return f"{secrets.randbelow(900000) + 100000:06d}"


def send_otp_email(to_email, name, otp_code):
    """Send a 6-digit OTP email via SMTP (TLS).

    Returns (sent_via_email: bool, error: str | None).
    If SMTP credentials are not configured in backend/.env, prints the OTP to
    the terminal so local testing still works without email setup.
    """
    if not Config.SMTP_USER or not Config.SMTP_PASSWORD:
        print("\n" + "=" * 48)
        print(f"  [SpeakSafe Dev OTP] To: {to_email}")
        print(f"  Your 6-digit OTP code is: {otp_code}")
        print(f"  Valid for {Config.OTP_EXPIRY_MINUTES} minutes.")
        print("=" * 48 + "\n")
        return False, None

    msg = EmailMessage()
    msg["Subject"] = "SpeakSafe - Your Email Verification OTP"
    msg["From"] = f"SpeakSafe Security <{Config.SMTP_USER}>"
    msg["To"] = to_email

    msg.set_content(
        f"Hi {name},\n\n"
        f"Your SpeakSafe verification OTP is: {otp_code}\n\n"
        f"This code expires in {Config.OTP_EXPIRY_MINUTES} minutes. "
        "If you did not request this, please ignore this email.\n\n"
        "- SpeakSafe Team"
    )
    msg.add_alternative(
        f"""
        <div style="font-family:Segoe UI,Arial,sans-serif;max-width:480px;margin:auto;
                    background:#040a18;color:#e8effc;padding:28px;border-radius:12px;
                    border:1px solid #1e3a5f;">
          <h2 style="margin:0 0 8px;color:#ffffff;">SPEAK<span style="color:#29a3ff;">SAFE</span></h2>
          <p style="color:#94a3b8;margin:0 0 18px;">Email Verification Code</p>
          <p>Hi <strong>{name}</strong>,</p>
          <p style="color:#cbd5e1;">Use the OTP below to complete your registration:</p>
          <div style="font-size:32px;font-weight:700;letter-spacing:8px;text-align:center;
                      background:#0b162e;border:1px solid #29a3ff;color:#ffffff;
                      padding:16px;border-radius:8px;margin:20px 0;">
            {otp_code}
          </div>
          <p style="font-size:13px;color:#94a3b8;">
            Valid for <strong>{Config.OTP_EXPIRY_MINUTES} minutes</strong>. Never share this code with anyone.
          </p>
        </div>
        """,
        subtype="html",
    )

    try:
        with smtplib.SMTP(Config.SMTP_HOST, Config.SMTP_PORT, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(Config.SMTP_USER, Config.SMTP_PASSWORD)
            server.send_message(msg)
        return True, None
    except Exception as err:
        return False, str(err)
