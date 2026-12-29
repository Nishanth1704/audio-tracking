# SpeakSafe — Voice Security & Deepfake Audio Detection

Full-stack dark cybersecurity web app built with **HTML/CSS/JS** (frontend), **Python Flask + MFCC + CNN + MySQL** (backend).

## Folder Structure

```
audio tracking/
├── frontend/                  # Ella frontend files-um inga irukkum
│   ├── templates/             # All HTML pages
│   │   ├── base.html
│   │   ├── index.html         # Landing page
│   │   ├── auth.html          # Login & Register split screen
│   │   ├── dashboard.html     # KPI cards + chart + quick actions
│   │   ├── upload.html        # Drag & drop audio upload
│   │   ├── analysis.html      # Audio player + MFCC spectrogram + spinner
│   │   ├── result.html        # Verdict + confidence gauge
│   │   ├── history.html       # Paginated analysis history
│   │   ├── about.html         # Project details
│   │   ├── adminlogin.html    # Admin login
│   │   └── adminhome.html     # Admin dashboard
│   └── static/
│       ├── css/style.css      # Dark cybersecurity stylesheet
│       ├── js/main.js         # Dropdown, tabs, drag-drop, line chart
│       ├── images/            # Hero & login panel artwork
│       └── uploads/           # Uploaded audio files + MFCC plots
│
├── backend/                   # Ella backend & ML files-um inga irukkum
│   ├── app.py                 # Flask server & routes
│   ├── config.py              # DB, paths, upload & MFCC settings
│   ├── db.py                  # MySQL connection & auto-table setup
│   ├── schema.sql             # Optional SQL file for phpMyAdmin
│   ├── audio_utils.py         # Audio preprocessing + MFCC extraction + heatmap
│   ├── train_model.py         # CNN model training script
│   ├── evaluate_model.py      # Accuracy, precision, recall, F1, confusion matrix
│   ├── requirements.txt       # Python packages
│   ├── dataset/
│   │   ├── real/              # Put real human WAV/MP3 files here
│   │   └── fake/              # Put cloned/deepfake WAV/MP3 files here
│   └── model/                 # Saved CNN model & evaluation reports
│
└── README.md
```

## Setup Guide (Windows)

### 1. Open terminal inside `backend/`

```powershell
cd "d:\audio tracking\backend"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start MySQL (XAMPP or MySQL Server)
- Start **MySQL** in XAMPP Control Panel (or Windows MySQL service).
- Default settings in `backend/config.py`: `127.0.0.1:3306`, user `root`, empty password, database `speaksafe_db`.
- `app.py` automatically creates the database, tables, and default admin login on startup (you can also import `backend/schema.sql` manually).

### 3. Add Dataset & Train CNN

Copy Kaggle audio clips into:
- `backend/dataset/real/` — genuine human speech
- `backend/dataset/fake/` — AI-cloned / synthetic speech

Run:

```powershell
python train_model.py
```

Optional evaluation:

```powershell
python evaluate_model.py
```

### 4. Run the App

```powershell
python app.py
```

(Or from the root folder: `python backend/app.py`.)

Open `http://127.0.0.1:5000` in your browser.
- **Admin login:** `admin` / `admin123`
- **User login:** Register from `/register` using email & password
