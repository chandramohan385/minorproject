# Backup & Restore Guide — Urban Change Detection (`minorproject`)

Last updated: 2026-12-22

This file records **where every part of the project lives** after cleaning ~16.5+ GB of unnecessary files from this computer, and **exactly how to restore everything** later.

---

## 1. Where Everything Is Stored

| What | Where it lives | Size | Notes |
| --- | --- | ---: | --- |
| **Source code, docs, webapp, scripts** | GitHub: https://github.com/chandramohan385/minorproject | Small (MBs) | `train.py`, `evaluate.py`, `predict.py`, `config.py`, `download_dataset.py`, `download_levir_hf.py`, `models/`, `utils/`, `notebooks/`, `webapp/`, `results/`, `runs/`, `requirements.txt`, `README.md`, `DOCUMENTATION.md`, `.gitignore`, this file |
| **Trained best model** (`best_model.pth`) | **Google Drive** (upload manually — see Section 2) | **275 MB** | Needed for `predict.py`, `evaluate.py`, and the Flask webapp. Too large for normal GitHub push (limit is 100 MB/file). |
| **API secret** (`GEMINI_API_KEY`) | Local `.env` (kept on PC, ignored by Git) | < 1 KB | **Never push to GitHub.** If you delete the folder later, save your key in a password manager or recreate it in Google AI Studio. |
| **Dataset** (`LEVIR-CD`) | **Re-downloadable** (deleted locally to save space) | 3.40 GB | Restore anytime with `download_dataset.py` or `download_levir_hf.py`. |
| **Python virtual environment** (`venv/`) | **Recreatable** (deleted locally to save space) | 5.17 GB | Restore anytime with `python -m venv venv` + `pip install -r requirements.txt`. |
| **Old epoch checkpoints** (`epoch_005.pth`–`epoch_100.pth`, `latest.pth`) | Deleted locally | 5.64 GB | Intermediate training snapshots; not needed to run inference or the webapp. |
| **Webapp uploads/outputs & logs** (`webapp/static/uploads/`, `webapp/static/results/`, `webapp/error_log.txt`) | Deleted locally | 169 MB | Temporary images generated when testing the webapp. |
| **Loose Git bloat** (`.git/objects/`) | Pruned locally | 2.39 GB | Unreachable objects from an earlier interrupted `git add` of large files. |

> **Note about the outer folder (`Minor Project/`):**
> The parent folder has a **separate** Git repository (`https://github.com/chandramohan385/OnlineCalculator.git`) containing `index.html`, `minorproject.css`, and `minorproject.js`. Do not mix the two repos.

---

## 2. What to Upload to Google Drive

Before deleting `Mini Project/` from your computer, upload this single folder to Google Drive (create a folder like `MinorProject_Backup` on Drive):

- **`Mini Project/checkpoints/`** (contains only **`best_model.pth`**, ~275 MB)

*(Optional — only if you want an offline copy of your API key in a private Drive folder: copy `.env` separately. Do NOT share it publicly.)*

You do **not** need to upload `venv/`, `data/`, `.git/`, or the rest of the code to Drive — GitHub already has the code, and `venv/` + `data/` are easily recreated.

---

## 3. How to Restore Everything Later

### Step 1: Clone the code from GitHub
```powershell
git clone https://github.com/chandramohan385/minorproject.git "Mini Project"
cd "Mini Project"
```

### Step 2: Recreate the Python virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Restore the trained model (to run the webapp or predictions)
1. Download `best_model.pth` from your Google Drive backup.
2. Place it at:
   ```
   Mini Project\checkpoints\best_model.pth
   ```

### Step 4: Restore `.env` (for Gemini features in the webapp)
Create a file named `.env` inside `Mini Project\` with:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### Step 5: Re-download the dataset (only needed if retraining or evaluating)
```powershell
python download_dataset.py
# or via Hugging Face:
python download_levir_hf.py
```
Dataset extracts into `data/LEVIR-CD/`.

### Step 6: Run the project
```powershell
# Web interface
cd webapp
python app.py
# Open http://localhost:5000

# Single prediction
python predict.py --img_a path/to/before.png --img_b path/to/after.png --overlay

# Evaluation
python evaluate.py --checkpoint checkpoints/best_model.pth --save_all
```

