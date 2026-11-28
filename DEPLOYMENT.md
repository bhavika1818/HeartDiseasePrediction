# PulseCheck AI - Production Deployment Guide

## 1. Local Execution (Windows / macOS / Linux)

### Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and export the production pipeline
python train_final.py

# 3. Launch production WSGI server
python wsgi.py
```
Visit `http://localhost:5000` in your web browser.

---

## 2. One-Click Cloud Deployment (Render / Railway)

### Deploying to Render
1. Push this repository to GitHub.
2. In [Render Dashboard](https://dashboard.render.com/), click **New +** $\rightarrow$ **Web Service**.
3. Connect your repository.
4. Configure service settings:
   * **Runtime**: `Python 3`
   * **Build Command**: `pip install -r requirements.txt && python train_final.py`
   * **Start Command**: `gunicorn wsgi:app`
5. Click **Create Web Service**.

### Deploying to Railway
1. In [Railway.app](https://railway.app/), click **New Project** $\rightarrow$ **Deploy from GitHub repo**.
2. Select this repository.
3. Railway automatically detects `requirements.txt` and starts the app with `gunicorn wsgi:app`.

---

## 3. Automated Test Suite
Before deploying, run the full test suite to verify route stability and prediction calibration:
```bash
python test_app.py
```
Expected output:
```
Ran 6 tests in 0.39s
OK
```
