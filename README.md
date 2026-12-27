# SpamGuard AI — SMS & Text Spam Classifier

A full-stack machine learning web application that classifies SMS, WhatsApp, and email messages as **Spam** or **Ham** (safe) using four scikit-learn classifiers, a **FastAPI** backend, and a minimalist single-page frontend.

## Features
- **Multi-Model Pipeline (`backend/train.py`)**: Trains and compares **Support Vector Classifier (Calibrated LinearSVC)**, **Complement Naive Bayes**, **Multinomial Naive Bayes**, and **Random Forest Classifier**.
- **Text Preprocessing & Explainability (`backend/text_utils.py`)**: Normalizes URLs (`urltoken`), currency amounts (`moneytoken`), and phone numbers (`phonetoken`), removes English stop-words, builds bigram TF-IDF features, and flags structural phishing cues (urgency, OTP/CNIC lures, links, excessive caps).
- **FastAPI REST Backend (`backend/main.py`)**: Provides `/api/health`, `/api/models`, `/api/predict`, `/api/predict/batch`, and `/api/retrain` endpoints with Pydantic validation and Swagger docs at `/docs`.
- **Interactive Frontend (`frontend/index.html`)**: Zero-dependency responsive UI with Scanner, Batch Scan, Model Comparison Dashboard, Scan History (`localStorage`), Dark/Light theme, and automatic offline preview fallback.
- **Docker Support (`Dockerfile`)**: Containerized setup that pre-trains the starter models during image build.

## Project Structure
```text
SpamGuard-AI/
├── backend/
│   ├── __init__.py
│   ├── dataset.py
│   ├── main.py
│   ├── text_utils.py
│   └── train.py
├── frontend/
│   └── index.html
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## Quick Start (Local)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
python -m backend.train
uvicorn backend.main:app --reload
```
Open `http://127.0.0.1:8000` in your browser (API docs: `http://127.0.0.1:8000/docs`).

## Retrain With a Kaggle CSV
```bash
python -m backend.train --data path/to/spam.csv --test-size 0.2
```
Supports CSV files with `(Message, Category)`, `(v1, v2)`, or `(text, label)` columns.

## Run With Docker
```bash
docker build -t spamguard-ai .
docker run -p 8000:8000 spamguard-ai
```
