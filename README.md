# Student Placement Prediction Using Machine Learning
## 🚀 Live Demo

**Live Project:** [Open Placement Compass](https://placement-compass.onrender.com/)

**Hosting Platform:** Render

**Deployment Status:** Successfully Deployed ---

## Project Overview
Placement Compass is a local academic demonstration, not a real hiring tool. Dataset: 1,500 synthetic records generated with a fixed seed; no real student information. Six classifiers, five-fold cross-validation, held-out test evaluation, SQLite prediction history, CSV export and downloadable text reports.

## Run on Windows (VS Code)
Install Python 3.11 or 3.12. Extract the ZIP and open this folder in VS Code. In its terminal:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_model.py
.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:5000 in your browser. Stop with Ctrl+C. Click Predict > Load sample > Predict placement. The included model is already trained; retraining is recommended on your computer to avoid version mismatch.

## Architecture
Browser HTML/CSS/JS → local Python HTTP server → validation → trained scikit-learn pipeline → prediction + rule-based recommendations → SQLite. Training reads dataset/students.csv, tunes six algorithms and writes model.joblib and metrics.json. Only training folds fit preprocessing. Selection uses CV ROC-AUC, not test performance. History stays in history.db locally. Delete history records using the website.

## Dataset
All scores are 0–100 except CGPA (0–10); internships 0–10; projects, certifications, backlogs 0–20. Target placed=1 or 0. Synthetic outcomes are sampled from a logistic function with noise. The model only learns simulated relationships. No claims of real employment accuracy or fairness are justified. For real research, obtain consented, representative data and validate on future cohorts. The built-in server is local-only and not production-hardened. Do not expose it publicly.

## Files
train_model.py: data generation/training; app.py: API and local server; templates/index.html: UI; static: styles and JS; models: model and metrics; tests: backend integration test; PROJECT_NOTES.md: academic write-up and viva notes.

## Tests
Run `python -m unittest discover -s tests` from project root. The tests use a temporary database.
