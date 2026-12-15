
# Student Placement Prediction Using Machine Learning

## 🚀 Live Demo

**Live Project:** [Open Placement Compass](https://placement-compass.onrender.com/)

**Hosting Platform:** Render

**Deployment Status:** Successfully Deployed

---

## Project Overview

Placement Compass is a machine learning-based academic project designed to estimate student placement readiness, identify skill gaps and provide personalized recommendations.

The project uses 1,500 synthetic student records and compares six machine learning algorithms. It is an academic demonstration, not a real hiring decision tool.

## Key Features

- Student placement prediction
- Detailed academic and skill assessment
- Placement probability estimation
- Personalized career recommendations
- Interactive analytics dashboard
- Machine learning algorithm comparison
- Downloadable prediction reports
- Local prediction history and CSV export
- Public cloud deployment

## Model Performance

| Parameter | Result |
|---|---|
| Dataset Size | 1,500 synthetic records |
| ML Algorithms | 6 |
| Selected Model | Logistic Regression |
| Test Accuracy | 70.7% |
| Cross-validation AUC | 80.6% |
| Precision | 70.4% |
| Recall | 71.3% |
| F1 Score | 70.9% |
| Test AUC | 77.3% |

## Technologies Used

### Frontend
- HTML5
- CSS3
- JavaScript

### Backend and Machine Learning
- Python
- Scikit-learn
- Pandas
- NumPy
- Joblib
- SQLite (local mode)

### Deployment
- Git
- GitHub
- Render

## Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Naive Bayes

## Run on Windows (VS Code)

Install Python 3.11 or 3.12. Download or clone the repository and open the project folder in VS Code.

Run the following commands:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train_model.py
.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 in your browser.

Click Predict > Load sample > Predict placement.

Press Ctrl+C to stop the local server.

## System Architecture

Browser (HTML/CSS/JavaScript)
→ Python HTTP Server
→ Input Validation
→ Trained Machine Learning Pipeline
→ Placement Prediction
→ Personalized Recommendations

Training uses five-fold cross-validation and held-out test evaluation. Model selection is based on cross-validation ROC-AUC.

## Project Structure

```text
StudentPlacement/
├── dataset/
│   └── students.csv
├── models/
│   ├── model.joblib
│   └── metrics.json
├── static/
│   ├── app.js
│   └── style.css
├── templates/
│   └── index.html
├── tests/
│   └── test_app.py
├── app.py
├── train_model.py
├── run_project.py
├── requirements.txt
├── PROJECT_NOTES.md
├── README.md
└── .gitignore
```

## Dataset and Privacy

The dataset contains 1,500 synthetic student records generated using a fixed random seed. No real student records are included in the training dataset.

Prediction history storage and history CSV export are disabled in the public demo for privacy. These features remain available in local mode.

The model learns simulated relationships and does not guarantee actual employment outcomes. The application is not production-hardened.

## Testing

Run the following command from the project directory:

```powershell
python -m unittest discover -s tests
```

The tests use a temporary database.

## Cloud Deployment

The application is deployed using Render.

Build command:

```bash
pip install -r requirements.txt && python train_model.py
```

Start command:

```bash
python app.py
```

The free hosting instance may take additional time to respond after inactivity.

## Developer

**Suvrat Gupta**

GitHub: https://github.com/suvratgupta

---

Academic demonstration | Machine Learning | Student Placement Prediction
