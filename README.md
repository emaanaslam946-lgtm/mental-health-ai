# AI-Powered Mental Health Monitoring and Personalized Recommendation System

## 1. Problem Statement
Mental health conditions such as depression, anxiety, and stress often go undetected
until they become severe, partly due to limited access to professional screening.
This project builds an Artificial Neural Network (ANN) that predicts a person's
mental health **risk level** (Normal / Mild / Moderate / Severe / Extremely Severe)
across three dimensions — Depression, Anxiety, and Stress — from self-reported
questionnaire responses, and pairs each prediction with a **personalized,
rule-based recommendation** (coping strategies, self-care resources, or a
suggestion to seek professional support for high-risk cases).

> **Scope note:** This is a screening-support and educational tool, not a
> diagnostic or clinical decision-making system. Predictions and
> recommendations are not a substitute for professional mental health care.

## 2. Real-World Significance
- Early, low-cost, scalable self-screening can help people recognize when
  their stress/anxiety/depression levels warrant attention, before a crisis point.
- A recommendation layer turns a raw risk score into actionable next steps
  (sleep hygiene, breathing exercises, journaling prompts, or referral
  messaging), which is more useful than a number alone.
- Demonstrates a full MLOps lifecycle (training, tracking, serving,
  containerization, CI/CD, orchestration) applied to a socially meaningful
  problem.

## 3. Dataset
**Source:** [Depression Anxiety Stress Scales (DASS) Responses — Kaggle](
https://www.kaggle.com/datasets/lucasgreenwell/depression-anxiety-stress-scales-responses),
originally collected via OpenPsychometrics.org (open data).

The dataset contains responses to the **DASS-42**, a validated 42-item
psychometric instrument (14 items per subscale: Depression, Anxiety, Stress;
each scored 0–3), plus demographic fields (age, gender, education, country,
etc.). Official Lovibond & Lovibond severity cutoffs convert each subscale
sum into one of five clinically-defined bands, which form the multi-class
target labels for the ANN.

## 4. Expected Outcomes
- **Model v1 (baseline ANN):** a simple feed-forward network trained on
  preprocessed questionnaire features, establishing baseline accuracy/F1.
- **Model v2 (improved ANN):** hyperparameter tuning, regularization
  (dropout/L2), and architecture refinement, benchmarked against v1.
- **MLflow tracking** of all parameters, metrics, and artifacts across runs.
- **FastAPI service** exposing `/`, `/health`, and `/predict` endpoints.
- **Dockerized** application, deployable via **Kubernetes (Minikube)**.
- **CI/CD pipeline** (GitHub Actions) automating build/test on every push.

## 5. Repository Structure
```
mental-health-ai/
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── data/
│   ├── raw/              # original downloaded CSV goes here
│   └── processed/        # cleaned train/val/test splits
├── src/
│   ├── data_preprocessing.py
│   ├── model.py
│   └── recommend.py
├── training/
│   ├── train_v1_baseline.py
│   ├── train_v2_improved.py
│   └── evaluate.py
├── deployment/
│   ├── app.py             # FastAPI app
│   └── schemas.py
├── kubernetes/
│   ├── deployment.yaml
│   └── service.yaml
└── .github/workflows/
    └── ci-cd.yml
```

## 6. How to Run

### Prerequisites
- Ubuntu 22.04/24.04/26.04 LTS
- Python 3.11
- Docker
- Minikube
- kubectl

### Step 1 — Clone the Repository
```bash
git clone https://github.com/emaanaslam946-lgtm/mental-health-ai.git
cd mental-health-ai
```

### Step 2 — Create Virtual Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 3 — Data Cleaning and Preprocessing
```bash
python src/data_cleaning.py
python src/data_preprocessing.py
```

### Step 4 — Train Models
```bash
python training/train_v1_baseline.py
python training/train_v2_improved.py
python training/evaluate.py
```

### Step 5 — View MLflow Results
```bash
mlflow ui
# Open http://127.0.0.1:5000
```

### Step 6 — Run FastAPI Server
```bash
uvicorn deployment.app:app --reload --host 0.0.0.0 --port 8000
# Open http://127.0.0.1:8000/docs
```

### Step 7 — Docker
```bash
docker build -t mental-health-ai:v1 .
docker run -p 8000:8000 mental-health-ai:v1
```

### Step 8 — Kubernetes
```bash
minikube start --driver=docker
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
kubectl get pods
kubectl get services
```

### Model Results
| Model | Accuracy | F1 Score |
|---|---|---|
| Model v1 Baseline | 82.81% | 0.8232 |
| Model v2 Improved | 84.77% | 0.8437 |
