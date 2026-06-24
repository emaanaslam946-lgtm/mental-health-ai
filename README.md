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

## 6. How to Run (filled in as the project progresses)
Setup, training, MLflow, API, Docker, and Kubernetes instructions will be
added to this README as each phase is completed.
