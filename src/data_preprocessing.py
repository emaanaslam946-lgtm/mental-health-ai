"""
src/data_preprocessing.py

Turns the raw social-media / mental-health survey CSV into a clean,
leakage-free, ANN-ready dataset.

Key design decisions (see project README for justification):
1. Target (`Risk_Level`) is derived from `Mental_Health_Score` using
   tercile binning -> {Low Risk, Medium Risk, High Risk}.
2. `Mental_Health_Score` and `Overall_Impact` are EXCLUDED from the input
   features because they are the source of (or near-duplicate of) the
   target -- including them would leak the answer to the model.
3. `Country` has 111 unique values; we keep the top-N most frequent and
   bucket the rest into "Other" to avoid an excessively sparse one-hot
   encoding given the dataset has only ~1700 rows.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

RAW_PATH = "data/raw/mentalHealth_dataset.csv"
PROCESSED_DIR = "data/processed"
ARTIFACTS_DIR = "src/artifacts"

NUMERIC_FEATURES = ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night"]
CATEGORICAL_FEATURES = [
    "Gender",
    "Academic_Level",
    "Country_Grouped",
    "Most_Used_Platform",
    "Affects_Academic_Performance",
]
TARGET = "Risk_Level"
TOP_N_COUNTRIES = 10
RANDOM_STATE = 42


def load_raw_data(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def group_rare_countries(df: pd.DataFrame, top_n: int = TOP_N_COUNTRIES) -> pd.DataFrame:
    top_countries = df["Country"].value_counts().nlargest(top_n).index
    df["Country_Grouped"] = df["Country"].where(df["Country"].isin(top_countries), "Other")
    return df


def create_risk_label(df: pd.DataFrame):
    """Bin Mental_Health_Score into balanced Low/Medium/High Risk classes.
    Lower score = worse mental health = higher risk."""
    q1 = df["Mental_Health_Score"].quantile(0.33)
    q2 = df["Mental_Health_Score"].quantile(0.66)

    def bucket(score):
        if score <= q1:
            return "High Risk"
        elif score <= q2:
            return "Medium Risk"
        else:
            return "Low Risk"

    df[TARGET] = df["Mental_Health_Score"].apply(bucket)
    thresholds = {"q1_high_risk_cutoff": float(q1), "q2_medium_risk_cutoff": float(q2)}
    return df, thresholds


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def run_pipeline():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    df = load_raw_data()
    df = group_rare_countries(df)
    df, thresholds = create_risk_label(df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET]

    # 70% train, 15% val, 15% test, stratified to preserve class balance
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    label_encoder = LabelEncoder()
    # Fix a stable class order: Low < Medium < High for interpretability
    label_encoder.classes_ = np.array(["Low Risk", "Medium Risk", "High Risk"])
    y_train_t = label_encoder.transform(y_train)
    y_val_t = label_encoder.transform(y_val)
    y_test_t = label_encoder.transform(y_test)

    feature_names = preprocessor.get_feature_names_out()

    np.save(f"{PROCESSED_DIR}/X_train.npy", X_train_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/X_val.npy", X_val_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/X_test.npy", X_test_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/y_train.npy", y_train_t)
    np.save(f"{PROCESSED_DIR}/y_val.npy", y_val_t)
    np.save(f"{PROCESSED_DIR}/y_test.npy", y_test_t)

    joblib.dump(preprocessor, f"{ARTIFACTS_DIR}/preprocessor.joblib")
    joblib.dump(label_encoder, f"{ARTIFACTS_DIR}/label_encoder.joblib")
    joblib.dump(feature_names, f"{ARTIFACTS_DIR}/feature_names.joblib")
    joblib.dump(thresholds, f"{ARTIFACTS_DIR}/risk_thresholds.joblib")

    print("Preprocessing complete.")
    print(f"Train: {X_train_t.shape}, Val: {X_val_t.shape}, Test: {X_test_t.shape}")
    print(f"Number of input features after encoding: {X_train_t.shape[1]}")
    print(f"Class distribution (train): {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Risk thresholds: {thresholds}")


if __name__ == "__main__":
    run_pipeline()
