import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

CLEANED_PATH = "data/processed/mentalHealth_cleaned.csv"
PROCESSED_DIR = "data/processed"
ARTIFACTS_DIR = "src/artifacts"

NUMERIC_FEATURES = ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night"]
CATEGORICAL_FEATURES = ["Gender", "Academic_Level", "Country", "Most_Used_Platform", "Affects_Academic_Performance"]
TARGET = "Risk_Level"
RANDOM_STATE = 42

def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    df = pd.read_csv(CLEANED_PATH)
    print(f"Loaded cleaned data: {df.shape}")

    # Create Risk_Level target from Mental_Health_Score
    q1 = df['Mental_Health_Score'].quantile(0.33)
    q2 = df['Mental_Health_Score'].quantile(0.66)

    def bucket(score):
        if score <= q1:
            return "High Risk"
        elif score <= q2:
            return "Medium Risk"
        else:
            return "Low Risk"

    df[TARGET] = df['Mental_Health_Score'].apply(bucket)
    print(f"Risk thresholds: q1={q1}, q2={q2}")
    print(f"Class distribution:\n{df[TARGET].value_counts()}")

    # Features and target (drop leakage columns)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    # Split: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)

    # Encode and scale
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])

    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t   = preprocessor.transform(X_val)
    X_test_t  = preprocessor.transform(X_test)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(["Low Risk", "Medium Risk", "High Risk"])
    y_train_t = label_encoder.transform(y_train)
    y_val_t   = label_encoder.transform(y_val)
    y_test_t  = label_encoder.transform(y_test)

    # Save arrays
    np.save(f"{PROCESSED_DIR}/X_train.npy", X_train_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/X_val.npy",   X_val_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/X_test.npy",  X_test_t.astype(np.float32))
    np.save(f"{PROCESSED_DIR}/y_train.npy", y_train_t)
    np.save(f"{PROCESSED_DIR}/y_val.npy",   y_val_t)
    np.save(f"{PROCESSED_DIR}/y_test.npy",  y_test_t)

    # Save artifacts for the API
    joblib.dump(preprocessor,   f"{ARTIFACTS_DIR}/preprocessor.joblib")
    joblib.dump(label_encoder,  f"{ARTIFACTS_DIR}/label_encoder.joblib")
    joblib.dump(preprocessor.get_feature_names_out(), f"{ARTIFACTS_DIR}/feature_names.joblib")
    joblib.dump({"q1": float(q1), "q2": float(q2)},  f"{ARTIFACTS_DIR}/risk_thresholds.joblib")

    print(f"\nPreprocessing complete.")
    print(f"Train: {X_train_t.shape}, Val: {X_val_t.shape}, Test: {X_test_t.shape}")
    print(f"Input features: {X_train_t.shape[1]}")

if __name__ == "__main__":
    main()
