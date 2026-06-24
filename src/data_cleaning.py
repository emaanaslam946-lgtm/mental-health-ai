import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RAW_PATH = "data/raw/mentalHealth_dataset.csv"
CLEANED_PATH = "data/processed/mentalHealth_cleaned.csv"
EDA_DIR = "results/eda"
TOP_N_COUNTRIES = 10
PLATFORM_MIN_ROWS = 50

def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs(EDA_DIR, exist_ok=True)

    df = pd.read_csv(RAW_PATH)
    print(f"[LOAD] Raw dataset shape: {df.shape}")

    print("\n========== EDA ==========")
    print(f"Columns: {list(df.columns)}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nDuplicates: {df.duplicated().sum()}")
    print(f"\nNumeric summary:\n{df[['Age','Avg_Daily_Usage_Hours','Sleep_Hours_Per_Night','Mental_Health_Score']].describe().round(2)}")

    for col in ['Gender','Academic_Level','Most_Used_Platform','Affects_Academic_Performance','Overall_Impact']:
        print(f"\n{col}:\n{df[col].value_counts()}")

    print(f"\nCountry unique values: {df['Country'].nunique()}")

    # IQR outlier check
    print("\n[IQR OUTLIER CHECK]")
    for col in ['Age','Avg_Daily_Usage_Hours','Sleep_Hours_Per_Night','Mental_Health_Score']:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        n = df[(df[col] < Q1-1.5*IQR) | (df[col] > Q3+1.5*IQR)].shape[0]
        print(f"  {col}: {n} outliers")

    # EDA Charts
    fig, ax = plt.subplots(figsize=(7,4))
    ax.hist(df['Mental_Health_Score'], bins=20, color='#5C85D6', edgecolor='white')
    ax.set_title('Distribution of Mental Health Score')
    ax.set_xlabel('Mental Health Score')
    ax.set_ylabel('Count')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/01_score_dist.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(7,4))
    ax.scatter(df['Sleep_Hours_Per_Night'], df['Mental_Health_Score'], alpha=0.3, color='#66BB6A')
    ax.set_title('Sleep Hours vs Mental Health Score')
    ax.set_xlabel('Sleep Hours')
    ax.set_ylabel('Score')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/02_sleep_vs_score.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(7,4))
    ax.scatter(df['Avg_Daily_Usage_Hours'], df['Mental_Health_Score'], alpha=0.3, color='#EF5350')
    ax.set_title('Social Media Usage vs Mental Health Score')
    ax.set_xlabel('Daily Usage Hours')
    ax.set_ylabel('Score')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/03_usage_vs_score.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(5,4))
    df['Overall_Impact'].value_counts().plot(kind='bar', ax=ax, color=['#EF5350','#66BB6A','#5C85D6'], edgecolor='white')
    ax.set_title('Overall Impact Distribution')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/04_impact_dist.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(8,4))
    df['Most_Used_Platform'].value_counts().plot(kind='bar', ax=ax, color='#5C85D6', edgecolor='white')
    ax.set_title('Most Used Platform')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/05_platform_dist.png")
    plt.close()

    corr = df[['Age','Avg_Daily_Usage_Hours','Sleep_Hours_Per_Night','Mental_Health_Score']].corr()
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, square=True)
    ax.set_title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/06_correlation_heatmap.png")
    plt.close()

    print(f"\nEDA charts saved to {EDA_DIR}/")

    print("\n========== CLEANING ==========")
    df = df.copy()

    # Step 1: Strip whitespace
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].str.strip()
    print("[Step 1] Stripped whitespace from text columns.")

    # Step 2: Standardise casing
    for col in ['Gender','Academic_Level','Most_Used_Platform','Affects_Academic_Performance','Overall_Impact','Country']:
        df[col] = df[col].str.title()
    print("[Step 2] Standardised Title Case.")

    # Step 3: Remove duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[Step 3] Removed {before - len(df)} duplicate row(s). ({before} -> {len(df)})")

    # Step 4: Group rare platforms
    counts = df['Most_Used_Platform'].value_counts()
    rare = counts[counts < PLATFORM_MIN_ROWS].index.tolist()
    df['Most_Used_Platform'] = df['Most_Used_Platform'].where(~df['Most_Used_Platform'].isin(rare), 'Other')
    print(f"[Step 4] Bucketed {len(rare)} rare platforms into 'Other': {rare}")

    # Step 5: Group rare countries
    top_countries = df['Country'].value_counts().nlargest(TOP_N_COUNTRIES).index
    df['Country'] = df['Country'].where(df['Country'].isin(top_countries), 'Other')
    print(f"[Step 5] Kept top {TOP_N_COUNTRIES} countries. Unique now: {df['Country'].nunique()}")

    # Step 6: Domain validation
    invalid = df[
        (df['Age'] < 16) | (df['Age'] > 30) |
        (df['Sleep_Hours_Per_Night'] < 1) | (df['Sleep_Hours_Per_Night'] > 14) |
        (df['Avg_Daily_Usage_Hours'] < 0) | (df['Avg_Daily_Usage_Hours'] > 24) |
        (df['Mental_Health_Score'] < 0) | (df['Mental_Health_Score'] > 10)
    ]
    if len(invalid) == 0:
        print("[Step 6] Domain validation: All values within valid ranges.")
    else:
        df = df.drop(invalid.index).reset_index(drop=True)
        print(f"[Step 6] Removed {len(invalid)} invalid rows.")

    # Step 7: Final missing check
    print(f"[Step 7] Missing values remaining: {df.isnull().sum().sum()}")

    df.to_csv(CLEANED_PATH, index=False)
    print(f"\n[SAVE] Cleaned data saved to: {CLEANED_PATH}")
    print(f"Final shape: {df.shape}")

if __name__ == "__main__":
    main()
