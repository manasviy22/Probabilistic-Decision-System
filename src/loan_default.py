
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "loan_default.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def plot_credit_score_distribution(df):
    if 'credit_score' not in df.columns:
        print("No 'credit_score' column found; skipping distribution plot.")
        return None
    x = np.linspace(df['credit_score'].min(), df['credit_score'].max(), 500)
    mu, sigma = df['credit_score'].mean(), df['credit_score'].std()
    plt.figure()
    # Histogram and normal PDF overlay
    plt.hist(df['credit_score'].dropna(), bins=30, density=True, alpha=0.6)
    plt.plot(x, norm.pdf(x, mu, sigma))
    plt.title("Credit Score Distribution with Normal PDF")
    out_path = os.path.join(RESULTS_DIR, "loan_credit_score_distribution.png")
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    return out_path

def train_random_forest(df):
    # minimal feature set; adjust to your CSV
    cols = ['loan_amount','income','credit_score','age']
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")
    X = df[cols].fillna(df[cols].median())
    if 'default' not in df.columns:
        raise ValueError("CSV must have a 'default' column (1=Default, 0=No Default).")
    y = df['default'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("Loan Default Accuracy:", round(acc, 4))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    return acc

if __name__ == "__main__":
    df = load_data()
    plot_credit_score_distribution(df)
    train_random_forest(df)
