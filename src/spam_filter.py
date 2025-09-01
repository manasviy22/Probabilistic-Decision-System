
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "spam.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path, encoding="latin-1")
    # Try to normalize to columns ['label','message']
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1','v2']].copy()
        df.columns = ['label','message']
    return df

def train_and_evaluate(df):
    df = df.copy()
    df['label'] = df['label'].map({'ham':0, 'spam':1}).astype(int)
    X = CountVectorizer().fit_transform(df['message'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("Spam Filter Accuracy:", round(acc, 4))
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save a simple confusion matrix plot
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title("Spam Filter Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for (i, j), v in zip([(i, j) for i in range(cm.shape[0]) for j in range(cm.shape[1])], cm.flatten()):
        ax.text(j, i, str(v), ha='center', va='center')
    fig.colorbar(im)
    out_path = os.path.join(RESULTS_DIR, "spam_confusion_matrix.png")
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")

if __name__ == "__main__":
    df = load_data()
    train_and_evaluate(df)
