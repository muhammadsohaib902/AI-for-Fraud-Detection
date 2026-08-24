"""
AI for Fraud Detection — full pipeline.

Steps:
1. Load + preprocess transaction data (encode categoricals, scale numerics)
2. Train/test split (stratified, since fraud is ~1% of data)
3. Classic ML models: Logistic Regression, Random Forest, XGBoost
   - Handle class imbalance via class_weight / scale_pos_weight
4. Deep learning: Autoencoder trained ONLY on legit transactions.
   - Fraud = transactions the autoencoder reconstructs poorly (anomaly score)
   - This mirrors real-world fraud systems: you rarely have enough labeled
     fraud examples, so anomaly detection on "normal" behavior is standard.
5. Evaluate all models with Precision, Recall, F1, ROC-AUC, PR-AUC
   (accuracy is meaningless here: predicting "not fraud" always gives 99% accuracy)
6. Save comparison table + plots to outputs/
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                              confusion_matrix, f1_score, precision_recall_curve,
                              precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import xgboost as xgb

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

RESULTS = {}


def load_data():
    df = pd.read_csv("data/transactions.csv")
    df = pd.get_dummies(df, columns=["merchant_category"], prefix="mcc")
    y = df["is_fraud"].values
    X = df.drop(columns=["transaction_id", "is_fraud"])
    return X, y, df


def eda(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    df["is_fraud"].value_counts().plot(kind="bar", ax=axes[0, 0], color=["#4C72B0", "#C44E52"])
    axes[0, 0].set_title("Class Balance (0=Legit, 1=Fraud)")
    axes[0, 0].set_ylabel("Count")

    for label, name, color in [(0, "Legit", "#4C72B0"), (1, "Fraud", "#C44E52")]:
        subset = df[df.is_fraud == label]["amount"]
        axes[0, 1].hist(np.log1p(subset), bins=40, alpha=0.6, label=name, color=color, density=True)
    axes[0, 1].set_title("Transaction Amount (log scale) by Class")
    axes[0, 1].set_xlabel("log(1+amount)")
    axes[0, 1].legend()

    for label, name, color in [(0, "Legit", "#4C72B0"), (1, "Fraud", "#C44E52")]:
        subset = df[df.is_fraud == label]["hour"]
        axes[1, 0].hist(subset, bins=24, alpha=0.6, label=name, color=color, density=True)
    axes[1, 0].set_title("Hour of Day by Class")
    axes[1, 0].set_xlabel("Hour")
    axes[1, 0].legend()

    ct = pd.crosstab(df["country_match"], df["is_fraud"], normalize="columns")
    ct.plot(kind="bar", ax=axes[1, 1], color=["#4C72B0", "#C44E52"])
    axes[1, 1].set_title("Country Match Rate by Class")
    axes[1, 1].set_xlabel("country_match (1=matches home country)")
    axes[1, 1].legend(["Legit", "Fraud"])

    plt.tight_layout()
    plt.savefig("outputs/eda.png", dpi=130)
    plt.close()
    print("Saved outputs/eda.png")


def evaluate(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_prob), 4),
        "pr_auc": round(average_precision_score(y_true, y_prob), 4),
    }
    RESULTS[name] = metrics
    print(f"\n--- {name} ---")
    print(json.dumps(metrics, indent=2))
    print(confusion_matrix(y_true, y_pred))
    return y_pred, metrics


def run_classic_models(X_train, X_test, y_train, y_test, scaler):
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)

    # Logistic Regression — class_weight handles the 99:1 imbalance
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(Xtr_s, y_train)
    evaluate("Logistic Regression", y_test, lr.predict_proba(Xte_s)[:, 1])

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate("Random Forest", y_test, rf.predict_proba(X_test)[:, 1])

    # XGBoost — scale_pos_weight compensates for imbalance
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        scale_pos_weight=spw, eval_metric="aucpr", random_state=42, n_jobs=-1)
    xgb_clf.fit(X_train, y_train)
    evaluate("XGBoost", y_test, xgb_clf.predict_proba(X_test)[:, 1])

    return lr, rf, xgb_clf


def run_autoencoder(X_train, X_test, y_train, y_test, scaler):
    # Train ONLY on legit transactions — the model learns what "normal" looks like.
    Xtr_s = scaler.transform(X_train)
    Xte_s = scaler.transform(X_test)
    Xtr_legit = Xtr_s[y_train == 0]

    n_features = Xtr_s.shape[1]
    inp = keras.Input(shape=(n_features,))
    x = keras.layers.Dense(32, activation="relu")(inp)
    x = keras.layers.Dense(12, activation="relu")(x)
    bottleneck = keras.layers.Dense(6, activation="relu")(x)
    x = keras.layers.Dense(12, activation="relu")(bottleneck)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(n_features, activation="linear")(x)

    autoencoder = keras.Model(inp, out)
    autoencoder.compile(optimizer="adam", loss="mse")

    early_stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    autoencoder.fit(
        Xtr_legit, Xtr_legit, epochs=60, batch_size=256, shuffle=True,
        validation_split=0.1, callbacks=[early_stop], verbose=0)

    recon = autoencoder.predict(Xte_s, verbose=0)
    recon_error = np.mean(np.square(Xte_s - recon), axis=1)
    # normalize error to a 0-1 "fraud score" for evaluation consistency
    score = (recon_error - recon_error.min()) / (recon_error.max() - recon_error.min() + 1e-9)

    # threshold at the 99th percentile of legit reconstruction error
    train_recon = autoencoder.predict(Xtr_s[y_train == 0], verbose=0)
    train_err = np.mean(np.square(Xtr_s[y_train == 0] - train_recon), axis=1)
    thresh_raw = np.percentile(train_err, 99)
    thresh_norm = (thresh_raw - recon_error.min()) / (recon_error.max() - recon_error.min() + 1e-9)

    evaluate("Autoencoder (anomaly detection)", y_test, score, threshold=max(0, min(1, thresh_norm)))
    autoencoder.save("models/autoencoder.keras")
    return autoencoder


def save_comparison():
    df = pd.DataFrame(RESULTS).T
    df.to_csv("outputs/model_comparison.csv")
    print("\n=== FINAL COMPARISON ===")
    print(df.to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    df[["precision", "recall", "f1", "roc_auc", "pr_auc"]].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison — Fraud Detection")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png", dpi=130)
    plt.close()
    print("Saved outputs/model_comparison.png and outputs/model_comparison.csv")


def main():
    X, y, df = load_data()
    eda(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    scaler = StandardScaler().fit(X_train)

    run_classic_models(X_train, X_test, y_train, y_test, scaler)
    run_autoencoder(X_train, X_test, y_train, y_test, scaler)

    save_comparison()


if __name__ == "__main__":
    main()
