"""
Synthetic transaction data generator for the Fraud Detection project.

Why synthetic data instead of downloading Kaggle's credit-card-fraud dataset:
- That dataset's features are PCA-anonymized (V1-V28), which makes for a good
  benchmark but a poor learning/demo project because nothing is explainable.
- Here we generate transactions with real, interpretable features (amount,
  time, merchant category, location, device, velocity) and inject fraud
  patterns that mirror how real fraud looks. This makes EDA and model
  explanations meaningful, and the whole thing is deterministic + reproducible.

Output: data/transactions.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N_LEGIT = 48000
N_FRAUD = 480          # ~1% fraud rate, realistic for card fraud
MERCHANT_CATS = ["grocery", "electronics", "travel", "restaurant",
                  "fuel", "online_retail", "utilities", "entertainment", "jewelry", "cash_advance"]


def gen_legit(n):
    hour = RNG.normal(14, 5, n) % 24
    amount = np.round(np.abs(RNG.lognormal(mean=3.2, sigma=1.0, size=n)), 2)
    merchant = RNG.choice(MERCHANT_CATS, n, p=[.22, .12, .06, .18, .12, .18, .07, .03, .01, .01])
    country_match = RNG.choice([1, 0], n, p=[.97, .03])          # card country == txn country
    device_known = RNG.choice([1, 0], n, p=[.94, .06])           # recognized device fingerprint
    txns_last_hour = RNG.poisson(0.4, n)
    distance_from_home_km = np.round(np.abs(RNG.normal(8, 15, n)), 1)
    online = RNG.choice([1, 0], n, p=[.35, .65])
    return pd.DataFrame({
        "hour": hour, "amount": amount, "merchant_category": merchant,
        "country_match": country_match, "device_known": device_known,
        "txns_last_hour": txns_last_hour, "distance_from_home_km": distance_from_home_km,
        "online": online, "is_fraud": 0
    })


def gen_fraud(n):
    # Fraud patterns: odd hours, high amounts or "card testing" micro-amounts,
    # foreign country mismatch, unknown devices, rapid-fire transactions,
    # far from home, and a skew toward online/cash_advance/electronics/jewelry.
    hour = RNG.choice(np.concatenate([np.arange(0, 6), np.arange(22, 24)]), n)
    pattern = RNG.choice(["big_ticket", "card_testing", "cash_out"], n, p=[.45, .30, .25])
    amount = np.where(
        pattern == "big_ticket", np.round(np.abs(RNG.normal(950, 400, n)), 2),
        np.where(pattern == "card_testing", np.round(np.abs(RNG.normal(2.5, 1.5, n)) + 0.5, 2),
                 np.round(np.abs(RNG.normal(400, 150, n)), 2))
    )
    merchant = RNG.choice(
        ["electronics", "jewelry", "online_retail", "cash_advance", "travel"], n,
        p=[.30, .20, .25, .15, .10])
    country_match = RNG.choice([1, 0], n, p=[.25, .75])
    device_known = RNG.choice([1, 0], n, p=[.10, .90])
    txns_last_hour = RNG.poisson(4.0, n)
    distance_from_home_km = np.round(np.abs(RNG.normal(600, 500, n)), 1)
    online = RNG.choice([1, 0], n, p=[.80, .20])
    return pd.DataFrame({
        "hour": hour.astype(float), "amount": amount, "merchant_category": merchant,
        "country_match": country_match, "device_known": device_known,
        "txns_last_hour": txns_last_hour, "distance_from_home_km": distance_from_home_km,
        "online": online, "is_fraud": 1
    })


def main():
    df = pd.concat([gen_legit(N_LEGIT), gen_fraud(N_FRAUD)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{100000+i}" for i in range(len(df))])
    df["hour"] = df["hour"].round(2)
    df.to_csv("data/transactions.csv", index=False)
    print(f"Wrote {len(df)} transactions -> data/transactions.csv")
    print(f"Fraud rate: {df['is_fraud'].mean()*100:.2f}%")


if __name__ == "__main__":
    main()
