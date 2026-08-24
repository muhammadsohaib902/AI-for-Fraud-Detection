# AI for Fraud Detection

Detects anomalous / fraudulent financial transactions using both supervised
classic ML and unsupervised deep learning anomaly detection.

## Why this design

Real fraud datasets are extremely imbalanced (fraud is usually <1% of all
transactions), so this project is built around that constraint rather than
ignoring it:

- **Accuracy is not used as a metric** — a model that predicts "not fraud"
  every time would score ~99% accuracy while catching zero fraud. Instead we
  report **Precision, Recall, F1, ROC-AUC, and PR-AUC**.
- **Class imbalance handling** — `class_weight="balanced"` (Logistic
  Regression, Random Forest) and `scale_pos_weight` (XGBoost) so the models
  aren't just biased toward the majority class.
- **Autoencoder anomaly detection** — trained only on legitimate transactions.
  It learns to reconstruct "normal" behavior; transactions it reconstructs
  poorly (high error) are flagged as anomalies. This mirrors real production
  fraud systems, which often don't have enough *labeled* fraud examples to
  rely purely on supervised learning, and need to catch fraud patterns
  they've never seen before.

## Data

`data_generator.py` builds a synthetic but realistic transaction dataset
(48,480 transactions, ~1% fraud) with explainable features: amount, hour,
merchant category, country match, device recognition, transaction velocity,
distance from home, and online/in-person flag. Fraud is injected via three
patterns: big-ticket purchases, card-testing (many tiny transactions), and
cash-out — the same categories real fraud analysts use.

(This substitutes for Kaggle's popular credit-card-fraud dataset, which is
PCA-anonymized and not explainable/presentable for a report — regenerate with
your own real data by matching the same column schema if you have it.)

## Pipeline (`fraud_pipeline.py`)

1. Load + one-hot encode + scale
2. Stratified train/test split (75/25)
3. Train Logistic Regression, Random Forest, XGBoost (supervised)
4. Train an Autoencoder on legit-only data (unsupervised anomaly detection)
5. Evaluate all four, save comparison table + charts

## Results (this run)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.952 | 0.992 | 0.971 | 1.000 | 0.998 |
| Random Forest | 1.000 | 0.992 | 0.996 | 1.000 | 1.000 |
| XGBoost | 0.952 | 0.992 | 0.971 | 1.000 | 0.999 |
| Autoencoder | 0.500 | 0.975 | 0.661 | 0.999 | 0.953 |

**Takeaway:** supervised models (esp. Random Forest) perform near-perfectly
here because the synthetic fraud patterns are learnable from labels. The
autoencoder has lower precision (more false positives) but still catches
97.5% of fraud *without ever seeing a fraud label during training* — valuable
in production where new fraud patterns emerge faster than labels arrive.
In practice, systems often run supervised + anomaly models together: the
anomaly detector catches novel fraud types, the supervised model is precise
on known ones.

## How to run

```bash
pip install -r requirements.txt
python data_generator.py      # generates data/transactions.csv
python fraud_pipeline.py      # trains models, writes outputs/
```

## Outputs

- `outputs/eda.png` — class balance, amount/hour distributions, country-match rate
- `outputs/model_comparison.png` / `.csv` — metric comparison across all 4 models
- `models/autoencoder.keras` — trained autoencoder

## Next steps (if extending for real deployment)

- Real-time scoring via a streaming pipeline (Kafka + model server) instead of batch
- SHAP/LIME explanations per flagged transaction, for analyst review
- Feedback loop: analyst-confirmed fraud/not-fraud retrains the model periodically
- Cost-sensitive threshold tuning (false positives annoy customers, false
  negatives cost money — the threshold should reflect the $ tradeoff)
