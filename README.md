# 🛡️ DeepGuard AI
Autoencoder-based anomaly detection for card transactions.

## Run
1. Download `creditcard.csv` (Kaggle: "Credit Card Fraud Detection", mlg-ulb) into this folder.
2. `python3 -m venv venv && source venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python train.py --data creditcard.csv`
5. `streamlit run app.py`

## Explain it in an interview
- Trained on legitimate rows only, so unfamiliar patterns reconstruct badly. Labels are used to filter training data and to evaluate, so call it semi-supervised.
- Split first, then fit the scaler on training data only (no leakage).
- Threshold = 99.5th percentile of normal validation errors.
- Accuracy is useless at 0.17% fraud; report precision, recall, F1 and PR-AUC.
- Compared against Isolation Forest. If the forest wins, say so.

## Limits
Anonymised, historical data. The random split ignores time order. Scores are not fraud probabilities.


## Results (test set: 56,962 rows, 99 frauds)
| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| autoencoder | 0.197 | 0.667 | 0.304 | 0.280 |
| isolation_forest | 0.114 | 0.354 | 0.173 | 0.104 |
| xgboost | 0.941 | 0.808 | 0.870 | 0.864 |

Data: MLG-ULB (fetched via GitHub mirror nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection).
