"""Train DeepGuard AI:  python train.py --data creditcard.csv"""
import argparse, copy, json
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, precision_recall_curve)
from sklearn.model_selection import train_test_split
from core import AutoEncoder, FEATURES, errors, scale

def report(y, score, threshold):
    pred = score > threshold
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f),
            "pr_auc": float(average_precision_score(y, score)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="creditcard.csv")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--quantile", type=float, default=0.995)
    a = ap.parse_args()
    torch.manual_seed(42); np.random.seed(42)

    df = pd.read_csv(a.data).dropna(subset=FEATURES + ["Class"])
    # Split BEFORE scaling: 60% train, 20% validation, 20% test
    train, rest = train_test_split(df, test_size=0.4, stratify=df.Class, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.Class, random_state=42)
    full_train, full_val = train, val                            # labelled, for XGBoost
    train, val = train[train.Class == 0], val[val.Class == 0]   # normal only

    mean = train[FEATURES].mean().to_numpy()
    std = train[FEATURES].std().replace(0, 1).to_numpy()
    xtr, xva, xte = (scale(d, mean, std) for d in (train, val, test))

    model = AutoEncoder()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    data = torch.tensor(xtr)
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        for idx in torch.randperm(len(data)).split(512):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(data[idx]), data[idx])
            loss.backward(); opt.step()
        v = float(errors(model, xva).mean())
        print(f"epoch {epoch:02d}  val_loss {v:.5f}")
        if v < best - 1e-5:
            best, best_state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait == 5: break          # early stopping
    model.load_state_dict(best_state)

    # Threshold comes from normal validation data only
    threshold = float(np.quantile(errors(model, xva), a.quantile))
    y = test.Class.to_numpy()
    ae = report(y, errors(model, xte), threshold)

    iso = IsolationForest(n_estimators=200, random_state=42).fit(xtr)
    iso_thr = float(np.quantile(-iso.score_samples(xva), a.quantile))
    forest = report(y, -iso.score_samples(xte), iso_thr)

    # Supervised model: learns from labels; threshold picked on validation (best F1)
    xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, random_state=42)
    xgb.fit(full_train[FEATURES], full_train.Class)
    pv = xgb.predict_proba(full_val[FEATURES])[:, 1]
    p, r, th = precision_recall_curve(full_val.Class, pv)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    xgb_thr = float(th[f1.argmax()])
    sup = report(y, xgb.predict_proba(test[FEATURES])[:, 1], xgb_thr - 1e-9)
    xgb.save_model("xgb.json")

    torch.save(model.state_dict(), "model.pt")
    with open("meta.json", "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist(), "threshold": threshold,
                   "autoencoder": ae, "isolation_forest": forest,
                   "xgboost": sup, "xgb_threshold": xgb_thr}, f, indent=2)
    test.to_csv("test_sample.csv", index=False)
    for name, m in (("Autoencoder", ae), ("Isolation Forest", forest), ("XGBoost", sup)):
        print(name, {k: round(v, 3) for k, v in m.items() if k != "confusion_matrix"})

if __name__ == "__main__":
    main()
