"""DeepGuard AI dashboard:  streamlit run app.py"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from xgboost import XGBClassifier
from core import AutoEncoder, FEATURES, errors, scale

st.set_page_config(page_title="DeepGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ DeepGuard AI")
st.caption("Screens transactions for unusual patterns. A flag is not proof of fraud.")

if not Path("model.pt").exists() or not Path("xgb.json").exists() or not Path("meta.json").exists():
    st.error("No trained model found. Run: python train.py --data creditcard.csv")
    st.stop()

meta = json.loads(Path("meta.json").read_text())
model = AutoEncoder()
model.load_state_dict(torch.load("model.pt", weights_only=True))

xgb = XGBClassifier()
xgb.load_model("xgb.json")

scan, perf = st.tabs(["🔍 Scan transactions", "📊 Model performance"])

with scan:
    file = st.file_uploader("Upload a CSV with Time, V1–V28 and Amount", type="csv")
    if file:
        df = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}"); st.stop()
        bad = df[FEATURES].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
        if bad.any():
            st.warning(f"Skipped {bad.sum()} rows with blank or non-numeric values.")
            df = df[~bad]
        if df.empty:
            st.error("No usable rows in this file."); st.stop()
        df = df.astype({c: float for c in FEATURES})
        thr = st.number_input("Threshold (higher means fewer flags)", value=meta["threshold"],
                              min_value=0.0, format="%.4f")
        df["anomaly_score"] = errors(model, scale(df, np.array(meta["mean"]), np.array(meta["std"])))
        df["status"] = np.where(df.anomaly_score > thr, "Suspicious", "Normal")
        df["fraud_score_xgb"] = xgb.predict_proba(df[FEATURES].to_numpy(), validate_features=False)[:, 1]
        df["xgb_status"] = np.where(df.fraud_score_xgb >= meta["xgb_threshold"], "Likely fraud", "Normal")
        flagged = df[df.status == "Suspicious"]

        a, b, c, d = st.columns(4)
        a.metric("Transactions", f"{len(df):,}")
        d.metric("XGBoost fraud flags", f"{(df.xgb_status == 'Likely fraud').sum():,}")
        b.metric("Autoencoder flags", f"{len(flagged):,}")
        c.metric("Flag rate", f"{len(flagged) / len(df):.2%}")

        fig = px.histogram(df.assign(log_score=np.log10(df.anomaly_score + 1e-9)),
                           x="log_score", color="status", nbins=80, log_y=True,
                           title="Anomaly score distribution (log10)")
        fig.add_vline(x=np.log10(thr + 1e-9), line_dash="dash")
        st.plotly_chart(fig)

        st.subheader("Most unusual transactions")
        cols = ["anomaly_score", "status", "fraud_score_xgb", "xgb_status", "Time", "Amount"] + (["Class"] if "Class" in df else [])
        st.dataframe(df.sort_values("anomaly_score", ascending=False)[cols].head(100))

        if len(df):
            row = st.number_input("Inspect row number", 0, len(df) - 1, 0)
            x = scale(df.iloc[[row]], np.array(meta["mean"]), np.array(meta["std"]))
            with torch.no_grad():
                gap = (model(torch.tensor(x)).numpy() - x)[0] ** 2
            st.write(f"Status: **{df.iloc[row].status}**, score {df.iloc[row].anomaly_score:.4f}")
            top = pd.Series(gap, index=FEATURES).nlargest(8)
            st.plotly_chart(px.bar(top, title="Features it reconstructed worst"))

        st.download_button("Download results", df.to_csv(index=False), "deepguard_results.csv")
    else:
        st.info("Upload a file to start. test_sample.csv from training works.")

with perf:
    st.write("Measured on the held-out test set at the saved threshold.")
    names = {"Autoencoder": "autoencoder", "Isolation Forest": "isolation_forest", "XGBoost": "xgboost"}
    st.dataframe(pd.DataFrame({n: {k: v for k, v in meta[key].items() if k != "confusion_matrix"}
                               for n, key in names.items()}).T)
    for col, (n, key) in zip(st.columns(3), names.items()):
        col.plotly_chart(px.imshow(meta[key]["confusion_matrix"], text_auto=True, title=n,
                                   x=["Normal", "Flagged"], y=["Legit", "Fraud"]))
