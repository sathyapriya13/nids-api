
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Network Intrusion Detector", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    model = joblib.load("nids_model.pkl")
    features = json.load(open("features.json"))
    return model, features

model, features = load_model()

st.title("🛡️ Network Intrusion Detection System")
st.caption("Random Forest on CIC-IDS2017 | 99.8% accuracy, 99.26% attack recall, 0.05% false positive rate")

uploaded = st.file_uploader("Upload network flows (CSV or Parquet)", type=["csv", "parquet"])

if uploaded is not None:
    df = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded, low_memory=False)
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    missing = [c for c in features if c not in df.columns]
    if missing:
        st.error(f"Missing {len(missing)} required columns, e.g. {missing[:5]}")
        st.stop()

    df = df.dropna(subset=features).reset_index(drop=True)
    proba = model.predict_proba(df[features])[:, 1]
    df["Prediction"] = np.where(proba >= 0.5, "Attack", "Benign")
    df["Attack Probability"] = proba.round(4)

    total = len(df)
    attacks = int((df["Prediction"] == "Attack").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total flows", f"{total:,}")
    c2.metric("Attacks detected", f"{attacks:,}")
    c3.metric("Attack %", f"{attacks / total * 100:.2f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Traffic breakdown")
        st.bar_chart(df["Prediction"].value_counts())
    with right:
        st.subheader("Top 10 important features")
        st.bar_chart(pd.Series(model.feature_importances_, index=features).nlargest(10))

    st.subheader("🚨 Flagged flows")
    flagged = df[df["Prediction"] == "Attack"]
    st.dataframe(flagged[["Prediction", "Attack Probability"] + features[:6]].head(500), use_container_width=True)
    st.download_button("Download flagged flows (CSV)", flagged.to_csv(index=False), "flagged_flows.csv")

    if "Label" in df.columns:
        st.subheader("Actual labels vs prediction")
        st.dataframe(pd.crosstab(df["Label"], df["Prediction"]), use_container_width=True)
else:
    st.info("Upload test_flows.csv to see predictions.")
