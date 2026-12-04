from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")

st.set_page_config(page_title="Klasifikasi Churn E-Commerce")
st.title("Klasifikasi churn pelanggan")
st.caption("Praktikum Data Analysis · Grup 8")
st.warning("Demo akademik. Performa model pada data uji masih dekat dengan baseline acak.")

if not MODEL_PATH.is_file():
    st.error("Artefak model belum tersedia. Jalankan notebook terlebih dahulu.")
    st.stop()

@st.cache_resource
def load_artifact(path, modification_time):
    return joblib.load(path)

artifact = load_artifact(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
if artifact["sklearn_version"] != sklearn.__version__:
    st.error("Versi scikit-learn berbeda dari versi yang digunakan saat melatih model.")
    st.stop()

reference = pd.Timestamp(artifact["ref_date"]).date()
ranges = artifact["ranges"]
choices = artifact["choices"]

def number(label, feature, integer):
    convert = int if integer else float
    low, high = map(convert, ranges[feature])
    default = convert((low + high) / 2)
    return st.number_input(label, min_value=low, max_value=high, value=default,
                           step=1 if integer else 0.01, key=feature)

st.caption(f"Model {artifact['model_name']} · ROC-AUC uji {artifact['test_auc']:.3f} · Referensi {reference:%d/%m/%Y}")
with st.form("customer"):
    left, right = st.columns(2)
    with left:
        st.subheader("Profil pelanggan")
        age = number("Usia", "age", True)
        country = st.selectbox("Negara", choices["country"])
        gender = st.selectbox("Jenis kelamin", choices["gender"])
        preferred = st.selectbox("Kategori favorit", choices["preferred_category"])
        frequency = number("Frekuensi pembelian", "purchase_frequency", True)
    with right:
        st.subheader("Transaksi")
        category = st.selectbox("Kategori pesanan", choices["category"])
        price = number("Harga satuan", "unit_price", False)
        quantity = number("Jumlah barang", "quantity", True)
        tenure = number("Lama berlangganan saat pesanan (hari)", "tenure_days", True)
        recency = number("Jarak dari pembelian terakhir ke tanggal referensi (hari)",
                         "days_since_last_purchase", True)
    submitted = st.form_submit_button("Hitung skor", type="primary")

if submitted:
    customer = {
        "age": age,
        "unit_price": price,
        "quantity": quantity,
        "purchase_frequency": frequency,
        "total_spend": price * quantity,
        "tenure_days": tenure,
        "days_since_last_purchase": recency,
        "category_match": int(category == preferred),
        "country": country,
        "gender": gender,
        "preferred_category": preferred,
        "category": category,
    }
    features = pd.DataFrame([customer], columns=artifact["num"] + artifact["cat"])
    score = float(artifact["model"].predict_proba(features)[0, 1])
    threshold = artifact["threshold"]
    label = "Churn" if round(score, 12) >= threshold else "Tidak churn"
    result, score_panel = st.columns(2)
    result.metric("Kelas prediksi", label)
    score_panel.metric("Skor model", f"{score:.3f}")
    st.caption(f"Ambang kelas churn {threshold:.2f}. Skor belum dikalibrasi sebagai probabilitas.")

with st.expander("Evaluasi di data uji"):
    metrics = artifact["test_metrics"]
    st.write(f"Precision {metrics['precision']:.3f}, recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}.")
    st.write(f"Interval bootstrap 95% ROC-AUC {metrics['auc_low']:.3f} hingga {metrics['auc_high']:.3f}.")

