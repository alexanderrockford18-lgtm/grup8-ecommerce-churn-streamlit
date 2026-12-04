from pathlib import Path
from zipfile import ZipFile

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")
DIAGNOSTICS_PATH = Path(__file__).with_name("grafik_notebook.zip")
DATASET_URL = "https://www.kaggle.com/datasets/nabihazahid/e-commerce-customer-insights-and-churn-dataset"

st.set_page_config(page_title="Churn Pelanggan | Grup 8", layout="wide")
st.html("""
<style>
:root { color-scheme: light; }
.stApp { background: #f4f7f5; color: #172e2d; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 82rem; padding-top: 3.3rem; }
.dashboard-hero {
    padding: clamp(1.6rem, 3.5vw, 3rem);
    margin-bottom: 1rem; border-radius: 1.1rem;
    background: radial-gradient(ellipse at 98% 0%, #166b5d 0%, transparent 53%), #102f2e;
    color: #f2fff9;
}
.dashboard-hero p { margin: 0; color: #bde2d9; }
.dashboard-hero .course { font-size: .75rem; text-transform: uppercase; letter-spacing: .13em; font-weight: 650; }
.dashboard-hero h1 { color: #f2fff9; font-size: clamp(2rem, 4vw, 3.3rem); letter-spacing: -.045em; margin: .45rem 0 .65rem; padding: 0; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #d8e4df; padding: .8rem 1rem; border-radius: .8rem; }
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] > div {
    background: #fff; border-color: #d8e4df; border-radius: .9rem;
}
[data-testid="stWidgetLabel"] p { color: #24433d; }
div[data-testid="stFormSubmitButton"] button {
    background: #087563; border-color: #087563; color: #fff; font-weight: 650;
}
div[data-testid="stFormSubmitButton"] button:hover { background: #056050; border-color: #056050; }
.score-track { position: relative; height: 12px; border-radius: 10px; background: #dce9e3; margin: 1.1rem 0 .55rem; }
.score-fill { height: 100%; background: #087563; border-radius: 10px; }
.score-mark { position: absolute; top: -4px; height: 20px; border-left: 2px solid #173a34; }
.score-axis { display: flex; justify-content: space-between; color: #4f6761; font-size: .8rem; }
</style>
<section class="dashboard-hero">
  <p class="course">IS389 Data Analysis · Grup 8</p>
  <h1>Klasifikasi churn pelanggan</h1>
  <p>Simulasi klasifikasi pelanggan e-commerce dan evaluasi model pada data uji.</p>
</section>
""")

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

def comparison_chart(rows):
    comparison = pd.DataFrame(rows).rename(columns={"AUC_Test": "ROC-AUC uji"})
    models = ["Random Forest", "Dummy (baseline)", "KNN", "Logistic Regression"]
    base = alt.Chart(comparison).encode(
        y=alt.Y("Model:N", sort=models, title=None, axis=alt.Axis(labelLimit=150)),
        x=alt.X("ROC-AUC uji:Q", title="ROC-AUC uji", scale=alt.Scale(domain=[0, 1])),
        tooltip=["Model:N", alt.Tooltip("ROC-AUC uji:Q", format=".3f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=23).encode(
        color=alt.condition(alt.datum.Model == "Random Forest", alt.value("#087563"),
                            alt.value("#8ba6a0"))
    )
    labels = base.mark_text(align="left", dx=7, color="#173a34", fontWeight="bold").encode(
        text=alt.Text("ROC-AUC uji:Q", format=".3f")
    )
    baseline = alt.Chart(pd.DataFrame({"baseline": [0.5]})).mark_rule(
        strokeDash=[5, 4], color="#082d26", strokeWidth=1.5
    ).encode(x="baseline:Q")
    return (bars + baseline + labels).properties(height=174).configure_view(stroke=None)


def confusion_chart(counts):
    classes = ["Tidak churn", "Churn"]
    cells = pd.DataFrame([
        {"Aktual": actual, "Prediksi": predicted, "Jumlah": counts[i][j]}
        for i, actual in enumerate(classes)
        for j, predicted in enumerate(classes)
    ])
    base = alt.Chart(cells).encode(
        x=alt.X("Prediksi:N", sort=classes, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("Aktual:N", sort=classes),
        tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
    )
    tiles = base.mark_rect(stroke="#fff", strokeWidth=3, cornerRadius=5).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#e9f5f0", "#087563"]), legend=None)
    )
    labels = base.mark_text(fontSize=21, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > 140, alt.value("#ffffff"), alt.value("#173a34")),
    )
    return (tiles + labels).properties(height=190).configure_view(stroke=None)


def country_chart():
    countries = pd.DataFrame({
        "Negara": ["India", "Pakistan", "Jerman", "AS", "Kanada", "Britania Raya"],
        "Dibatalkan": [95, 93, 88, 75, 72, 70],
        "Pelanggan": [324, 332, 360, 319, 315, 350],
    })
    countries["Proporsi churn"] = countries["Dibatalkan"] / countries["Pelanggan"]
    return alt.Chart(countries).mark_bar(color="#087563", cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Proporsi churn:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Negara:N", sort="-x", title=None),
        tooltip=["Negara:N", "Dibatalkan:Q", "Pelanggan:Q", alt.Tooltip("Proporsi churn:Q", format=".1%")],
    ).properties(height=190).configure_view(stroke=None)


model_card, auc_card, rate_card = st.columns(3)
model_card.metric("Model demo", artifact["model_name"])
auc_card.metric("ROC-AUC uji", f"{artifact['test_auc']:.3f}")
rate_card.metric("Proporsi churn dataset", f"{artifact['base_rate']:.2%}")

form_panel, results_panel = st.columns([1.3, 1], gap="large")
with form_panel, st.form("customer"):
    st.subheader("Simulasi pelanggan")
    st.caption(f"Masukkan profil dan transaksi untuk snapshot {reference:%d/%m/%Y}.")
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
    submitted = st.form_submit_button("Hitung skor", type="primary", width="stretch")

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
    st.session_state["churn_score"] = float(artifact["model"].predict_proba(features)[0, 1])

score = st.session_state.get("churn_score")
threshold = float(artifact["threshold"])
metrics = artifact["test_metrics"]
with results_panel:
    with st.container(border=True):
        st.subheader("Hasil prediksi")
        if score is None:
            st.caption("Tekan Hitung skor untuk membaca hasil dari profil contoh.")
        else:
            label = "Churn" if round(score, 12) >= threshold else "Tidak churn"
            result, score_panel = st.columns(2)
            result.metric("Kelas prediksi", label)
            score_panel.metric("Skor model", f"{score:.3f}")
            st.html(f"""
            <div class="score-track" role="img" aria-label="Skor {score:.3f} di skala 0 hingga 1. Ambang {threshold:.2f}.">
                <div class="score-fill" style="width:{score:.1%}"></div>
                <div class="score-mark" style="left:{threshold:.1%}"></div>
            </div>
            <div class="score-axis"><span>0</span><span>Ambang {threshold:.2f}</span><span>1</span></div>
            """)
        st.caption("Skor belum dikalibrasi sebagai probabilitas. Model ini untuk demo akademik.")
    with st.container(border=True):
        st.subheader("Perbandingan model")
        st.altair_chart(comparison_chart(artifact["comparison"]), width="stretch")
        st.caption("Garis putus-putus menunjukkan ROC-AUC baseline 0,50.")

with st.expander("Lihat evaluasi Random Forest di data uji"):
    matrix_panel, metric_panel = st.columns([1.1, 1], gap="large")
    with matrix_panel:
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(artifact["test_confusion"]), width="stretch")
    with metric_panel:
        st.subheader("Metrik klasifikasi")
        st.write(f"Precision **{metrics['precision']:.1%}** · Recall **{metrics['recall']:.1%}** · F1 **{metrics['f1']:.3f}**")
        st.write(f"Interval bootstrap 95% ROC-AUC **{metrics['auc_low']:.3f}–{metrics['auc_high']:.3f}**.")
        st.caption(f"Hasil pada 400 pelanggan uji dengan ambang {threshold:.2f}.")
        st.write("KNN dan Random Forest mencapai ROC-AUC latih 1,000, lalu turun menjadi 0,496 dan 0,551 pada uji. Selisih ini menunjukkan overfit.")
        st.write("Ambang 0,16 menangkap 99 kasus churn dan menandai 298 pelanggan yang tidak churn. Pada ambang 0,50, model menandai 46 dari 400 pelanggan.")

with st.container(border=True):
    st.subheader("Tentang dataset")
    dataset_panel, use_panel = st.columns([1.1, 1], gap="large")
    with dataset_panel:
        st.write("Data sintetis dari simulasi e-commerce, terdiri dari 2.000 baris pelanggan dan pesanan dengan 17 kolom.")
        distribution = pd.DataFrame({
            "Status": ["Aktif", "Dibatalkan", "Dijeda"],
            "Pelanggan": [1204, 493, 303],
        })
        status_chart = alt.Chart(distribution).mark_bar(color="#087563", cornerRadiusEnd=4).encode(
            x=alt.X("Pelanggan:Q", title="Jumlah pelanggan"),
            y=alt.Y("Status:N", title=None, sort="-x", axis=alt.Axis(labelOverlap=False)),
            tooltip=["Status:N", "Pelanggan:Q"],
        ).properties(height=150).configure_view(stroke=None)
        st.altair_chart(status_chart, width="stretch")
    with use_panel:
        st.markdown("**Fokus proyek:** klasifikasi status langganan pada snapshot.")
        st.write("Kaggle juga mencantumkan segmentasi pelanggan, peramalan penjualan, analisis keranjang belanja, serta analisis demografi sebagai contoh penggunaan.")
        st.caption("Dataset diperbarui 23 Agustus 2025 (WIB) · Lisensi Apache 2.0")
        st.link_button("Lihat dataset di Kaggle", DATASET_URL)

with st.expander("Eksplorasi data dan cara model dilatih"):
    eda_panel, method_panel = st.columns([1.1, 1], gap="large")
    with eda_panel:
        st.subheader("Churn menurut negara")
        st.altair_chart(country_chart(), width="stretch")
        st.caption("Perbedaan ini bersifat deskriptif. Uji chi-square untuk negara memberi p = 0,058.")
        st.write("Tidak ada nilai kosong atau baris duplikat. 186 harga satuan melewati batas atas IQR dan dipertahankan karena tidak ada bukti salah catat.")
        st.write("Korelasi Pearson terhadap churn pada lima fitur numerik awal berkisar dari −0,024 sampai 0,037.")
    with method_panel:
        st.subheader("Metode dan batas penggunaan")
        st.write("Untuk tim retensi, proyek menguji apakah data profil dan transaksi dapat membedakan pelanggan dengan status langganan dibatalkan.")
        st.write("Pipeline memakai 12 fitur, one-hot encoding untuk kategori, dan standardisasi numerik. ID, status, nama produk, serta jumlah pembatalan dikeluarkan.")
        st.write("Klasifikasi membandingkan Logistic Regression, KNN, dan Random Forest dengan baseline Dummy. Split stratified 80:20 dan validasi silang 5 fold memisahkan penalaan dari evaluasi uji.")
        st.write("Data sintetis dalam satu snapshot belum mendukung keputusan kampanye nyata. Validasi berikutnya memerlukan tanggal pembatalan dan pengujian pada periode yang lebih baru.")

if DIAGNOSTICS_PATH.is_file():
    with st.expander("Lihat grafik analisis dari notebook"):
        diagnostic_tab, eda_tab = st.tabs(["Diagnostik model", "Eksplorasi data"])
        with ZipFile(DIAGNOSTICS_PATH) as charts:
            with diagnostic_tab:
                st.image(charts.read("roc.png"), caption="Perbandingan ROC-AUC latih dan uji serta kurva ROC.")
                st.image(charts.read("learning-curves.png"), caption="Learning curve dari validasi silang.")
                st.image(charts.read("permutation-importance.png"), caption="Sensitivitas ROC-AUC saat fitur diacak.")
            with eda_tab:
                st.image(charts.read("status.png"), caption="Distribusi kelas asli dan target biner.")
                st.image(charts.read("correlation.png"), caption="Korelasi Pearson antarfitur numerik dan target.")

st.caption("Alexander Rockford, Celine Claribel, Sutan Rangga")

