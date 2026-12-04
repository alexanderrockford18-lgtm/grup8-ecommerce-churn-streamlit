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
STATUS_COUNTS = {"Aktif": 1204, "Dibatalkan": 493, "Dijeda": 303}
QUEUE_STATES = ("Baru", "Ditinjau", "Selesai")
ACCENT = "#bb4b30"
MUTED_BAR = "#b3ada5"

st.set_page_config(page_title="Manajemen Churn | Grup 8", layout="wide")
st.html("""
<style>
:root { color-scheme: light; }
.stApp { background: #f7f6f3; color: #292824; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 84rem; padding-top: 2.7rem; }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e9e5df; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .25rem; }
.sidebar-brand { display: flex; align-items: center; gap: .65rem; padding: .1rem 0 1.15rem; }
.sidebar-icon { display: grid; place-items: center; width: 2rem; height: 2rem; flex-shrink: 0; border-radius: .45rem; background: #f6e1d8; color: #9b3b24; font-size: .72rem; font-weight: 800; }
.sidebar-brand b { display: block; color: #252421; font-size: .94rem; }
.sidebar-brand small { display: block; color: #706961; font-size: .72rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius: .5rem; padding: .35rem .45rem; margin: .05rem 0; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background: #f9ebe5; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p { font-weight: 690; color: #8e321e; }
.dashboard-hero {
    padding: .3rem 0 .32rem;
}
.dashboard-hero p { margin: 0; color: #625d55; font-size: .93rem; }
.dashboard-hero h1 { color: #252421; font-size: clamp(1.75rem, 3.6vw, 2.6rem); letter-spacing: -.047em; margin: 0 0 .3rem; padding: 0; }
.summary-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .75rem; }
.summary-kpi { min-width: 0; background: #fff; border: 1px solid #e9e5df; border-radius: .8rem; padding: .8rem .95rem; }
.summary-kpi span { display: block; font-size: .76rem; color: #625d55; font-weight: 650; }
.summary-kpi strong { display: block; font-size: clamp(1.3rem, 2.5vw, 1.9rem); letter-spacing: -.04em; margin: .17rem 0; line-height: 1.2; }
.summary-kpi small { display: block; color: #625d55; font-size: .73rem; }
.summary-kpi:nth-child(2) strong { color: #a44129; }
@media (max-width: 720px) { .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .6rem; } }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stForm"] { background: #fff; border-color: #e9e5df; border-radius: .8rem; }
.score-track { position: relative; height: 12px; border-radius: 10px; background: #eee9e2; margin: 1.1rem 0 .55rem; }
.score-fill { height: 100%; background: #bb4b30; border-radius: 10px; }
.score-mark { position: absolute; top: -4px; height: 20px; border-left: 2px solid #433c34; }
.score-axis { display: flex; justify-content: space-between; color: #625d55; font-size: .8rem; }
</style>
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
        color=alt.condition(alt.datum.Model == "Random Forest", alt.value(ACCENT),
                            alt.value(MUTED_BAR))
    )
    labels = base.mark_text(align="left", dx=7, color="#3d3833", fontWeight="bold").encode(
        text=alt.Text("ROC-AUC uji:Q", format=".3f")
    )
    baseline = alt.Chart(pd.DataFrame({"baseline": [0.5]})).mark_rule(
        strokeDash=[5, 4], color="#5d544a", strokeWidth=1.5
    ).encode(x="baseline:Q")
    return (bars + baseline + labels).properties(height=208).configure_view(stroke=None)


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
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#f9ede6", "#a7432a"]), legend=None)
    )
    labels = base.mark_text(fontSize=21, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > 140, alt.value("#ffffff"), alt.value("#38322d")),
    )
    return (tiles + labels).properties(height=190).configure_view(stroke=None)


def country_chart():
    countries = pd.DataFrame({
        "Negara": ["India", "Pakistan", "Jerman", "AS", "Kanada", "Britania Raya"],
        "Dibatalkan": [95, 93, 88, 75, 72, 70],
        "Pelanggan": [324, 332, 360, 319, 315, 350],
    })
    countries["Proporsi churn"] = countries["Dibatalkan"] / countries["Pelanggan"]
    return alt.Chart(countries).mark_bar(color=ACCENT, cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Proporsi churn:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Negara:N", sort="-x", title=None),
        tooltip=["Negara:N", "Dibatalkan:Q", "Pelanggan:Q", alt.Tooltip("Proporsi churn:Q", format=".1%")],
    ).properties(height=190).configure_view(stroke=None)


def status_chart():
    rows = pd.DataFrame(STATUS_COUNTS.items(), columns=["Status", "Pelanggan"])
    rows["Bagian"] = rows["Pelanggan"] / rows["Pelanggan"].sum()
    tone = alt.Scale(domain=list(STATUS_COUNTS), range=["#a7aaa2", ACCENT, "#eac7b7"])
    chart = alt.Chart(rows).mark_arc(innerRadius=52, outerRadius=82, stroke="#fff", strokeWidth=3).encode(
        theta=alt.Theta("Pelanggan:Q", stack=True),
        color=alt.Color("Status:N", scale=tone, legend=None),
        order=alt.Order("Pelanggan:Q", sort="descending"),
        tooltip=["Status:N", alt.Tooltip("Pelanggan:Q", format=",d"),
                 alt.Tooltip("Bagian:Q", format=".2%")],
    )
    center = alt.Chart(pd.DataFrame({"Jumlah": [rows["Pelanggan"].sum()]})).mark_text(
        fontSize=22, fontWeight="bold", color="#292824",
    ).encode(text=alt.Text("Jumlah:Q", format=",d"))
    return (chart + center).properties(height=201).configure_view(stroke=None)


def page_title(title, detail):
    st.html(f"""
    <header class="dashboard-hero"><h1>{title}</h1><p>{detail}</p></header>
    """)


def queue_table(entries):
    if not entries:
        st.info("Antrean masih kosong. Buka Simulasi untuk menghitung skor dan menambahkan profil.")
        return
    st.dataframe(
        pd.DataFrame(entries)[["Profil", "Negara", "Skor", "Prediksi", "Status"]],
        hide_index=True,
        width="stretch",
        column_config={"Skor": st.column_config.NumberColumn(format="%.3f")},
    )


def show_overview(entries):
    page_title("Ringkasan churn", "Data sintetis e-commerce, evaluasi model, dan pemantauan antrean tinjauan.")
    active = sum(entry["Status"] != "Selesai" for entry in entries)
    count = sum(STATUS_COUNTS.values())
    items = [
        ("Pelanggan", f"{count:,}".replace(",", "."), "Dataset sintetis"),
        ("Status dibatalkan", str(STATUS_COUNTS["Dibatalkan"]), "24,65% dari dataset"),
        ("ROC-AUC uji", f"{artifact['test_auc']:.3f}".replace(".", ","), artifact["model_name"]),
        ("Antrean aktif", str(active), "Profil contoh di sesi ini"),
    ]
    cards = "".join(
        f'<div class="summary-kpi"><span>{title}</span><strong>{value}</strong><small>{detail}</small></div>'
        for title, value, detail in items
    )
    st.html(f'<section class="summary-grid" aria-label="Metrik ringkasan">{cards}</section>')
    model_panel, distribution_panel = st.columns([1.6, 1], gap="medium")
    with model_panel, st.container(border=True):
        st.subheader("Perbandingan ROC-AUC uji")
        st.altair_chart(comparison_chart(artifact["comparison"]), width="stretch")
        st.caption("Garis putus-putus menandai baseline 0,50.")
    with distribution_panel, st.container(border=True):
        st.subheader("Status langganan")
        st.altair_chart(status_chart(), width="stretch")
        st.caption("Aktif 1.204 · Dibatalkan 493 · Dijeda 303")
    with st.container(border=True):
        st.subheader("Antrean terbaru")
        queue_table(list(reversed(entries[-5:])))


def show_simulation(entries):
    page_title("Simulasi churn", f"Masukkan profil dan transaksi pada snapshot {reference:%d/%m/%Y}.")
    form_panel, result_panel = st.columns([1.6, 1], gap="medium")
    with form_panel, st.form("customer"):
        profile, order = st.columns(2)
        with profile:
            st.subheader("Profil pelanggan")
            age = number("Usia", "age", True)
            country = st.selectbox("Negara", choices["country"])
            gender = st.selectbox("Jenis kelamin", choices["gender"])
            preferred = st.selectbox("Kategori favorit", choices["preferred_category"])
            frequency = number("Frekuensi pembelian", "purchase_frequency", True)
        with order:
            st.subheader("Transaksi")
            category = st.selectbox("Kategori pesanan", choices["category"])
            price = number("Harga satuan", "unit_price", False)
            quantity = number("Jumlah barang", "quantity", True)
            tenure = number("Lama berlangganan saat pesanan (hari)", "tenure_days", True)
            recency = number("Hari sejak pembelian terakhir", "days_since_last_purchase", True)
        submitted = st.form_submit_button("Hitung skor", type="primary", width="stretch")

    threshold = float(artifact["threshold"])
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
        st.session_state["prediction"] = {
            "Negara": country,
            "Kategori": category,
            "Skor": score,
            "Prediksi": "Churn" if round(score, 12) >= threshold else "Tidak churn",
        }
        st.session_state["queued_prediction"] = None

    with result_panel, st.container(border=True):
        st.subheader("Hasil prediksi")
        prediction = st.session_state.get("prediction")
        if prediction is None:
            st.write("Pilih Hitung skor untuk menjalankan model pada profil yang ditampilkan.")
            return
        score = prediction["Skor"]
        score_col, label_col = st.columns(2)
        score_col.metric("Skor model", f"{score:.3f}")
        label_col.metric("Kelas prediksi", prediction["Prediksi"])
        st.html(f"""
        <div class="score-track" role="img" aria-label="Skor {score:.3f} pada skala 0 hingga 1, ambang {threshold:.2f}.">
            <div class="score-fill" style="width:{score:.1%}"></div>
            <div class="score-mark" style="left:{threshold:.1%}"></div>
        </div>
        <div class="score-axis"><span>0</span><span>Ambang {threshold:.2f}</span><span>1</span></div>
        """)
        st.caption("Skor model belum dikalibrasi sebagai probabilitas. Gunakan untuk simulasi akademik.")
        profile_id = st.session_state.get("queued_prediction")
        if profile_id is None and st.button("Tambahkan ke antrean", type="primary", width="stretch"):
            profile_id = f"SIM-{len(entries) + 1:03}"
            entries.append({"Profil": profile_id, **prediction, "Status": QUEUE_STATES[0]})
            st.session_state["queued_prediction"] = profile_id
        if profile_id is not None:
            st.success(f"Profil {profile_id} tersimpan di antrean tinjauan.")


def show_queue(entries):
    page_title("Antrean tinjauan", "Kelola profil contoh dan status tindak lanjut selama sesi ini.")
    if not entries:
        queue_table(entries)
        return
    records = pd.DataFrame(entries)
    search_col, filter_col = st.columns([1.5, 1])
    query = search_col.text_input("Cari ID profil atau negara").strip()
    status = filter_col.selectbox("Filter status", ["Semua status", *QUEUE_STATES])
    shown = records
    if query:
        matches = shown["Profil"].str.contains(query, case=False, regex=False) | shown["Negara"].str.contains(
            query, case=False, regex=False,
        )
        shown = shown.loc[matches]
    if status != "Semua status":
        shown = shown.loc[shown["Status"].eq(status)]
    if shown.empty:
        st.info("Tidak ada profil yang cocok dengan filter.")
    else:
        st.dataframe(
            shown, hide_index=True, width="stretch",
            column_order=["Profil", "Negara", "Kategori", "Skor", "Prediksi", "Status"],
            column_config={"Skor": st.column_config.NumberColumn(format="%.3f")},
        )
        st.download_button(
            "Ekspor hasil filter ke CSV", shown.to_csv(index=False), "antrean-churn-grup8.csv",
            "text/csv", on_click="ignore",
        )

    with st.container(border=True):
        st.subheader("Perbarui status")
        id_col, status_col = st.columns(2)
        selected = id_col.selectbox("Profil", records["Profil"].tolist())
        entry = next(item for item in entries if item["Profil"] == selected)
        next_status = status_col.selectbox(
            "Status tinjauan", QUEUE_STATES, index=QUEUE_STATES.index(entry["Status"]),
            key=f"status-{selected}",
        )
        if st.button("Simpan status", type="primary"):
            entry["Status"] = next_status
            st.session_state["status_updated"] = selected
            st.rerun()
        updated = st.session_state.pop("status_updated", None)
        if updated is not None:
            st.success(f"Status {updated} diperbarui.")


def show_evaluation():
    page_title("Evaluasi model", "Performa Random Forest pada 400 pelanggan uji dan diagnosis overfit.")
    metrics = artifact["test_metrics"]
    precision, recall, f1 = st.columns(3)
    precision.metric("Precision", f"{metrics['precision']:.1%}")
    recall.metric("Recall", f"{metrics['recall']:.1%}")
    f1.metric("F1", f"{metrics['f1']:.3f}")
    matrix, notes = st.columns([1.2, 1], gap="medium")
    with matrix, st.container(border=True):
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(artifact["test_confusion"]), width="stretch")
        st.caption("Data uji pada ambang 0,50.")
    with notes, st.container(border=True):
        st.subheader("Interpretasi hasil")
        st.write(f"Interval bootstrap 95% ROC-AUC **{metrics['auc_low']:.3f}–{metrics['auc_high']:.3f}**.")
        st.write("KNN dan Random Forest mencapai ROC-AUC latih 1,000, lalu turun menjadi 0,496 dan 0,551 pada uji.")
        st.write("Ambang 0,16 menangkap 99 kasus churn dan menandai 298 pelanggan yang tidak churn. Pada ambang 0,50, model menandai 46 dari 400 pelanggan.")
    if DIAGNOSTICS_PATH.is_file():
        with st.expander("Grafik diagnostik dari notebook"), ZipFile(DIAGNOSTICS_PATH) as charts:
            st.image(charts.read("roc.png"), caption="Perbandingan ROC-AUC latih dan uji serta kurva ROC.")
            st.image(charts.read("learning-curves.png"), caption="Learning curve dari validasi silang.")
            st.image(charts.read("permutation-importance.png"), caption="Sensitivitas ROC-AUC saat fitur diacak.")


def show_dataset():
    page_title("Dataset dan metode", "E-Commerce Churn Dataset 2025, 2.000 baris dan 17 kolom dari simulasi.")
    eda, method = st.columns([1.2, 1], gap="medium")
    with eda, st.container(border=True):
        st.subheader("Churn menurut negara")
        st.altair_chart(country_chart(), width="stretch")
        st.caption("Perbedaan deskriptif. Uji chi-square untuk negara memberi p = 0,058.")
        st.write("Tidak ada nilai kosong atau baris duplikat. 186 harga satuan melewati batas atas IQR dan dipertahankan karena tidak ada bukti salah catat.")
        st.write("Korelasi Pearson terhadap churn pada lima fitur numerik awal berkisar dari −0,024 sampai 0,037.")
    with method, st.container(border=True):
        st.subheader("Tujuan analisis dan metode")
        st.write("Proyek menguji apakah data profil dan transaksi dapat membedakan pelanggan dengan status langganan dibatalkan.")
        st.write("Pipeline memakai 12 fitur, one-hot encoding, dan standardisasi. Klasifikasi membandingkan Logistic Regression, KNN, dan Random Forest terhadap Dummy dengan split stratified 80:20 dan validasi silang 5 fold.")
        st.write("Kaggle juga mencantumkan segmentasi, peramalan penjualan, analisis keranjang belanja, dan demografi sebagai contoh penggunaan.")
        st.caption("Dataset diperbarui 23 Agustus 2025 (WIB) · Lisensi Apache 2.0")
        st.link_button("Buka sumber Kaggle", DATASET_URL)
    if DIAGNOSTICS_PATH.is_file():
        with st.expander("Grafik eksplorasi dari notebook"), ZipFile(DIAGNOSTICS_PATH) as charts:
            st.image(charts.read("status.png"), caption="Distribusi kelas asli dan target biner.")
            st.image(charts.read("correlation.png"), caption="Korelasi Pearson antarfitur numerik dan target.")
    st.caption("Data sintetis ini menggambarkan satu snapshot. Validasi retensi nyata memerlukan tanggal pembatalan dan data dari periode berikutnya.")


queue = st.session_state.setdefault("review_queue", [])
with st.sidebar:
    st.html("""
    <div class="sidebar-brand">
        <span class="sidebar-icon" aria-hidden="true">G8</span>
        <div><b>Manajemen Churn</b><small>IS389 Data Analysis</small></div>
    </div>
    """)
    page = st.radio(
        "Navigasi dashboard",
        ["Ringkasan", "Simulasi", "Antrean tinjauan", "Evaluasi model", "Dataset"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Demo akademik · Grup 8")

if page == "Ringkasan":
    show_overview(queue)
elif page == "Simulasi":
    show_simulation(queue)
elif page == "Antrean tinjauan":
    show_queue(queue)
elif page == "Evaluasi model":
    show_evaluation()
else:
    show_dataset()
