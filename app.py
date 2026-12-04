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
ACCENT = "#137657"
MUTED_BAR = "#9eafa1"
STATUS_COLORS = {"Aktif": "#58876f", "Dibatalkan": "#bf6958", "Dijeda": "#b6a264"}
PAGE_ICONS = {
    "Ringkasan": "dashboard",
    "Simulasi": "calculate",
    "Antrean tinjauan": "fact_check",
    "Evaluasi model": "query_stats",
    "Dataset": "database",
}
PAGE_ICONS = {
    "Ringkasan": "dashboard",
    "Simulasi": "tune",
    "Antrean tinjauan": "inbox",
    "Evaluasi model": "analytics",
    "Dataset": "database",
}

st.set_page_config(page_title="Manajemen Churn | Grup 8", layout="wide")
st.html("""
<style>
:root {
    color-scheme: light;
    --ink: #183029;
    --muted: #536961;
    --canvas: #f3f6f1;
    --line: #dce6dc;
    --leaf: #006447;
    --clay: #a84334;
    --forest: #132b23;
}
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"], [data-testid="stAppHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
    max-width: 88rem;
    padding: 3.2rem clamp(1rem, 3.35vw, 3.45rem) 2.2rem;
}
[data-testid="stSidebar"] {
    background: radial-gradient(ellipse at 0 10%, #1d4135 0%, transparent 54%), var(--forest);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .35rem; }
[data-testid="stSidebarUserContent"] { padding-inline: 1.1rem; }
.sidebar-brand { display: flex; align-items: center; gap: .78rem; padding: .15rem 0 1.45rem; }
.sidebar-mark {
    display: grid; place-items: center; width: 2.5rem; height: 2.5rem;
    flex-shrink: 0; border-radius: .82rem; background: #d3eaaf; color: #19372a;
    box-shadow: inset 0 0 0 1px #f5ffe1;
}
.sidebar-brand b { display: block; color: #f5f9f4; font-size: 1.02rem; font-weight: 800; }
.sidebar-brand small { display: block; color: #b6cbbc; font-size: .73rem; }
.material-glyph {
    font-family: "Material Symbols Rounded";
    font-weight: 400;
    font-style: normal;
    font-size: 1.28rem;
    line-height: 1;
    font-feature-settings: "liga";
    -webkit-font-feature-settings: "liga";
    white-space: nowrap;
    overflow: hidden;
    display: inline-block;
    max-width: 1.3rem;
}
.nav-label { padding: 0 .65rem; color: #b4cbbd; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 750; }
[data-testid="stSidebar"] .st-key-dashboard_page { width: 100%; }
.st-key-dashboard_page [role="radiogroup"] { gap: .16rem; }
.st-key-dashboard_page [role="radiogroup"] > div { width: 100%; }
.st-key-dashboard_page [data-testid="stRadioOption"] {
    position: relative; min-height: 2.75rem; margin: 0; width: 100%;
    border: 1px solid transparent; border-radius: .65rem; padding: .42rem .7rem;
}
.st-key-dashboard_page [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
.st-key-dashboard_page [data-testid="stRadioOption"]:hover { background: #214337; }
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:checked) {
    background: #284a3b; border-color: #395e4d;
}
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:focus-visible) {
    outline: 2px solid #d3eaaf; outline-offset: 2px;
}
.st-key-dashboard_page [data-testid="stRadioOption"] p {
    color: #e8f2eb; font-size: .87rem; display: flex; gap: .55rem; align-items: center;
}
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:checked) p { color: #e5f4cf; font-weight: 800; }
.sidebar-context {
    border-top: 1px solid #385448; color: #b8cbbf;
    margin-top: 1.05rem; padding: .92rem 0 0; font-size: .75rem;
}
.sidebar-context strong { color: #edf6eb; display: block; margin-bottom: .15rem; font-size: .78rem; }
.page-heading h1 {
    color: var(--ink); font-size: clamp(1.75rem, 3.8vw, 2.65rem);
    font-weight: 800; letter-spacing: -.052em; margin: 0; padding: 0;
}
.page-heading p { color: var(--muted); margin: .3rem 0 0; font-size: .91rem; }
.st-key-overview_header {
    border: 1px solid #dbe7d6;
    border-radius: 1.18rem;
    padding: clamp(1rem, 2.25vw, 1.65rem);
    background:
        radial-gradient(ellipse at 89% 15%, #dcebcf 0%, transparent 54%),
        linear-gradient(122deg, #fcfefa 0%, #f0f7e9 100%);
}
.st-key-overview_header .page-heading p { max-width: 37rem; }
.st-key-overview_header [data-testid="stColumn"] > div > div { gap: .56rem; }
.snapshot-label {
    display: inline-flex; align-items: center; gap: .38rem; color: #396449;
    font-weight: 800; font-size: .72rem; margin-bottom: .48rem;
}
.snapshot-label .material-glyph { font-size: .98rem; }
.st-key-overview_header [data-testid="stButton"] { display: flex; justify-content: flex-end; width: 100%; }
.st-key-overview_header [data-testid="stElementContainer"]:has([data-testid="stButton"]) { width: 100%; }
.summary-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .85rem; }
.summary-kpi {
    min-width: 0; background: #fff; border: 1px solid var(--line);
    border-radius: .95rem; padding: .9rem 1rem .88rem;
    box-shadow: 0 2px 5px #1d3b2607;
}
.kpi-top { display: flex; align-items: center; gap: .55rem; min-height: 1.9rem; }
.kpi-icon {
    display: grid; place-items: center; width: 1.92rem; height: 1.92rem;
    flex-shrink: 0; border-radius: .55rem; color: #246045; background: #e9f2e2;
}
.kpi-icon .material-glyph { font-size: 1.08rem; }
.summary-kpi .kpi-label { color: var(--muted); font-size: .74rem; font-weight: 800; line-height: 1.15; }
.summary-kpi strong {
    display: block; color: var(--ink); font-size: clamp(1.68rem, 3vw, 2.25rem);
    font-variant-numeric: tabular-nums; letter-spacing: -.055em; margin: .47rem 0 .15rem;
    line-height: 1;
}
.summary-kpi small { display: block; color: var(--muted); font-size: .71rem; margin-top: .3rem; }
.summary-kpi.kpi-warm .kpi-icon { background: #f8ebe6; color: #9a3c2d; }
.summary-kpi.kpi-warm strong { color: var(--clay); }
.panel-heading h2, .stMain h3 {
    margin: 0; padding: 0; color: var(--ink); font-size: 1.13rem;
    font-weight: 800; letter-spacing: -.028em; line-height: 1.32;
}
.panel-heading p { color: var(--muted); margin: .28rem 0 0; font-size: .79rem; }
:is(.st-key-performance, .st-key-distribution, .st-key-recent_queue, .st-key-prediction_panel,
    .st-key-queue_results, .st-key-queue_update, .st-key-matrix, .st-key-evaluation_notes,
    .st-key-country, .st-key-methods) {
    background: #fff; border: 1px solid var(--line); border-radius: 1rem;
    padding: clamp(.96rem, 1.5vw, 1.25rem);
    box-shadow: 0 2px 7px #1d3b2608;
}
[data-testid="stForm"] {
    background: #fff; border-color: var(--line); border-radius: 1rem;
}
.st-key-performance, .st-key-distribution { min-height: 21.9rem; }
.chart-note {
    border-top: 1px solid #e8eee6; padding-top: .56rem;
    color: var(--muted); font-size: .73rem; display: flex; align-items: center; gap: .45rem;
}
.baseline-dash { display: inline-block; width: 1.15rem; flex-shrink: 0; border-top: 2px dashed #849184; }
.status-legend { margin: 0; padding: 0; list-style: none; display: grid; gap: .35rem; }
.status-legend li {
    display: grid; grid-template-columns: auto 1fr auto auto; gap: .47rem;
    align-items: center; color: var(--muted); font-size: .76rem;
}
.legend-swatch { width: .61rem; height: .61rem; border-radius: .22rem; }
.legend-count { color: var(--ink); font-weight: 800; font-variant-numeric: tabular-nums; }
.legend-share { min-width: 3.4rem; text-align: right; font-variant-numeric: tabular-nums; }
.queue-empty {
    display: flex; align-items: center; gap: .82rem; min-height: 4rem;
    background: #f3f7f0; border: 1px solid #e4ede0; border-radius: .75rem; padding: .8rem .94rem;
}
.queue-empty .kpi-icon { width: 2.25rem; height: 2.25rem; }
.queue-empty b, .queue-empty small { display: block; }
.queue-empty b { color: var(--ink); font-size: .82rem; margin-bottom: .12rem; }
.queue-empty small { color: var(--muted); font-size: .77rem; }
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
    font-weight: 790; border-radius: .7rem;
}
[data-testid="stBaseButton-primary"] { box-shadow: 0 2px 4px #16392a1c; }
[data-testid="stBaseButton-primary"]:focus-visible, [data-testid="stBaseButton-secondary"]:focus-visible {
    outline: 2px solid #127a57; outline-offset: 3px;
}
.score-track { position: relative; height: 10px; border-radius: 10px; background: #eaf0e8; margin: .85rem 0 .5rem; }
.score-fill { height: 100%; background: var(--leaf); border-radius: 10px; }
.score-mark { position: absolute; top: -4px; height: 18px; border-left: 2px solid #475a4d; }
.score-axis { display: flex; justify-content: space-between; color: var(--muted); font-size: .76rem; }
@media (max-width: 780px) {
    .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem; }
    .summary-kpi { padding: .78rem; }
    .st-key-overview_header [data-testid="stButton"] { justify-content: flex-start; }
    .st-key-performance, .st-key-distribution { min-height: 0; }
}
@media (max-width: 375px) {
    .summary-kpi { padding-inline: .63rem; }
    .kpi-top { gap: .35rem; }
    .summary-kpi strong { font-size: 1.5rem; }
    .summary-kpi small { font-size: .68rem; overflow-wrap: anywhere; }
}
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

def chart_theme(chart):
    return chart.configure(
        background="transparent", font="Manrope", padding=2,
    ).configure_view(stroke=None).configure_axis(
        domain=False, ticks=False, gridColor="#e8eee8", labelColor="#4c6359",
        titleColor="#4c6359", labelPadding=8, labelFontSize=11, titleFontSize=11,
    )


def comparison_chart(rows):
    comparison = pd.DataFrame(rows).rename(columns={"AUC_Test": "ROC-AUC uji"})
    comparison["Nilai"] = comparison["ROC-AUC uji"].map(lambda score: f"{score:.3f}".replace(".", ","))
    models = ["Random Forest", "Dummy (baseline)", "KNN", "Logistic Regression"]
    base = alt.Chart(comparison).encode(
        y=alt.Y("Model:N", sort=models, title=None, axis=alt.Axis(labelLimit=128, grid=False)),
        x=alt.X(
            "ROC-AUC uji:Q", title=None, scale=alt.Scale(domain=[0, 1]),
            axis=alt.Axis(values=[0, .25, .5, .75, 1], grid=True,
                          labelExpr="replace(format(datum.value, '.2f'), '.', ',')"),
        ),
        tooltip=["Model:N", alt.Tooltip("Nilai:N", title="ROC-AUC uji")],
    )
    bars = base.mark_bar(cornerRadiusEnd=5, size=23).encode(
        color=alt.condition(alt.datum.Model == "Random Forest", alt.value(ACCENT),
                            alt.value(MUTED_BAR))
    )
    labels = base.mark_text(align="left", dx=8, color="#213d32", fontWeight="bold").encode(
        text="Nilai:N"
    )
    baseline = alt.Chart(pd.DataFrame({"baseline": [0.5]})).mark_rule(
        strokeDash=[4, 4], color="#4f6c5c", strokeWidth=1.25
    ).encode(x="baseline:Q")
    return chart_theme((bars + baseline + labels).properties(height=201))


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
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#edf4ed", "#126a4d"]), legend=None)
    )
    labels = base.mark_text(fontSize=21, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > 140, alt.value("#ffffff"), alt.value("#183029")),
    )
    return chart_theme((tiles + labels).properties(height=219))


def country_chart():
    countries = pd.DataFrame({
        "Negara": ["India", "Pakistan", "Jerman", "AS", "Kanada", "Britania Raya"],
        "Dibatalkan": [95, 93, 88, 75, 72, 70],
        "Pelanggan": [324, 332, 360, 319, 315, 350],
    })
    countries["Proporsi churn"] = countries["Dibatalkan"] / countries["Pelanggan"]
    chart = alt.Chart(countries).mark_bar(color=ACCENT, cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Proporsi churn:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Negara:N", sort="-x", title=None),
        tooltip=["Negara:N", "Dibatalkan:Q", "Pelanggan:Q", alt.Tooltip("Proporsi churn:Q", format=".1%")],
    ).properties(height=208)
    return chart_theme(chart)


def status_chart():
    rows = pd.DataFrame(STATUS_COUNTS.items(), columns=["Status", "Pelanggan"])
    rows["Bagian"] = rows["Pelanggan"] / rows["Pelanggan"].sum()
    tone = alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))
    chart = alt.Chart(rows).mark_arc(
        innerRadius=52, outerRadius=72, stroke="#fff", strokeWidth=3, cornerRadius=5,
    ).encode(
        theta=alt.Theta("Pelanggan:Q", stack=True),
        color=alt.Color("Status:N", scale=tone, legend=None),
        order=alt.Order("Pelanggan:Q", sort="descending"),
        tooltip=["Status:N", alt.Tooltip("Pelanggan:Q", format=",d"),
                 alt.Tooltip("Bagian:Q", format=".2%")],
    )
    canceled_share = STATUS_COUNTS["Dibatalkan"] / sum(STATUS_COUNTS.values())
    center = alt.Chart(pd.DataFrame({"Bagian": [f"{canceled_share:.2%}".replace(".", ",")]}))
    amount = center.mark_text(dy=-5, fontSize=22, fontWeight="bold", color="#183029").encode(text="Bagian:N")
    label = center.mark_text(dy=15, fontSize=11, color="#536961", text="dibatalkan")
    return chart_theme((chart + amount + label).properties(height=151))


def page_title(title, detail):
    st.html(f'<header class="page-heading"><h1>{title}</h1><p>{detail}</p></header>')


def panel_title(title, detail):
    st.html(f'<header class="panel-heading"><h2>{title}</h2><p>{detail}</p></header>')


def icon(name):
    return f'<span class="material-glyph" aria-hidden="true">{name}</span>'


def navigate_to(page_name):
    st.session_state["dashboard_page"] = page_name


def empty_queue():
    st.html(f"""
    <div class="queue-empty">
        <span class="kpi-icon">{icon("inbox")}</span>
        <div><b>Antrean masih kosong</b>
        <small>Profil yang ditambahkan dari Simulasi akan muncul di sini.</small></div>
    </div>
    """)


def queue_table(entries):
    if not entries:
        empty_queue()
        return
    st.dataframe(
        pd.DataFrame(entries)[["Profil", "Negara", "Skor", "Prediksi", "Status"]],
        hide_index=True,
        width="stretch",
        column_config={"Skor": st.column_config.NumberColumn(format="%.3f")},
    )


def show_overview(entries):
    with st.container(key="overview_header"):
        intro, action = st.columns([3, 1.25], vertical_alignment="center")
        with intro:
            st.html(f'<div class="snapshot-label">{icon("calendar_today")} Snapshot {reference:%d/%m/%Y}</div>')
            page_title("Ringkasan churn", "Pantau status pelanggan, bandingkan model, dan tinjau profil simulasi.")
        action.button("Mulai simulasi", type="primary", on_click=navigate_to, args=("Simulasi",))
    active = sum(entry["Status"] != "Selesai" for entry in entries)
    count = sum(STATUS_COUNTS.values())
    canceled = STATUS_COUNTS["Dibatalkan"]
    canceled_share = f"{canceled / count:.2%}".replace(".", ",")
    items = [
        ("group", "Pelanggan", f"{count:,}".replace(",", "."), "Dataset sintetis", ""),
        ("person_off", "Dibatalkan", str(canceled), f"{canceled_share} dari dataset", " kpi-warm"),
        ("monitoring", "ROC-AUC uji", f"{artifact['test_auc']:.3f}".replace(".", ","), artifact["model_name"], ""),
        ("playlist_add_check", "Antrean aktif", str(active), "Profil contoh di sesi ini", ""),
    ]
    cards = "".join(
        f'<div class="summary-kpi{tone}"><div class="kpi-top">'
        f'<span class="kpi-icon">{icon(symbol)}</span><span class="kpi-label">{title}</span></div>'
        f'<strong>{value}</strong><small>{detail}</small></div>'
        for symbol, title, value, detail, tone in items
    )
    st.html(f'<section class="summary-grid" aria-label="Metrik ringkasan">{cards}</section>')
    model_panel, distribution_panel = st.columns([1.6, 1], gap="medium")
    with model_panel, st.container(key="performance"):
        panel_title("Performa model", "Perbandingan ROC-AUC pada data uji")
        st.altair_chart(comparison_chart(artifact["comparison"]), width="stretch", theme=None)
        st.html('<div class="chart-note"><span class="baseline-dash" aria-hidden="true"></span>Baseline acak · 0,50</div>')
    with distribution_panel, st.container(key="distribution"):
        panel_title("Status langganan", "Distribusi pelanggan dalam dataset")
        st.altair_chart(status_chart(), width="stretch", theme=None)
        legend = []
        for status, total in STATUS_COUNTS.items():
            formatted_total = f"{total:,}".replace(",", ".")
            share = f"{total / count:.2%}".replace(".", ",")
            legend.append(
                f'<li><span class="legend-swatch" style="background:{STATUS_COLORS[status]}" aria-hidden="true"></span>'
                f'<span>{status}</span><span class="legend-count">{formatted_total}</span>'
                f'<span class="legend-share">{share}</span></li>'
            )
        st.html(f'<ul class="status-legend">{"".join(legend)}</ul>')
    with st.container(key="recent_queue"):
        panel_title("Antrean terbaru", "Lima profil terakhir yang ditambahkan pada sesi ini")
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

    with result_panel, st.container(key="prediction_panel"):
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
        with st.container(key="queue_results"):
            empty_queue()
            st.button("Mulai simulasi", type="primary", on_click=navigate_to, args=("Simulasi",))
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

    with st.container(key="queue_update"):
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
    with matrix, st.container(key="matrix"):
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(artifact["test_confusion"]), width="stretch", theme=None)
        st.caption("Data uji pada ambang 0,50.")
    with notes, st.container(key="evaluation_notes"):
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
    with eda, st.container(key="country"):
        st.subheader("Churn menurut negara")
        st.altair_chart(country_chart(), width="stretch", theme=None)
        st.caption("Perbedaan deskriptif. Uji chi-square untuk negara memberi p = 0,058.")
        st.write("Tidak ada nilai kosong atau baris duplikat. 186 harga satuan melewati batas atas IQR dan dipertahankan karena tidak ada bukti salah catat.")
        st.write("Korelasi Pearson terhadap churn pada lima fitur numerik awal berkisar dari −0,024 sampai 0,037.")
    with method, st.container(key="methods"):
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
    st.html(f"""
    <div class="sidebar-brand">
        <span class="sidebar-mark">{icon("monitoring")}</span>
        <div><b>Manajemen Churn</b><small>Grup 8 · IS389</small></div>
    </div>
    """)
    st.html('<div class="nav-label">Analitik pelanggan</div>')
    page = st.radio(
        "Navigasi dashboard",
        PAGE_ICONS,
        format_func=lambda page_name: f":material/{PAGE_ICONS[page_name]}: {page_name}",
        label_visibility="collapsed",
        key="dashboard_page",
    )
    st.html('<div class="sidebar-context"><strong>Demo akademik</strong>Data e-commerce sintetis</div>')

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
