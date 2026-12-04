from datetime import datetime, timezone
from html import escape
from pathlib import Path
from zipfile import ZipFile

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st
from insights import show_order_trend
from workspace import (
    MAX_BATCH_ROWS, MAX_CSV_MB, NOTE_LIMIT, QUEUE_STATES, add_to_queue, batch_template, load_queue, prioritize_queue,
    queue_csv, score_batch, score_profiles,
)

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")
DIAGNOSTICS_PATH = Path(__file__).with_name("grafik_notebook.zip")
CSV_NAME = "E_Commerce_Customer_Insights_and_Churn_Dataset.csv"
DATASET_URL = "https://www.kaggle.com/datasets/nabihazahid/e-commerce-customer-insights-and-churn-dataset"
SUBSCRIPTION_STATES = {"active": "Aktif", "cancelled": "Dibatalkan", "paused": "Dijeda"}
ACCENT = "#5547cc"
STATUS_COLORS = {"Aktif": "#3e8979", "Dibatalkan": "#bc6355", "Dijeda": "#a37b31"}
PAGE_ICONS = {
    "Ringkasan": "dashboard",
    "Simulasi": "tune",
    "Skor batch": "upload_file",
    "Antrean tinjauan": "inbox",
    "Eksplorasi data": "travel_explore",
    "Evaluasi model": "analytics",
}

st.set_page_config(page_title="Churn Studio | Grup 8", page_icon=":material/monitoring:", layout="wide")
st.html("""
<style>
:root {
    color-scheme: light;
    --ink: #25213d;
    --muted: #615c77;
    --canvas: #f5f4fa;
    --line: #e4e0ee;
    --accent: #5547cc;
    --clay: #a84334;
    --sidebar: #211b39;
}
.stApp { background: var(--canvas); color: var(--ink); }
[data-testid="stHeader"], [data-testid="stAppHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
    max-width: 88rem;
    padding: 3.2rem clamp(1rem, 3.35vw, 3.45rem) 2.2rem;
}
[data-testid="stSidebar"] {
    background: radial-gradient(ellipse at 0 10%, #3a305d 0%, transparent 54%), var(--sidebar);
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: .35rem; }
[data-testid="stSidebarUserContent"] { padding-inline: 1.1rem; }
.sidebar-brand { display: flex; align-items: center; gap: .78rem; padding: .15rem 0 1.45rem; }
.sidebar-mark {
    display: grid; place-items: center; width: 2.5rem; height: 2.5rem;
    flex-shrink: 0; border-radius: .82rem; background: #dbd3ff; color: #35277b;
    box-shadow: inset 0 0 0 1px #f0ebff;
}
.sidebar-brand b { display: block; color: #f5f9f4; font-size: 1.02rem; font-weight: 800; }
.sidebar-brand small { display: block; color: #cbc2df; font-size: .73rem; }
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
.nav-label { padding: 0 .65rem; color: #cbc2df; font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 750; }
[data-testid="stSidebar"] .st-key-dashboard_page { width: 100%; }
.st-key-dashboard_page [role="radiogroup"] { gap: .16rem; }
.st-key-dashboard_page [role="radiogroup"] > div { width: 100%; }
.st-key-dashboard_page [data-testid="stRadioOption"] {
    position: relative; min-height: 2.75rem; margin: 0; width: 100%;
    border: 1px solid transparent; border-radius: .65rem; padding: .42rem .7rem;
}
.st-key-dashboard_page [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
.st-key-dashboard_page [data-testid="stRadioOption"]:hover { background: #372c57; }
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:checked) {
    background: #423371; border-color: #584880;
}
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:focus-visible) {
    outline: 2px solid #dbd3ff; outline-offset: 2px;
}
.st-key-dashboard_page [data-testid="stRadioOption"] p {
    color: #f0eafa; font-size: .87rem; display: flex; gap: .55rem; align-items: center;
}
.st-key-dashboard_page [data-testid="stRadioOption"]:has(input:checked) p { color: #fff; font-weight: 800; }
.sidebar-context {
    border-top: 1px solid #4d4167; color: #cbc2df;
    margin-top: 1.05rem; padding: .92rem 0 0; font-size: .75rem;
}
.sidebar-context strong { color: #f0eafa; display: block; margin-bottom: .15rem; font-size: .78rem; }
.page-heading h1 {
    color: var(--ink); font-size: clamp(1.75rem, 3.8vw, 2.65rem);
    font-weight: 800; letter-spacing: -.052em; margin: 0; padding: 0;
}
.page-heading p { color: var(--muted); margin: .3rem 0 0; font-size: .91rem; }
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
    flex-shrink: 0; border-radius: .55rem; color: #4e41a6; background: #eeebff;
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
:is(.st-key-recent_queue, .st-key-prediction_panel,
    .st-key-queue_results, .st-key-queue_update, .st-key-matrix, .st-key-evaluation_notes,
    .st-key-country, .st-key-methods) {
    background: #fff; border: 1px solid var(--line); border-radius: 1rem;
    padding: clamp(.96rem, 1.5vw, 1.25rem);
    box-shadow: 0 2px 7px #1d3b2608;
}
[data-testid="stForm"] {
    background: #fff; border-color: var(--line); border-radius: 1rem;
}
.insight-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 1rem; }
.insight-card {
    min-width: 0; background: #fff; border: 1px solid var(--line); border-radius: 1rem;
    padding: clamp(1rem, 2vw, 1.45rem); box-shadow: 0 2px 7px #251d4808;
}
.insight-card h2 { color: var(--ink); font-size: 1.1rem; margin: 0; padding: 0; font-weight: 800; }
.insight-card header p { color: var(--muted); font-size: .8rem; margin: .25rem 0 1.05rem; }
.model-rows { display: grid; gap: .64rem; }
.model-row { display: grid; grid-template-columns: minmax(6rem, 1fr) minmax(3rem, 1.2fr) 3rem; align-items: center; gap: .66rem; }
.model-label { color: var(--ink); font-weight: 650; font-size: .82rem; overflow-wrap: anywhere; }
.model-score { color: var(--ink); text-align: right; font-variant-numeric: tabular-nums; font-size: .85rem; }
.model-row:first-child .model-label, .model-row:first-child .model-score { color: #4839ad; font-weight: 850; }
.model-track { height: .43rem; border-radius: 3rem; background: #edeaf6; position: relative; }
.model-track::before { content: ""; position: absolute; inset: -.24rem auto -.24rem 50%; border-left: 1px solid #81788f; }
.model-marker {
    position: absolute; top: 50%; left: var(--position); transform: translate(-50%, -50%);
    width: .66rem; height: .66rem; border-radius: 50%; border: 1px solid white; background: #8c82ad;
}
.model-row:first-child .model-marker { background: var(--accent); width: .84rem; height: .84rem; }
.model-guide { margin-top: .85rem; }
.model-guide::before { content: ""; height: .85rem; border-left: 1px solid #81788f; }
.subscription-total { display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .55rem; margin: -.2rem 0 .7rem; }
.subscription-total strong { color: var(--ink); font-size: 1.9rem; font-weight: 850; letter-spacing: -.05em; line-height: 1; }
.subscription-total span { color: var(--muted); font-size: .8rem; }
.subscription-strip { display: flex; gap: 3px; height: .85rem; overflow: hidden; border-radius: .45rem; margin-bottom: 1rem; }
.subscription-strip span { min-width: 0; }
.chart-note {
    border-top: 1px solid #ece8f4; padding-top: .56rem;
    color: var(--muted); font-size: .73rem; display: flex; align-items: center; gap: .45rem;
}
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
    background: #f6f4fc; border: 1px solid var(--line); border-radius: .75rem; padding: .8rem .94rem;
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
    outline: 2px solid var(--accent); outline-offset: 3px;
}
.score-track { position: relative; height: 10px; border-radius: 10px; background: #ede9fa; margin: .85rem 0 .5rem; }
.score-fill { height: 100%; background: var(--accent); border-radius: 10px; }
.score-mark { position: absolute; top: -4px; height: 18px; border-left: 2px solid #475a4d; }
.score-axis { display: flex; justify-content: space-between; color: var(--muted); font-size: .76rem; }
.st-key-overview_header {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(ellipse at 90% 4%, #7666dc 0%, transparent 55%),
        linear-gradient(118deg, #261f56 0%, #3e327f 100%);
    border: 1px solid #4a3b94;
    border-radius: 1.18rem;
    padding: clamp(1.25rem, 3vw, 2.25rem);
}
.st-key-overview_header .page-heading h1 { color: #fff; }
.st-key-overview_header .page-heading p { color: #e1dcff; }
.st-key-overview_header .snapshot-label { color: #edeaff; }
.st-key-overview_header [data-testid="stBaseButton-primary"] {
    background: #fff; color: #35277b; border-color: #fff;
}
.st-key-overview_header [data-testid="stBaseButton-primary"]:hover { background: #ede9ff; }
.st-key-overview_header [data-testid="stBaseButton-secondary"] {
    background: #ffffff12; color: #fff; border-color: #d0c7ff91;
}
.st-key-overview_header [data-testid="stBaseButton-secondary"]:hover { background: #ffffff29; }
.st-key-overview_header button:focus-visible { outline-color: #fff; }
.st-key-batch_input, .st-key-batch_results, .st-key-explorer_filters {
    background: #fff; border: 1px solid var(--line); border-radius: 1rem;
    padding: clamp(.96rem, 1.5vw, 1.25rem);
    box-shadow: 0 2px 7px #251d4808;
}
.metric-strip { display: flex; flex-wrap: wrap; gap: .55rem; }
.metric-pill {
    display: inline-flex; align-items: center; gap: .45rem;
    padding: .36rem .68rem; background: #efedf9; color: #423a70;
    border-radius: 2rem; font-size: .76rem; font-weight: 760;
}
.metric-pill strong { font-variant-numeric: tabular-nums; }
.st-key-order_trend {
    background: #fff; border: 1px solid var(--line); border-radius: 1rem;
    padding: clamp(.96rem, 1.5vw, 1.25rem);
}
@media (max-width: 780px) {
    .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .65rem; }
    .summary-kpi { padding: .78rem; }
    .st-key-overview_header [data-testid="stButton"] { justify-content: flex-start; }
    .insight-grid { grid-template-columns: 1fr; }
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
    st.error("File model tidak ditemukan. Gunakan folder Streamlit lengkap dari paket proyek.")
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
        domain=False, ticks=False, gridColor="#ebe8f4", labelColor="#615c77",
        titleColor="#615c77", labelPadding=8, labelFontSize=11, titleFontSize=11,
    )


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
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#f2efff", "#5547cc"]), legend=None)
    )
    labels = base.mark_text(fontSize=21, fontWeight="bold").encode(
        text="Jumlah:Q",
        color=alt.condition(alt.datum.Jumlah > 140, alt.value("#ffffff"), alt.value("#183029")),
    )
    return chart_theme((tiles + labels).properties(height=219))


def cohort_chart(cohorts):
    chart = alt.Chart(cohorts).mark_bar(color=ACCENT, cornerRadiusEnd=5, size=19).encode(
        x=alt.X("Proporsi:Q", axis=alt.Axis(format=".0%", values=[0, .25, .5, .75, 1]),
                scale=alt.Scale(domain=[0, 1]), title="Proporsi dibatalkan"),
        y=alt.Y("Kelompok:N", sort="-x", title=None, axis=alt.Axis(labelLimit=135)),
        tooltip=["Kelompok:N", "Dibatalkan:Q", "Pelanggan:Q", alt.Tooltip("Proporsi:Q", format=".1%")],
    ).properties(height=max(170, len(cohorts) * 30))
    return chart_theme(chart)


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


def metric_strip(items):
    pills = "".join(f'<span class="metric-pill">{label} <strong>{value}</strong></span>'
                    for label, value in items)
    st.html(f'<div class="metric-strip">{pills}</div>')


def overview_insights(status_counts):
    models = sorted(artifact["comparison"], key=lambda row: row["AUC_Test"], reverse=True)
    baseline = next(row["AUC_Test"] for row in models if row["Model"] == "Dummy (baseline)")
    interval = max(0.05, max(abs(row["AUC_Test"] - baseline) for row in models))
    model_rows = []
    for row in models:
        name = escape(row["Model"].replace(" (baseline)", ""))
        score = row["AUC_Test"]
        position = 50 + 44 * (score - baseline) / interval
        value = f"{score:.3f}".replace(".", ",")
        model_rows.append(f"""
        <div class="model-row" role="listitem">
            <span class="model-label">{name}</span>
            <span class="model-track" aria-hidden="true"><span class="model-marker" style="--position:{position:.2f}%"></span></span>
            <strong class="model-score">{value}</strong>
        </div>""")
    count = sum(status_counts.values())
    canceled_share = f"{status_counts['Dibatalkan'] / count:.2%}".replace(".", ",")
    baseline_value = f"{baseline:.3f}".replace(".", ",")
    stripe = []
    legend = []
    for status, total in status_counts.items():
        color = STATUS_COLORS[status]
        share = f"{total / count:.2%}".replace(".", ",")
        formatted_total = f"{total:,}".replace(",", ".")
        stripe.append(f'<span style="flex:{total};background:{color}"></span>')
        legend.append(
            f'<li><span class="legend-swatch" style="background:{color}" aria-hidden="true"></span>'
            f'<span>{status}</span><span class="legend-count">{formatted_total}</span>'
            f'<span class="legend-share">{share}</span></li>'
        )
    st.html(f"""
    <div class="insight-grid">
        <section class="insight-card" aria-labelledby="model-title">
            <header><h2 id="model-title">Performa model</h2><p>ROC-AUC uji dibandingkan dengan Dummy</p></header>
            <div class="model-rows" role="list">{"".join(model_rows)}</div>
            <div class="chart-note model-guide">Garis tengah menunjukkan acuan {baseline_value}</div>
        </section>
        <section class="insight-card" aria-labelledby="status-title">
            <header><h2 id="status-title">Status langganan</h2><p>Distribusi pelanggan dalam dataset</p></header>
            <p class="subscription-total"><strong>{canceled_share}</strong><span>dibatalkan</span></p>
            <div class="subscription-strip" aria-hidden="true">{"".join(stripe)}</div>
            <ul class="status-legend">{"".join(legend)}</ul>
        </section>
    </div>
    """)


def show_overview(entries):
    with st.container(key="overview_header"):
        intro, action = st.columns([3, 1.25], vertical_alignment="center")
        with intro:
            st.html(f'<div class="snapshot-label">{icon("calendar_today")} Snapshot {reference:%d/%m/%Y}</div>')
            page_title("Ringkasan churn", "Lihat kondisi pelanggan dan kelola kasus yang perlu ditinjau.")
        action.button("Mulai simulasi", type="primary", icon=":material/arrow_forward:",
                      on_click=navigate_to, args=("Simulasi",))
        action.button("Buka antrean", on_click=navigate_to, args=("Antrean tinjauan",))
    active = sum(entry["Status"] != "Selesai" for entry in entries)
    data = cohort_data()
    if data is None:
        return
    status_counts = {
        label: int(data["subscription_status"].eq(source).sum()) for source, label in SUBSCRIPTION_STATES.items()
    }
    count = len(data)
    canceled = status_counts["Dibatalkan"]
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
    overview_insights(status_counts)
    with st.container(key="recent_queue"):
        panel_title("Tinjauan berikutnya", "Kasus terbuka diurutkan berdasarkan skor tertinggi")
        outstanding = [entry for entry in prioritize_queue(entries) if entry["Status"] != "Selesai"]
        if entries and not outstanding:
            st.success("Semua kasus telah selesai ditinjau.")
        else:
            queue_table(outstanding[:5])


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
            "tenure_days": tenure,
            "days_since_last_purchase": recency,
            "country": country,
            "gender": gender,
            "preferred_category": preferred,
            "category": category,
        }
        st.session_state["prediction"] = score_profiles(pd.DataFrame([customer]), artifact)[0]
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
        st.caption(f"Profil yang dinilai · {prediction['Negara']} · {prediction['Kategori']}")
        st.html(f"""
        <div class="score-track" role="img" aria-label="Skor {score:.3f} pada skala 0 hingga 1, ambang {threshold:.2f}.">
            <div class="score-fill" style="width:{score:.1%}"></div>
            <div class="score-mark" style="left:{threshold:.1%}"></div>
        </div>
        <div class="score-axis"><span>0</span><span>Ambang {threshold:.2f}</span><span>1</span></div>
        """)
        st.caption("Skor mengurutkan profil untuk latihan tinjauan. Model belum dikalibrasi untuk menaksir peluang churn.")
        profile_id = st.session_state.get("queued_prediction")
        if profile_id is None and st.button("Tambahkan ke antrean", type="primary", width="stretch"):
            try:
                new_entries = add_to_queue(entries, [prediction])
            except ValueError as exc:
                st.error(str(exc))
            else:
                entries.extend(new_entries)
                profile_id = new_entries[0]["Profil"]
                st.session_state["queued_prediction"] = profile_id
        if profile_id is not None:
            st.success(f"Profil {profile_id} tersimpan di antrean tinjauan.")
            st.button("Buka antrean", on_click=navigate_to, args=("Antrean tinjauan",))


def show_batch(entries):
    page_title("Skor batch", "Hitung skor beberapa profil sekaligus, lalu pilih kasus yang masuk antrean.")
    with st.container(key="batch_input"):
        size = f"{MAX_BATCH_ROWS:,}".replace(",", ".")
        panel_title("Unggah profil", f"Gunakan templat untuk menyiapkan hingga {size} profil sintetis.")
        st.download_button("Unduh template CSV", batch_template(artifact), "template-profil-churn.csv",
                           "text/csv", on_click="ignore", icon=":material/download:")
        upload = st.file_uploader("File profil", type="csv",
                                  help="Gunakan UTF-8 dan masukkan durasi dalam hari.",
                                  on_change=clear_batch_results, max_upload_size=MAX_CSV_MB)
        submit_col, example_col = st.columns(2)
        submitted = submit_col.button("Hitung skor batch", type="primary", disabled=upload is None)
        example = example_col.button("Coba dengan profil contoh",
                                     disabled=upload is not None or bool(st.session_state.get("batch_results")))
        if submitted or example:
            payload = upload.getvalue() if submitted else batch_template(artifact)
            try:
                st.session_state["batch_results"] = score_batch(payload, artifact)
            except ValueError as exc:
                st.error(str(exc))
    predictions = st.session_state.get("batch_results")
    if not predictions:
        return
    marked = [item for item in predictions if item["Prediksi"] == "Churn"]
    with st.container(key="batch_results"):
        panel_title("Hasil batch", "Skor teratas ditampilkan terlebih dahulu")
        metric_strip([("Profil", len(predictions)), ("Prediksi churn", len(marked)),
                      ("Tidak churn", len(predictions) - len(marked))])
        results = pd.DataFrame(predictions)
        results.insert(0, "Profil input", range(1, len(results) + 1))
        results = results.sort_values("Skor", ascending=False, kind="stable")
        st.dataframe(results, hide_index=True, width="stretch",
                     column_config={"Skor": st.column_config.NumberColumn(format="%.3f")})
        st.download_button("Unduh hasil batch", results.to_csv(index=False), "hasil-skor-churn.csv",
                           "text/csv", on_click="ignore", icon=":material/download:")
        if st.session_state.get("batch_queued"):
            st.success(f"{st.session_state['batch_queued']} profil dari batch ini masuk antrean.")
            st.button("Buka antrean", on_click=navigate_to, args=("Antrean tinjauan",))
            return
        selection = st.radio("Profil yang dimasukkan", ["Prediksi churn saja", "Semua profil", "Pilih profil"],
                             horizontal=True)
        if selection == "Pilih profil":
            profile_numbers = st.multiselect("Nomor profil input", results["Profil input"].tolist())
            candidates = [predictions[number - 1] for number in profile_numbers]
        else:
            candidates = marked if selection == "Prediksi churn saja" else predictions
        if st.button("Tambahkan batch ke antrean", type="primary", disabled=not candidates):
            try:
                new_entries = add_to_queue(entries, candidates)
            except ValueError as exc:
                st.error(str(exc))
            else:
                entries.extend(new_entries)
                st.session_state["batch_queued"] = len(new_entries)
                st.rerun()


def clear_batch_results():
    st.session_state.pop("batch_results", None)
    st.session_state.pop("batch_queued", None)


def record_review(entry, next_status, note=None):
    previous = entry["Status"]
    note_changed = note is not None and note != entry.get("Catatan", "")
    if previous == next_status and not note_changed:
        return False
    entry["Status"] = next_status
    if note_changed:
        entry["Catatan"] = note
    history = st.session_state.setdefault("review_history", [])
    history.append({
        "Waktu (UTC)": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "Profil": entry["Profil"], "Dari": previous, "Ke": next_status,
        "Catatan diubah": "Ya" if note_changed else "—",
    })
    return True


def show_queue_backup(entries):
    with st.expander("Cadangkan atau pulihkan antrean"):
        st.caption("Unduh seluruh antrean untuk melanjutkan pekerjaan pada sesi berikutnya.")
        st.download_button("Unduh cadangan", queue_csv(entries), "cadangan-antrean.csv",
                           "text/csv", disabled=not entries, on_click="ignore")
        backup = st.file_uploader("Unggah cadangan antrean", type="csv", key="queue_file",
                                  max_upload_size=MAX_CSV_MB)
        replace = not entries or st.checkbox("Ganti antrean sesi ini dengan isi cadangan")
        if st.button("Pulihkan antrean", disabled=backup is None or not replace):
            try:
                restored = load_queue(backup.getvalue(), artifact)
            except ValueError as exc:
                st.error(str(exc))
            else:
                entries[:] = restored
                st.session_state.pop("review_history", None)
                st.session_state.pop("queued_prediction", None)
                st.session_state.pop("batch_queued", None)
                st.session_state["queue_version"] = st.session_state.get("queue_version", 0) + 1
                st.session_state["queue_notice"] = f"{len(restored)} profil berhasil dipulihkan."
                st.rerun()


def show_queue(entries):
    page_title("Antrean tinjauan", "Tentukan urutan tinjauan, simpan catatan, dan pantau tindak lanjut.")
    notice = st.session_state.pop("queue_notice", None)
    if notice:
        st.success(notice)
    with st.container(key="queue_results"):
        if not entries:
            empty_queue()
            st.button("Mulai simulasi", type="primary", on_click=navigate_to, args=("Simulasi",))
        else:
            queue_results(entries)
    if entries:
        with st.container(key="queue_update"):
            panel_title("Perbarui kasus", "Catatan ikut disimpan saat antrean dicadangkan.")
            selected = st.selectbox("Profil", [entry["Profil"] for entry in prioritize_queue(entries)])
            entry = next(item for item in entries if item["Profil"] == selected)
            version = st.session_state.get("queue_version", 0)
            with st.form(f"review-{selected}-{version}", border=False):
                next_status = st.selectbox("Status tinjauan", QUEUE_STATES,
                                           index=QUEUE_STATES.index(entry["Status"]))
                note = st.text_area("Catatan tinjauan", entry.get("Catatan", ""), max_chars=NOTE_LIMIT)
                if st.form_submit_button("Simpan tinjauan", type="primary"):
                    changed = record_review(entry, next_status, note.strip())
                    st.session_state["queue_notice"] = (
                        f"Tinjauan {selected} tersimpan." if changed else "Status dan catatan sudah sesuai."
                    )
                    st.rerun()
        with st.expander("Riwayat perubahan sesi"):
            history = st.session_state.get("review_history", [])
            if history:
                changes = pd.DataFrame(list(reversed(history)))
                st.dataframe(changes, hide_index=True, width="stretch")
                st.download_button("Unduh riwayat perubahan", changes.to_csv(index=False),
                                   "riwayat-tinjauan.csv", "text/csv", on_click="ignore")
            else:
                st.caption("Perubahan status dan catatan akan tercatat di sini.")
    show_queue_backup(entries)


def queue_results(entries):
    records = pd.DataFrame(prioritize_queue(entries))
    metric_strip([(state, int(records["Status"].eq(state).sum())) for state in QUEUE_STATES])
    st.caption("Prioritas tinggi berarti skor mencapai ambang acuan 0,50.")
    search_col, status_col, priority_col = st.columns([1.45, 1, 1])
    query = search_col.text_input("Cari ID, negara, atau kategori").strip()
    status = status_col.selectbox("Filter status", ["Semua status", *QUEUE_STATES])
    priority = priority_col.selectbox("Prioritas tinjauan", ["Semua prioritas", "Tinggi", "Rutin"])
    if query:
        records = records.loc[
            records[["Profil", "Negara", "Kategori"]].apply(
                lambda column: column.str.contains(query, case=False, regex=False)
            ).any(axis=1)
        ]
    if status != "Semua status":
        records = records.loc[records["Status"].eq(status)]
    if priority != "Semua prioritas":
        records = records.loc[records["Prioritas"].eq(priority)]
    st.caption(f"{len(records)} dari {len(entries)} profil · Kasus terbuka ditampilkan lebih dulu.")
    if records.empty:
        st.info("Tidak ada profil yang cocok dengan filter.")
        return
    st.dataframe(
        records, hide_index=True, width="stretch",
        column_order=["Profil", "Prioritas", "Status", "Skor", "Prediksi", "Negara", "Kategori", "Catatan"],
        column_config={"Skor": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")},
    )
    st.download_button("Ekspor hasil filter", queue_csv(records.to_dict("records")), "antrean-churn.csv",
                       "text/csv", on_click="ignore")
    with st.expander("Ubah status beberapa profil"):
        st.caption("Pilih profil dari hasil filter yang sedang tampil.")
        available = records["Profil"].tolist()
        version = st.session_state.get("queue_version", 0)
        with st.form(f"bulk-review-{version}", border=False):
            selected_profiles = st.multiselect("Profil yang diperbarui", available)
            next_status = st.selectbox("Status baru untuk profil terpilih", QUEUE_STATES)
            if st.form_submit_button("Terapkan perubahan"):
                selected_ids = set(selected_profiles).intersection(available)
                updated = sum(record_review(entry, next_status) for entry in entries
                              if entry["Profil"] in selected_ids)
                if updated:
                    st.session_state["queue_version"] = version + 1
                    st.session_state["queue_notice"] = f"Status {updated} profil berhasil diperbarui."
                    st.rerun()
                st.info("Pilih profil dengan status yang berbeda dari status baru.")


def show_evaluation():
    page_title("Evaluasi model", "Performa Random Forest pada 400 pelanggan uji dan diagnosis overfit.")
    metrics = artifact["test_metrics"]
    selected = st.radio("Ambang klasifikasi", ["0,50 · Acuan", "0,16 · F1 tertinggi di data latih"],
                        horizontal=True)
    default_threshold = selected.startswith("0,50")
    counts = artifact["test_confusion"] if default_threshold else [[3, 298], [0, 99]]
    if not default_threshold:
        (tn, fp), (fn, tp) = counts
        metrics = {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}
    precision, recall, f1 = st.columns(3)
    precision.metric("Precision", f"{metrics['precision']:.1%}")
    recall.metric("Recall", f"{metrics['recall']:.1%}")
    f1.metric("F1", f"{metrics['f1']:.3f}")
    matrix, notes = st.columns([1.2, 1], gap="medium")
    with matrix, st.container(key="matrix"):
        st.subheader("Confusion matrix")
        st.altair_chart(confusion_chart(counts), width="stretch", theme=None)
        (_, fp), (fn, tp) = counts
        st.caption(f"{tp} churn terdeteksi · {fp} salah tandai · {fn} churn terlewat")
    with notes, st.container(key="evaluation_notes"):
        st.subheader("Interpretasi hasil")
        test = artifact["test_metrics"]
        st.write(f"Interval bootstrap 95% ROC-AUC **{test['auc_low']:.3f}–{test['auc_high']:.3f}**.")
        st.write("KNN dan Random Forest mencapai ROC-AUC latih 1,000, lalu turun menjadi 0,496 dan 0,551 pada uji.")
        st.write("Ambang 0,16 menangkap 99 kasus churn dan menandai 298 pelanggan yang tidak churn. Pada ambang 0,50, model menandai 46 dari 400 pelanggan.")
    with st.expander("Bandingkan seluruh model"):
        labels = {"Model": "Model", "AUC_Train": "ROC-AUC latih", "AUC_CV_tuning": "ROC-AUC validasi silang",
                  "AUC_Test": "ROC-AUC uji", "AP_Test": "Average precision uji"}
        comparison = pd.DataFrame(artifact["comparison"])[list(labels)].rename(columns=labels)
        comparison = comparison.sort_values("ROC-AUC uji", ascending=False)
        st.dataframe(comparison, hide_index=True, width="stretch", column_config={
            name: st.column_config.NumberColumn(format="%.3f") for name in list(labels.values())[1:]
        })
        st.download_button("Unduh perbandingan model", comparison.to_csv(index=False),
                           "perbandingan-model-churn.csv", "text/csv", on_click="ignore")
    if DIAGNOSTICS_PATH.is_file():
        with st.expander("Grafik diagnostik dari notebook"), ZipFile(DIAGNOSTICS_PATH) as charts:
            st.image(charts.read("roc.png"), caption="Perbandingan ROC-AUC latih dan uji serta kurva ROC.")
            st.image(charts.read("learning-curves.png"), caption="Learning curve dari validasi silang.")
            st.image(charts.read("permutation-importance.png"), caption="Sensitivitas ROC-AUC saat fitur diacak.")


@st.cache_data
def read_cohort_data(path, modification_time):
    fields = ["country", "category", "preferred_category", "gender", "order_date", "subscription_status"]
    data = pd.read_csv(path, usecols=fields)
    data["order_date"] = pd.to_datetime(data["order_date"], format="%m/%d/%Y").dt.date
    data["cancelled"] = data["subscription_status"].eq("cancelled")
    return data


def cohort_data():
    directory = Path(__file__).resolve().parent
    path = next((folder / CSV_NAME for folder in (directory, directory.parent)
                 if (folder / CSV_NAME).is_file()), None)
    if path is None:
        st.error("Salinan dataset tidak tersedia. Gunakan paket proyek lengkap.")
        return None
    return read_cohort_data(path, path.stat().st_mtime_ns)


def show_cohorts():
    data = cohort_data()
    if data is None:
        return
    dimensions = {"Negara": "country", "Kategori pesanan": "category",
                  "Kategori favorit": "preferred_category", "Jenis kelamin": "gender"}
    first_day, last_day = data["order_date"].min(), data["order_date"].max()
    with st.container(key="explorer_filters"):
        regions, products, grouping = st.columns(3)
        countries = regions.multiselect("Negara", sorted(data["country"].unique()), placeholder="Semua negara")
        categories = products.multiselect("Kategori pesanan", sorted(data["category"].unique()),
                                         placeholder="Semua kategori")
        dimension = grouping.selectbox("Kelompokkan menurut", list(dimensions))
        dates = st.date_input("Periode pesanan", (first_day, last_day), min_value=first_day, max_value=last_day)
    if len(dates) != 2:
        st.info("Pilih tanggal awal dan akhir untuk melihat hasil.")
        return
    filtered = data.loc[data["order_date"].between(*dates)]
    if countries:
        filtered = filtered.loc[filtered["country"].isin(countries)]
    if categories:
        filtered = filtered.loc[filtered["category"].isin(categories)]
    if filtered.empty:
        st.info("Tidak ada data dalam kombinasi filter ini.")
        return
    cancelled = int(filtered["cancelled"].sum())
    metric_strip([("Pelanggan", len(filtered)), ("Dibatalkan", cancelled),
                  ("Proporsi dibatalkan", f"{cancelled / len(filtered):.2%}".replace(".", ","))])
    cohorts = (filtered.groupby(dimensions[dimension])["cancelled"].agg(Pelanggan="size", Dibatalkan="sum")
               .reset_index().rename(columns={dimensions[dimension]: "Kelompok"}))
    cohorts["Proporsi"] = cohorts["Dibatalkan"] / cohorts["Pelanggan"]
    cohorts = cohorts.sort_values(["Proporsi", "Kelompok"], ascending=[False, True])
    with st.container(key="country"):
        panel_title("Perbandingan kelompok", "Proporsi dihitung terhadap jumlah pelanggan dalam setiap kelompok.")
        st.altair_chart(cohort_chart(cohorts), width="stretch", theme=None)
        st.dataframe(
            cohorts, hide_index=True, width="stretch",
            column_config={"Proporsi": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")},
        )
        st.download_button("Unduh ringkasan kelompok", cohorts.to_csv(index=False), "segmen-churn.csv",
                           "text/csv", on_click="ignore", icon=":material/download:")
    show_order_trend(filtered)


def show_dataset():
    page_title("Eksplorasi data", "Bandingkan status langganan menurut segmen pelanggan pada data sintetis.")
    explorer, about = st.tabs(["Penjelajah segmen", "Dataset dan metode"])
    with explorer:
        show_cohorts()
    with about, st.container(key="methods"):
        st.subheader("Tujuan analisis dan metode")
        st.write("Proyek menguji apakah data profil dan transaksi dapat membedakan pelanggan dengan status langganan dibatalkan.")
        st.write("Pipeline memakai 12 fitur, one-hot encoding, dan standardisasi. Klasifikasi membandingkan Logistic Regression, KNN, dan Random Forest terhadap Dummy dengan split stratified 80:20 dan validasi silang 5 fold.")
        st.write("Kaggle juga mencantumkan segmentasi, peramalan penjualan, analisis keranjang belanja, dan demografi sebagai contoh penggunaan.")
        st.write("Notebook memuat pemeriksaan kualitas data dan uji statistik. Pada data penuh, uji chi-square negara menghasilkan p = 0,058.")
        st.caption("Dataset diperbarui 23 Agustus 2025 (WIB) · Lisensi Apache 2.0")
        st.link_button("Buka sumber Kaggle", DATASET_URL)
        if DIAGNOSTICS_PATH.is_file():
            with st.expander("Grafik eksplorasi dari notebook"), ZipFile(DIAGNOSTICS_PATH) as charts:
                st.image(charts.read("status.png"), caption="Distribusi kelas asli dan target biner.")
                st.image(charts.read("correlation.png"), caption="Korelasi Pearson antarfitur numerik dan target.")
        st.caption("Validasi retensi nyata memerlukan tanggal pembatalan dan data dari periode berikutnya.")


queue = st.session_state.setdefault("review_queue", [])
for review in queue:
    review.setdefault("Prioritas", "Tinggi" if review["Prediksi"] == "Churn" else "Rutin")
    review.setdefault("Catatan", "")
with st.sidebar:
    st.html(f"""
    <div class="sidebar-brand">
        <span class="sidebar-mark">{icon("monitoring")}</span>
        <div><b>Churn Studio</b><small>Grup 8 · IS389</small></div>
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
elif page == "Skor batch":
    show_batch(queue)
elif page == "Antrean tinjauan":
    show_queue(queue)
elif page == "Evaluasi model":
    show_evaluation()
else:
    show_dataset()
