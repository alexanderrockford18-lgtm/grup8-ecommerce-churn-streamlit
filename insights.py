"""Descriptive summaries for the filtered customer data."""

import altair as alt
import pandas as pd
import streamlit as st


PURPLE = "#5547cc"


def summarize_order_periods(filtered, frequency):
    periods = pd.to_datetime(filtered["order_date"]).dt.to_period(frequency)
    counts = filtered.groupby(periods)["cancelled"].agg(pelanggan="size", dibatalkan="sum")
    calendar = pd.period_range(periods.min(), periods.max(), freq=frequency)
    counts = counts.reindex(calendar, fill_value=0)
    return counts.assign(
        tanggal=calendar.start_time,
        periode=calendar.strftime("%m/%Y" if frequency == "M" else "K%q %Y"),
        proporsi=counts.dibatalkan / counts.pelanggan.where(counts.pelanggan > 0),
    ).reset_index(drop=True)


def order_period_chart(summary, show_share):
    interval = max(1, (len(summary) + 4) // 5)
    ticks = [alt.DateTime(year=date.year, month=date.month, date=1)
             for date in summary.tanggal.iloc[::interval]]
    time_axis = alt.X("tanggal:T", title="Periode pesanan", axis=alt.Axis(
        values=ticks, format="%m/%Y", labelAngle=0, labelOverlap="greedy", grid=False,
    ))
    details = [
        alt.Tooltip("periode:N", title="Periode"),
        alt.Tooltip("pelanggan:Q", title="Pelanggan"),
        alt.Tooltip("dibatalkan:Q", title="Berstatus dibatalkan"),
    ]
    if show_share:
        chart = alt.Chart(summary).mark_line(color=PURPLE, point=True, strokeWidth=2.5).encode(
            x=time_axis,
            y=alt.Y("proporsi:Q", title="Proporsi berstatus dibatalkan",
                    axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1])),
            tooltip=[*details, alt.Tooltip("proporsi:Q", title="Proporsi", format=".1%")],
        )
    else:
        labels = ["Jumlah pelanggan", "Berstatus dibatalkan"]
        data = summary.rename(columns=dict(zip(("pelanggan", "dibatalkan"), labels)))
        chart = alt.Chart(data).transform_fold(labels, as_=["seri", "jumlah"]).mark_line(
            point=True, strokeWidth=2.5,
        ).encode(
            x=time_axis,
            y=alt.Y("jumlah:Q", title="Pelanggan", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("seri:N", title=None, sort=labels,
                            scale=alt.Scale(domain=labels, range=["#526781", PURPLE]),
                            legend=alt.Legend(orient="top", columns=1, symbolType="stroke")),
            strokeDash=alt.StrokeDash("seri:N", title=None, sort=labels,
                                      scale=alt.Scale(domain=labels, range=[[4, 3], [1, 0]])),
            tooltip=[alt.Tooltip("periode:N", title="Periode"),
                     alt.Tooltip("seri:N", title="Status"), alt.Tooltip("jumlah:Q", title="Jumlah")],
        )
    return chart.properties(height=220).configure(
        background="transparent", font="Manrope", padding=2,
    ).configure_view(stroke=None).configure_axis(
        domain=False, ticks=False, gridColor="#ebe8f4", labelColor="#615c77",
        titleColor="#615c77", labelPadding=7, labelFontSize=11, titleFontSize=11,
    ).configure_legend(labelColor="#413a59", labelFontSize=11)


def show_order_trend(filtered):
    if filtered.empty:
        return
    with st.container(key="order_trend", border=True):
        st.html("""<header class="panel-heading">
            <h2>Status saat snapshot menurut tanggal pesanan</h2>
            <p>Grafik mengelompokkan pelanggan berdasarkan periode pesanan. Status langganan
            berasal dari snapshot dataset yang sama untuk setiap periode.</p>
        </header>""")
        period, metric = st.columns(2)
        resolution = period.segmented_control(
            "Periode", ["Bulanan", "Kuartalan"], default="Kuartalan", required=True,
            key="order_trend_resolution",
        )
        measure = metric.segmented_control(
            "Ukuran", ["Jumlah", "Proporsi"], default="Jumlah", required=True,
            key="order_trend_measure",
        )
        summary = summarize_order_periods(filtered, "M" if resolution == "Bulanan" else "Q-DEC")
        st.altair_chart(
            order_period_chart(summary, show_share=measure == "Proporsi"),
            width="stretch", theme=None, key="order_period_chart",
            alt="Status langganan saat snapshot, dikelompokkan menurut tanggal pesanan. "
                "Nilai per periode tersedia di tabel berikut.",
        )
        st.caption("Periode pertama dan terakhir dapat mencakup sebagian bulan atau kuartal sesuai filter.")
        with st.expander("Lihat tabel berdasarkan periode"):
            table = summary[["periode", "pelanggan", "dibatalkan", "proporsi"]].rename(columns={
                "periode": "Periode", "pelanggan": "Pelanggan", "dibatalkan": "Berstatus dibatalkan",
                "proporsi": "Proporsi",
            })
            table = table.iloc[::-1]
            st.download_button(
                "Unduh tabel CSV", table.to_csv(index=False, na_rep="").encode("utf-8-sig"),
                file_name=f"status-langganan-{resolution.lower()}.csv", mime="text/csv",
                on_click="ignore", icon=":material/download:",
            )
            table["Proporsi"] = table["Proporsi"].map(
                lambda value: f"{value:.1%}".replace(".", ",") if pd.notna(value) else "—"
            )
            st.table(table, hide_index=True, border="horizontal")
