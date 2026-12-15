from io import BytesIO
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

_pd_ver = tuple(int(x) for x in pd.__version__.split(".")[:2])
MONTH_END_FREQ = "ME" if _pd_ver >= (2, 2) else "M"

st.set_page_config(
    page_title="Ramal harga emas Antam",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .main-title {
        font-size: 2.05rem;
        font-weight: 800;
        color: #1E293B;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .sub-caption {
        font-size: 0.88rem;
        color: #64748B;
        margin-bottom: 1.1rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        color: #64748B !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_antam_csv(csv_path: str = "antam_price.csv") -> pd.DataFrame:
    df_in = pd.read_csv(csv_path)
    date_col = next((c for c in df_in.columns if "date" in c.lower() or "tanggal" in c.lower()), None)
    price_col = next((c for c in df_in.columns if "price" in c.lower() or "harga" in c.lower()), None)
    if not date_col or not price_col:
        raise ValueError("Kolom tanggal dan harga tidak ditemukan pada antam_price.csv.")

    out = pd.DataFrame({
        "Date": pd.to_datetime(df_in[date_col]),
        "Price": pd.to_numeric(df_in[price_col], errors="coerce"),
    }).dropna()
    return out.sort_values("Date").reset_index(drop=True)


def prepare_dataset(raw_df: pd.DataFrame, last_5y: bool, freq_mode: str, agg_mode: str) -> tuple[pd.DataFrame, dict]:
    scoped = raw_df.copy()
    if last_5y and len(scoped) > 0:
        max_dt = scoped["Date"].max()
        cutoff_dt = max_dt - pd.DateOffset(years=5)
        scoped = scoped[scoped["Date"] >= cutoff_dt].copy()

    n_raw = len(scoped)
    n_dups = int(scoped.duplicated(subset=["Date"]).sum())
    daily_df = scoped.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)

    if freq_mode == "Bulanan":
        m_grp = daily_df.set_index("Date")["Price"].resample(MONTH_END_FREQ).agg(["last", "mean", "count"]).dropna().reset_index()
        m_full = m_grp[m_grp["count"] >= 5].copy().reset_index(drop=True)
        price_col_vals = m_full["mean"] if agg_mode == "Rata-rata bulanan" else m_full["last"]
        clean_df = pd.DataFrame({
            "Date": m_full["Date"],
            "Periode": m_full["Date"].dt.strftime("%Y-%m"),
            "Label_Tampil": m_full["Date"].dt.strftime("%b %y"),
            "Price": price_col_vals.astype(float),
            "Hari_Observasi": m_full["count"],
        })
    else:
        clean_df = pd.DataFrame({
            "Date": daily_df["Date"],
            "Periode": daily_df["Date"].dt.strftime("%Y-%m-%d"),
            "Label_Tampil": daily_df["Date"].dt.strftime("%Y-%m-%d"),
            "Price": daily_df["Price"].astype(float),
        })

    clean_df["Lag_1"] = clean_df["Price"].shift(1)
    clean_df["Diff_1"] = clean_df["Price"].diff(1)
    clean_df["Pct_Change"] = clean_df["Price"].pct_change(1)

    meta = {
        "n_raw": n_raw,
        "n_dups": n_dups,
        "n_clean": len(clean_df),
        "start_label": clean_df["Date"].iloc[0].strftime("%B %Y") if freq_mode == "Bulanan" else clean_df["Periode"].iloc[0],
        "end_label": clean_df["Date"].iloc[-1].strftime("%B %Y") if freq_mode == "Bulanan" else clean_df["Periode"].iloc[-1],
        "end_date": clean_df["Date"].iloc[-1],
        "last_price": float(clean_df["Price"].iloc[-1]),
    }
    return clean_df, meta


@st.cache_data
def evaluate_arima_grid(train_prices: tuple[float, ...]) -> pd.DataFrame:
    arr = np.asarray(train_prices, dtype=float)
    rows = []
    for p in range(0, 4):
        for d in [1, 2]:
            for q in range(0, 4):
                try:
                    m = ARIMA(arr, order=(p, d, q)).fit()
                    rows.append({
                        "Model": f"ARIMA({p},{d},{q})",
                        "p": p,
                        "d": d,
                        "q": q,
                        "AIC": float(m.aic),
                        "BIC": float(m.bic),
                        "LogLik": float(m.llf),
                    })
                except Exception:
                    continue
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


def build_excel_bytes(df_proj: pd.DataFrame, df_clean: pd.DataFrame) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_proj.to_excel(writer, sheet_name="Ramalan", index=False)
        df_clean.drop(columns=["Date"]).to_excel(writer, sheet_name="Data & Diferensiasi", index=False)
    return buf.getvalue()


try:
    raw_df = load_antam_csv("antam_price.csv")
except Exception as exc:
    st.error(f"Gagal membaca antam_price.csv: {exc}")
    st.stop()

# =====================================================================
# SIDEBAR PARAMETER (SEPERTI CONTOH REFERENSI)
# =====================================================================
with st.sidebar:
    st.markdown("### Parameter")
    last_5y = st.checkbox("Pangkas ke 5 tahun terakhir", value=True)

    freq_mode = st.radio(
        "Jangka peramalan",
        options=["Bulanan", "Harian (Hari kerja)"],
        index=0,
    )

    if freq_mode == "Bulanan":
        horizon_preset = st.radio(
            "Ramal berapa bulan?",
            options=["1 bulan", "3 bulan", "5 bulan", "6 bulan", "1 tahun", "Kustom"],
            index=2,
        )
        preset_map = {"1 bulan": 1, "3 bulan": 3, "5 bulan": 5, "6 bulan": 6, "1 tahun": 12}
        if horizon_preset == "Kustom":
            horizon_n = st.number_input("Jumlah bulan ramalan", min_value=1, max_value=24, value=5, step=1)
        else:
            horizon_n = preset_map[horizon_preset]

        agg_mode = st.radio(
            "Basis harga bulanan",
            options=["Penutupan akhir bulan", "Rata-rata bulanan"],
            index=0,
        )
        unit_text = "bulan"
    else:
        horizon_preset = st.radio(
            "Ramal berapa hari kerja?",
            options=["5 hari", "10 hari", "14 hari", "30 hari", "Kustom"],
            index=2,
        )
        h_map = {"5 hari": 5, "10 hari": 10, "14 hari": 14, "30 hari": 30}
        if horizon_preset == "Kustom":
            horizon_n = st.number_input("Jumlah hari kerja ramalan", min_value=1, max_value=60, value=14, step=1)
        else:
            horizon_n = h_map[horizon_preset]
        agg_mode = "Harian"
        unit_text = "hari kerja"

    st.markdown("### Model & Data Latih")
    order_mode = st.radio(
        "Orde ARIMA",
        options=["Otomatis (AIC terendah)", "Manual (p, d, q)"],
        index=0,
    )
    if order_mode == "Manual (p, d, q)":
        p_in = st.number_input("Orde AR (p)", 0, 4, 2 if freq_mode == "Bulanan" else 0)
        d_in = st.number_input("Orde Differencing (d)", 0, 2, 1)
        q_in = st.number_input("Orde MA (q)", 0, 4, 2 if freq_mode == "Bulanan" else 0)

    train_pct = st.slider("Rasio data latih (%)", min_value=60, max_value=90, value=80, step=5)
    k_band = st.slider("Lebar kisaran (k × RMSE)", min_value=0.5, max_value=2.5, value=1.0, step=0.25)
    show_calc = st.toggle("Tampilkan proses perhitungan", value=False)

df, meta = prepare_dataset(raw_df, last_5y, freq_mode, agg_mode)
st.sidebar.caption(f"Data: {meta['n_clean']} {unit_text}, {meta['start_label']} sampai {meta['end_label']}.")

n_total = len(df)
n_train = int(np.floor(n_total * (train_pct / 100.0)))
n_test = n_total - n_train
df["Status"] = ["Data Latih" if i < n_train else "Data Uji" for i in range(n_total)]

train_df = df.iloc[:n_train].copy()
test_df = df.iloc[n_train:].copy()

grid_df = evaluate_arima_grid(tuple(train_df["Price"].astype(float).values))
if order_mode == "Otomatis (AIC terendah)" and not grid_df.empty:
    best_p, best_d, best_q = int(grid_df.loc[0, "p"]), int(grid_df.loc[0, "d"]), int(grid_df.loc[0, "q"])
    order_note = "dipilih otomatis, AIC terendah"
else:
    best_p, best_d, best_q = int(p_in), int(d_in), int(q_in)
    order_note = "ditentukan manual"

order_tuple = (best_p, best_d, best_q)
order_str = f"ARIMA({best_p},{best_d},{best_q})"

model_train = ARIMA(train_df["Price"].astype(float).values, order=order_tuple).fit()
res_applied = model_train.apply(df["Price"].astype(float).values)
fitted_all = np.asarray(res_applied.fittedvalues, dtype=float)
preds_test = fitted_all[n_train:]

actual_test = test_df["Price"].astype(float).values
h1_test = df["Lag_1"].iloc[n_train:].astype(float).values

err_test = actual_test - preds_test
abs_err_test = np.abs(err_test)
sq_err_test = err_test ** 2
ape_test = abs_err_test / actual_test

mae_test = float(np.mean(abs_err_test))
rmse_test = float(np.sqrt(np.mean(sq_err_test)))
mape_test = float(np.mean(ape_test) * 100.0)
tss_test = float(np.sum((actual_test - np.mean(actual_test)) ** 2))
r2_test = float(1.0 - np.sum(sq_err_test) / tss_test) if tss_test > 0 else 0.0

mae_h1 = float(np.mean(np.abs(actual_test - h1_test)))
rmse_h1 = float(np.sqrt(np.mean((actual_test - h1_test) ** 2)))
mape_h1 = float(np.mean(np.abs(actual_test - h1_test) / actual_test) * 100.0)

model_full = ARIMA(df["Price"].astype(float).values, order=order_tuple).fit()
fc_mean = np.asarray(model_full.forecast(steps=int(horizon_n)), dtype=float)

if freq_mode == "Bulanan":
    future_dates = pd.date_range(start=meta["end_date"] + pd.DateOffset(months=1), periods=int(horizon_n), freq=MONTH_END_FREQ)
    future_periods = future_dates.strftime("%Y-%m")
    future_disp = future_dates.strftime("%B %Y")
else:
    future_dates = pd.bdate_range(start=meta["end_date"] + pd.Timedelta(days=1), periods=int(horizon_n))
    future_periods = future_dates.strftime("%Y-%m-%d")
    future_disp = future_dates.strftime("%Y-%m-%d")

band_width = k_band * rmse_test
lower_band = np.maximum(0.0, fc_mean - band_width)
upper_band = fc_mean + band_width
pct_vs_last = ((fc_mean - meta["last_price"]) / meta["last_price"]) * 100.0

proj_table = pd.DataFrame({
    "Periode": future_disp,
    "Ramalan (Rp)": np.round(fc_mean, 2),
    "Batas bawah": np.round(lower_band, 2),
    "Batas atas": np.round(upper_band, 2),
    "vs terakhir (%)": np.round(pct_vs_last, 2),
})

# =====================================================================
# JUDUL UTAMA & 5 TAB NAVIGASI
# =====================================================================
st.markdown('<p class="main-title">🪙 Ramal harga emas Antam</p>', unsafe_allow_html=True)

tab_ramalan, tab_data, tab_proses, tab_keandalan, tab_perbandingan = st.tabs([
    "Ramalan",
    "Data & input",
    "Proses perhitungan",
    "Keandalan",
    "Perbandingan model",
])

with tab_ramalan:
    st.markdown(
        f'<p class="sub-caption">{order_str} ({order_note}) · data latih {n_train} {unit_text} · '
        f'periode ramalan <b>{future_disp[0]} - {future_disp[-1]}</b></p>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    avg_fc = float(np.mean(fc_mean))
    end_pct = float(pct_vs_last[-1])
    m1.metric(
        label=f"Ramalan {unit_text} ke-{int(horizon_n)}",
        value=f"Rp{fc_mean[-1]:,.0f}",
    )
    m2.metric(
        label=f"Rata-rata {horizon_n} {unit_text}",
        value=f"Rp{avg_fc:,.0f}",
    )
    m3.metric(
        label="Dibanding harga terakhir",
        value=f"{end_pct:+.2f}%",
    )
    m4.metric(
        label="Galat model (MAPE)",
        value=f"{mape_test:.2f}%",
        help="Mean Absolute Percentage Error pada data uji kronologis.",
    )

    # Grafik utama: Aktual, Fitted Model, Ramalan & Kisaran k x RMSE
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Label_Tampil"], y=df["Price"],
        mode="lines+markers" if freq_mode == "Bulanan" else "lines",
        name="Aktual", line=dict(color="#1E293B", width=2), marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter(
        x=df["Label_Tampil"].iloc[1:], y=fitted_all[1:],
        mode="lines", name="Fitted model", line=dict(color="#0E7C66", width=1.6)
    ))
    fig.add_trace(go.Scatter(
        x=list(future_disp) + list(future_disp)[::-1],
        y=list(upper_band) + list(lower_band)[::-1],
        fill="toself", fillcolor="rgba(197, 155, 39, 0.18)",
        line=dict(color="rgba(0,0,0,0)"), name=f"Kisaran ±{k_band:.2f}×RMSE"
    ))
    fig.add_trace(go.Scatter(
        x=future_disp, y=fc_mean,
        mode="lines+markers", name="Ramalan",
        line=dict(color="#C59B27", width=2.5, dash="dash"), marker=dict(size=6)
    ))
    fig.update_layout(
        template="plotly_white", height=390,
        xaxis_title="Periode", yaxis_title="Harga (Rp/gram)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(proj_table, use_container_width=True, hide_index=True)

    d_col1, d_col2, _ = st.columns([1, 1, 3])
    d_col1.download_button(
        label="Unduh CSV",
        data=proj_table.to_csv(index=False).encode("utf-8"),
        file_name=f"ramalan_antam_{freq_mode.lower().split()[0]}.csv",
        mime="text/csv",
    )
    d_col2.download_button(
        label="Unduh Excel",
        data=build_excel_bytes(proj_table, df),
        file_name=f"ramalan_antam_{freq_mode.lower().split()[0]}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tab_data:
    st.subheader("Ringkasan Dataset & Diferensiasi")
    st.write(
        f"Rentang aktif: **{meta['start_label']}** s.d. **{meta['end_label']}** · "
        f"Baris terfilter: **{meta['n_raw']:,}** · Duplikat *intraday* diagregasi: **{meta['n_dups']}** · "
        f"Observasi bersih: **{meta['n_clean']:,}**."
    )
    st.dataframe(df.drop(columns=["Date", "Label_Tampil"]), use_container_width=True, hide_index=True, height=420)

with tab_proses:
    st.subheader("Tahapan Pemodelan ARIMA")
    adf_0 = adfuller(df["Price"].values)
    adf_1 = adfuller(df["Diff_1"].dropna().values)
    st.write(f"1. **Uji Stasioneritas Level (d=0):** Statistik ADF = `{adf_0[0]:.4f}`, p-value = `{adf_0[1]:.4f}`.")
    st.write(f"2. **Uji Stasioneritas Diferensiasi-1 (d=1):** Statistik ADF = `{adf_1[0]:.4f}`, p-value = `{adf_1[1]:.4f}`.")
    st.write(f"3. **Pembagian Data:** `{n_train:,}` data latih ({train_pct}%) dan `{n_test:,}` data uji kronologis.")
    st.write(f"4. **Model Terpilih:** `{order_str}` diestimasi pada data latih lalu diterapkan secara *one-step-ahead* pada data uji.")
    if show_calc:
        eval_detail = pd.DataFrame({
            "Periode": test_df["Periode"].values,
            "Aktual (Y)": actual_test,
            "Ramalan (Ŷ)": np.round(preds_test, 2),
            "Galat (Y-Ŷ)": np.round(err_test, 2),
            "APE (%)": np.round(ape_test * 100.0, 2),
        })
        st.dataframe(eval_detail, use_container_width=True, hide_index=True, height=340)

with tab_keandalan:
    st.subheader("Metrik Keandalan Data Uji & Uji Residual")
    k_c1, k_c2, k_c3, k_c4 = st.columns(4)
    k_c1.metric("MAE / MAD", f"Rp{mae_test:,.2f}")
    k_c2.metric("RMSE", f"Rp{rmse_test:,.2f}")
    k_c3.metric("MAPE", f"{mape_test:.2f}%")
    k_c4.metric("R²", f"{r2_test:.4f}")

    lb_res = acorr_ljungbox(model_train.resid[1:], lags=[5, 10, 20], return_df=True).reset_index()
    lb_res.columns = ["Lag", "Statistik Q", "p-value"]
    st.markdown("**Uji Autokorelasi Residual (Ljung-Box)**")
    st.dataframe(lb_res, use_container_width=True, hide_index=True)

with tab_perbandingan:
    st.subheader("Perbandingan Kandidat Orde ARIMA & Pembanding Naive")
    st.dataframe(grid_df[["Model", "AIC", "BIC", "LogLik"]].head(10), use_container_width=True, hide_index=True)
    naive_cmp = pd.DataFrame({
        "Model": [order_str, "Naive (Lag-1)"],
        "MAE (Rp)": [round(mae_test, 2), round(mae_h1, 2)],
        "RMSE (Rp)": [round(rmse_test, 2), round(rmse_h1, 2)],
        "MAPE (%)": [round(mape_test, 2), round(mape_h1, 2)],
    })
    st.markdown("**Perbandingan Langsung dengan Pembanding Naive (Lag-1)**")
    st.dataframe(naive_cmp, use_container_width=True, hide_index=True)
