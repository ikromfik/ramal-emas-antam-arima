import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# Kompatibilitas frekuensi akhir bulan lintas versi Pandas ('ME' pada Pandas >= 2.2, 'M' pada versi lama)
_pd_ver = tuple(int(x) for x in pd.__version__.split(".")[:2])
MONTH_END_FREQ = "ME" if _pd_ver >= (2, 2) else "M"

st.set_page_config(
    page_title="Peramalan Harga Emas Antam",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# CUSTOM CSS UNTUK TAMPILAN MODERN & BERSIH
# =====================================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .hero-box {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        border-left: 5px solid #D4AF37;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# HEADER HERO SIMPEL & MODERN
# =====================================================================
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">Peramalan Harga Emas Antam — Model ARIMA</p>
        <p class="hero-sub">Analisis deret waktu 5 tahun terakhir dengan seleksi orde AIC otomatis & proyeksi jangka pendek maupun bulanan.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_raw_data(csv_path: str = "antam_price.csv") -> pd.DataFrame:
    df_in = pd.read_csv(csv_path)
    date_col = next((c for c in df_in.columns if "date" in c.lower() or "tanggal" in c.lower()), None)
    price_col = next((c for c in df_in.columns if "price" in c.lower() or "harga" in c.lower()), None)
    if not date_col or not price_col:
        raise ValueError("Kolom tanggal dan harga tidak ditemukan pada dataset antam_price.csv.")

    out = pd.DataFrame({
        "Date": pd.to_datetime(df_in[date_col]),
        "Price": pd.to_numeric(df_in[price_col], errors="coerce"),
    }).dropna()
    return out.sort_values("Date").reset_index(drop=True)


def prepare_series(raw_df: pd.DataFrame, last_5y: bool, mode: str, agg_opt: str) -> tuple[pd.DataFrame, dict]:
    scoped = raw_df.copy()
    if last_5y and len(scoped) > 0:
        max_dt = scoped["Date"].max()
        cutoff_dt = max_dt - pd.DateOffset(years=5)
        scoped = scoped[scoped["Date"] >= cutoff_dt].copy()

    n_raw = len(scoped)
    n_dups = int(scoped.duplicated(subset=["Date"]).sum())
    daily_df = (
        scoped.drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if mode == "Bulanan":
        monthly_grp = (
            daily_df.set_index("Date")["Price"]
            .resample(MONTH_END_FREQ)
            .agg(["last", "mean", "count"])
            .dropna()
            .reset_index()
        )
        monthly_full = monthly_grp[monthly_grp["count"] >= 5].copy().reset_index(drop=True)
        price_series = monthly_full["mean"] if agg_opt == "Rata-rata Bulanan" else monthly_full["last"]

        clean_df = pd.DataFrame({
            "Date": monthly_full["Date"],
            "Periode": monthly_full["Date"].dt.strftime("%Y-%m"),
            "Price": price_series.astype(float),
            "Hari_Observasi": monthly_full["count"],
        })
    else:
        clean_df = pd.DataFrame({
            "Date": daily_df["Date"],
            "Periode": daily_df["Date"].dt.strftime("%Y-%m-%d"),
            "Price": daily_df["Price"].astype(float),
        })

    clean_df["Lag_1"] = clean_df["Price"].shift(1)
    clean_df["Diff_1"] = clean_df["Price"].diff(1)
    clean_df["Pct_Change"] = clean_df["Price"].pct_change(1)

    meta = {
        "n_raw": n_raw,
        "n_dups": n_dups,
        "n_clean": len(clean_df),
        "start_period": clean_df["Periode"].iloc[0],
        "end_period": clean_df["Periode"].iloc[-1],
        "end_date": clean_df["Date"].iloc[-1],
        "last_price": float(clean_df["Price"].iloc[-1]),
    }
    return clean_df, meta


@st.cache_data
def search_arima_grid(train_prices: tuple[float, ...]) -> pd.DataFrame:
    arr = np.asarray(train_prices, dtype=float)
    rows = []
    for p in range(0, 4):
        for d in [1, 2]:
            for q in range(0, 4):
                try:
                    fit_m = ARIMA(arr, order=(p, d, q)).fit()
                    rows.append({
                        "Model": f"ARIMA({p},{d},{q})",
                        "p": p,
                        "d": d,
                        "q": q,
                        "AIC": float(fit_m.aic),
                        "BIC": float(fit_m.bic),
                        "LogLik": float(fit_m.llf),
                    })
                except Exception:
                    continue
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


# =====================================================================
# BAR KONTROL HORIZONTAL YANG RINGKAS & SIMPEL
# =====================================================================
with st.container(border=True):
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.3, 1.3, 1.1, 1.1])
    with ctrl1:
        freq_mode = st.selectbox(
            "Jangka Peramalan",
            options=["Bulanan", "Harian (Hari Kerja)"],
            index=0,
        )
    with ctrl2:
        if freq_mode == "Bulanan":
            agg_method = st.selectbox(
                "Basis Harga Bulanan",
                options=["Penutupan Akhir Bulan", "Rata-rata Bulanan"],
                index=0,
            )
            unit_label = "Bulan"
            default_h, max_h = 6, 24
        else:
            agg_method = "Harian"
            st.selectbox("Basis Harga", options=["Harga Harian"], disabled=True)
            unit_label = "Hari Kerja"
            default_h, max_h = 14, 60
    with ctrl3:
        forecast_horizon = st.number_input(
            f"Horizon ({unit_label})",
            min_value=1,
            max_value=max_h,
            value=default_h,
            step=1,
        )
    with ctrl4:
        window_opt = st.selectbox(
            "Rentang Data",
            options=["5 Tahun Terakhir", "Semua Data"],
            index=0,
        )

# Opsi lanjutan tersimpan rapi di sidebar (tertutup secara default)
st.sidebar.header("Parameter Lanjutan")
train_ratio = st.sidebar.slider("Rasio Data Latih (%)", 60, 90, 80, 5) / 100.0
auto_order = st.sidebar.checkbox("Seleksi Orde Otomatis (Min. AIC)", value=True)
if not auto_order:
    p_val = st.sidebar.number_input("Orde AR (p)", 0, 4, 2 if freq_mode == "Bulanan" else 0)
    d_val = st.sidebar.number_input("Orde Differencing (d)", 0, 2, 1)
    q_val = st.sidebar.number_input("Orde MA (q)", 0, 4, 2 if freq_mode == "Bulanan" else 0)

try:
    raw_df = load_raw_data("antam_price.csv")
    df, meta = prepare_series(raw_df, window_opt == "5 Tahun Terakhir", freq_mode, agg_method)
except Exception as exc:
    st.error(f"Gagal memuat antam_price.csv: {exc}")
    st.stop()

n_total = len(df)
n_train = int(np.floor(n_total * train_ratio))
n_test = n_total - n_train
df["Status"] = ["Data Latih" if i < n_train else "Data Uji" for i in range(n_total)]

train_df = df.iloc[:n_train].copy()
test_df = df.iloc[n_train:].copy()

adf_level = adfuller(df["Price"].values)
adf_diff1 = adfuller(df["Diff_1"].dropna().values)

grid_df = search_arima_grid(tuple(train_df["Price"].astype(float).values))
if auto_order and not grid_df.empty:
    best_p, best_d, best_q = int(grid_df.loc[0, "p"]), int(grid_df.loc[0, "d"]), int(grid_df.loc[0, "q"])
else:
    best_p, best_d, best_q = int(p_val), int(d_val), int(q_val)

order_tuple = (best_p, best_d, best_q)
order_label = f"ARIMA({best_p},{best_d},{best_q})"

model_train = ARIMA(train_df["Price"].astype(float).values, order=order_tuple).fit()
res_applied = model_train.apply(df["Price"].astype(float).values)
preds_test = np.asarray(res_applied.fittedvalues[n_train:], dtype=float)

actual_test = test_df["Price"].astype(float).values
h1_test = df["Lag_1"].iloc[n_train:].astype(float).values

err_arima = actual_test - preds_test
abs_err_arima = np.abs(err_arima)
sq_err_arima = err_arima ** 2
ape_arima = abs_err_arima / actual_test

mae_arima = float(np.mean(abs_err_arima))
rmse_arima = float(np.sqrt(np.mean(sq_err_arima)))
mape_arima = float(np.mean(ape_arima) * 100.0)
tss_test = float(np.sum((actual_test - np.mean(actual_test)) ** 2))
r2_arima = float(1.0 - (np.sum(sq_err_arima) / tss_test)) if tss_test > 0 else 0.0

mae_h1 = float(np.mean(np.abs(actual_test - h1_test)))
rmse_h1 = float(np.sqrt(np.mean((actual_test - h1_test) ** 2)))
mape_h1 = float(np.mean(np.abs(actual_test - h1_test) / actual_test) * 100.0)
r2_h1 = float(1.0 - (np.sum((actual_test - h1_test) ** 2) / tss_test)) if tss_test > 0 else 0.0

model_full = ARIMA(df["Price"].astype(float).values, order=order_tuple).fit()
fc_obj = model_full.get_forecast(steps=int(forecast_horizon))
fc_mean = np.asarray(fc_obj.predicted_mean, dtype=float)
fc_ci = np.asarray(fc_obj.conf_int(alpha=0.05), dtype=float)

if freq_mode == "Bulanan":
    future_dates = pd.date_range(
        start=meta["end_date"] + pd.DateOffset(months=1),
        periods=int(forecast_horizon),
        freq=MONTH_END_FREQ,
    )
    future_labels = future_dates.strftime("%Y-%m")
else:
    future_dates = pd.bdate_range(start=meta["end_date"] + pd.Timedelta(days=1), periods=int(forecast_horizon))
    future_labels = future_dates.strftime("%Y-%m-%d")

proj_df = pd.DataFrame({
    "Langkah (h)": np.arange(1, int(forecast_horizon) + 1),
    "Periode Proyeksi": future_labels,
    "Prediksi ARIMA (Rp)": fc_mean,
    "Batas Bawah 95% (Rp)": np.maximum(0.0, fc_ci[:, 0]),
    "Batas Atas 95% (Rp)": fc_ci[:, 1],
})
proj_df["Selisih vs Terakhir (Rp)"] = proj_df["Prediksi ARIMA (Rp)"] - meta["last_price"]
proj_df["Perubahan (%)"] = (proj_df["Selisih vs Terakhir (Rp)"] / meta["last_price"]) * 100.0

# =====================================================================
# 4 KARTU KPI BERBINGKAI (ANGKA UTUH TANPA TERPOTONG)
# =====================================================================
k1, k2, k3, k4 = st.columns(4)
with k1:
    with st.container(border=True):
        st.metric(
            label=f"Harga Terakhir ({meta['end_period']})",
            value=f"Rp{meta['last_price']:,.0f}",
            delta=f"{meta['n_clean']:,} {unit_label.lower()} bersih",
            delta_color="off",
        )
with k2:
    with st.container(border=True):
        st.metric(
            label=f"Proyeksi {unit_label} ke-{int(forecast_horizon)} ({future_labels[-1]})",
            value=f"Rp{proj_df['Prediksi ARIMA (Rp)'].iloc[-1]:,.0f}",
            delta=f"{proj_df['Perubahan (%)'].iloc[-1]:+.2f}% vs terakhir",
        )
with k3:
    with st.container(border=True):
        st.metric(
            label="Akurasi Uji (MAPE)",
            value=f"{mape_arima:.2f}%",
            delta="Sangat Baik (<10%)" if mape_arima < 10 else "Baik (10-20%)",
        )
with k4:
    with st.container(border=True):
        st.metric(
            label="Model Optimal",
            value=order_label,
            delta=f"RMSE: Rp{rmse_arima:,.0f}",
            delta_color="off",
        )

# =====================================================================
# TABS KONTEN UTAMA
# =====================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    f"Proyeksi {int(forecast_horizon)} {unit_label}",
    "Evaluasi Historis",
    f"Dataset ({meta['n_clean']})",
    "Diagnostik Model",
])

with tab1:
    col_chart, col_tbl = st.columns([1.35, 1.0])
    with col_chart:
        fig_proj = go.Figure()
        fig_proj.add_trace(go.Scatter(
            x=proj_df["Periode Proyeksi"], y=proj_df["Batas Atas 95% (Rp)"],
            mode="lines", name="Batas Atas 95%", line=dict(color="#94A3B8", width=1, dash="dot")
        ))
        fig_proj.add_trace(go.Scatter(
            x=proj_df["Periode Proyeksi"], y=proj_df["Batas Bawah 95% (Rp)"],
            mode="lines", name="Batas Bawah 95%", fill="tonexty",
            fillcolor="rgba(197, 155, 39, 0.14)", line=dict(color="#94A3B8", width=1, dash="dot")
        ))
        fig_proj.add_trace(go.Scatter(
            x=proj_df["Periode Proyeksi"], y=proj_df["Prediksi ARIMA (Rp)"],
            mode="lines+markers", name=f"Prediksi {order_label}",
            line=dict(color="#C59B27", width=3), marker=dict(size=7, color="#1E293B")
        ))
        fig_proj.update_layout(
            title=f"Tren Proyeksi {int(forecast_horizon)} {unit_label} ke Depan",
            xaxis_title="Periode", yaxis_title="Harga (Rp/gram)",
            template="plotly_white", height=400, margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_proj, use_container_width=True)

    with col_tbl:
        st.markdown(f"**Tabel Hasil Proyeksi ({unit_label})**")
        disp_proj = proj_df[["Periode Proyeksi", "Prediksi ARIMA (Rp)", "Batas Bawah 95% (Rp)", "Batas Atas 95% (Rp)", "Perubahan (%)"]].copy()
        st.dataframe(
            disp_proj.style.format({
                "Prediksi ARIMA (Rp)": "Rp{:,.0f}",
                "Batas Bawah 95% (Rp)": "Rp{:,.0f}",
                "Batas Atas 95% (Rp)": "Rp{:,.0f}",
                "Perubahan (%)": "{:+.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
            height=360,
        )

with tab2:
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=df["Periode"], y=df["Price"],
        mode="lines+markers" if freq_mode == "Bulanan" else "lines",
        name="Harga Aktual (Rp)", line=dict(color="#C59B27", width=2.2)
    ))
    fig_hist.add_trace(go.Scatter(
        x=test_df["Periode"], y=preds_test,
        mode="lines+markers" if freq_mode == "Bulanan" else "lines",
        name=f"Prediksi Uji {order_label}", line=dict(color="#0F172A", width=2, dash="dash")
    ))
    fig_hist.update_layout(
        title=f"Aktual vs Prediksi Data Uji ({n_test} {unit_label})",
        xaxis_title="Periode", yaxis_title="Harga (Rp/gram)",
        template="plotly_white", height=380, margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    comp_df = pd.DataFrame({
        "Metrik Evaluasi": ["MAE / MAD (Rp)", "RMSE (Rp)", "MAPE (%)", "Koefisien Determinasi (R²)"],
        order_label: [f"Rp{mae_arima:,.2f}", f"Rp{rmse_arima:,.2f}", f"{mape_arima:.2f}%", f"{r2_arima:.4f}"],
        "Naive (Lag-1)": [f"Rp{mae_h1:,.2f}", f"Rp{rmse_h1:,.2f}", f"{mape_h1:.2f}%", f"{r2_h1:.4f}"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab3:
    st.dataframe(df.drop(columns=["Date"]), use_container_width=True, height=420)

with tab4:
    c_adf1, c_adf2 = st.columns(2)
    c_adf1.info(f"**ADF Level (d=0):** stat = `{adf_level[0]:.4f}` | p-value = `{adf_level[1]:.4f}`")
    c_adf2.success(f"**ADF Diff-1 (d=1):** stat = `{adf_diff1[0]:.4f}` | p-value = `{adf_diff1[1]:.4f}`")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("**Uji Autokorelasi Residual (Ljung-Box)**")
        lb_df = acorr_ljungbox(model_train.resid[1:], lags=[5, 10, 20], return_df=True).reset_index()
        lb_df.columns = ["Lag", "Statistik Q", "p-value"]
        st.dataframe(lb_df, use_container_width=True, hide_index=True)
    with col_d2:
        st.markdown("**Top 10 Kandidat Model (AIC Terendah)**")
        st.dataframe(grid_df[["Model", "AIC", "BIC"]].head(10), use_container_width=True, hide_index=True)
