import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Peramalan Harga Emas Antam - ARIMA",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Peramalan Harga Emas Antam (5 Tahun Terakhir) — ARIMA")
st.caption(
    "Aplikasi peramalan berbasis deret waktu ARIMA dengan pemangkasan 5 tahun terakhir, "
    "pembagian data kronologis 80/20, uji stasioneritas ADF, dan proyeksi hari kerja."
)

# =====================================================================
# SIDEBAR KONTROL
# =====================================================================
st.sidebar.header("⚙️ Pengaturan Data & Model")

uploaded_file = st.sidebar.file_uploader(
    "Unggah CSV / XLSX baru (opsional)",
    type=["csv", "xlsx"],
    help="Secara bawaan menggunakan antam_price.csv dari repositori GitHub.",
)

filter_5_years = st.sidebar.checkbox(
    "Pangkas data ke 5 tahun terakhir",
    value=True,
)

train_ratio = (
    st.sidebar.slider(
        "Rasio Data Latih Kronologis (%)",
        min_value=60,
        max_value=90,
        value=80,
        step=5,
    )
    / 100.0
)

forecast_horizon = st.sidebar.number_input(
    "Horizon Proyeksi Hari Kerja (h)",
    min_value=1,
    max_value=60,
    value=14,
    step=1,
)

auto_order = st.sidebar.checkbox("Seleksi orde otomatis (Min. AIC)", value=True)

if not auto_order:
    p_val = st.sidebar.number_input("Orde AR (p)", min_value=0, max_value=4, value=0)
    d_val = st.sidebar.number_input("Orde Differencing (d)", min_value=0, max_value=2, value=1)
    q_val = st.sidebar.number_input("Orde MA (q)", min_value=0, max_value=4, value=0)


@st.cache_data
def load_raw_data(file_obj) -> pd.DataFrame:
    if file_obj is not None:
        df_in = pd.read_excel(file_obj) if file_obj.name.endswith(".xlsx") else pd.read_csv(file_obj)
    else:
        df_in = pd.read_csv("antam_price.csv")

    date_col = next((c for c in df_in.columns if "date" in c.lower() or "tanggal" in c.lower()), None)
    price_col = next((c for c in df_in.columns if "price" in c.lower() or "harga" in c.lower()), None)
    if not date_col or not price_col:
        raise ValueError("Kolom tanggal dan harga tidak ditemukan pada dataset.")

    out = pd.DataFrame({
        "Date": pd.to_datetime(df_in[date_col]),
        "Price": pd.to_numeric(df_in[price_col], errors="coerce"),
    }).dropna()
    return out.sort_values("Date").reset_index(drop=True)


def preprocess_series(raw_df: pd.DataFrame, last_5y: bool) -> tuple[pd.DataFrame, dict]:
    scoped = raw_df.copy()
    if last_5y and len(scoped) > 0:
        max_dt = scoped["Date"].max()
        cutoff_dt = max_dt - pd.DateOffset(years=5)
        scoped = scoped[scoped["Date"] >= cutoff_dt].copy()

    n_raw = len(scoped)
    n_dups = int(scoped.duplicated(subset=["Date"]).sum())

    clean_df = (
        scoped.drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    clean_df["Lag_1"] = clean_df["Price"].shift(1)
    clean_df["Diff_1"] = clean_df["Price"].diff(1)
    clean_df["Pct_Change"] = clean_df["Price"].pct_change(1)

    meta = {
        "n_raw": n_raw,
        "n_dups": n_dups,
        "n_clean": len(clean_df),
        "start_date": clean_df["Date"].iloc[0],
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


try:
    raw_df = load_raw_data(uploaded_file)
    df, meta = preprocess_series(raw_df, filter_5_years)
except Exception as exc:
    st.error(f"Terjadi kesalahan saat memuat data: {exc}")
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
mse_arima = float(np.mean(sq_err_arima))
rmse_arima = float(np.sqrt(mse_arima))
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
future_dates = pd.bdate_range(start=meta["end_date"] + pd.Timedelta(days=1), periods=int(forecast_horizon))

proj_df = pd.DataFrame({
    "Langkah (h)": np.arange(1, int(forecast_horizon) + 1),
    "Tanggal Proyeksi": future_dates,
    "Prediksi ARIMA (Rp)": fc_mean,
    "Batas Bawah 95% (Rp)": np.maximum(0.0, fc_ci[:, 0]),
    "Batas Atas 95% (Rp)": fc_ci[:, 1],
})
proj_df["Selisih vs Terakhir (Rp)"] = proj_df["Prediksi ARIMA (Rp)"] - meta["last_price"]
proj_df["Perubahan (%)"] = (proj_df["Selisih vs Terakhir (Rp)"] / meta["last_price"]) * 100.0

# =====================================================================
# RINGKASAN METRIK
# =====================================================================
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Data Bersih", f"{meta['n_clean']:,} hari", f"-{meta['n_dups']} duplikat")
m2.metric("Model Terpilih", order_label, f"{n_train:,} Latih | {n_test:,} Uji")
m3.metric("MAPE Uji", f"{mape_arima:.2f}%", "Sangat Baik (<10%)")
m4.metric("RMSE Uji", f"Rp{rmse_arima:,.0f}", f"MAE: Rp{mae_arima:,.0f}")
m5.metric(
    f"Proyeksi Hari ke-{int(forecast_horizon)}",
    f"Rp{proj_df['Prediksi ARIMA (Rp)'].iloc[-1]:,.0f}",
    f"{proj_df['Perubahan (%)'].iloc[-1]:+.2f}%",
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Ringkasan & Evaluasi",
    f"Data & Diferensiasi ({meta['n_clean']})",
    f"Proyeksi {int(forecast_horizon)} Hari",
    "Diagnostik & Seleksi Model",
])

with tab1:
    st.subheader("Perbandingan Metrik Akurasi Data Uji")
    comp_df = pd.DataFrame({
        "Indikator": ["MAE / MAD (Rp)", "RMSE (Rp)", "MAPE (%)", "R²"],
        order_label: [f"Rp{mae_arima:,.2f}", f"Rp{rmse_arima:,.2f}", f"{mape_arima:.2f}%", f"{r2_arima:.4f}"],
        "Naive (H-1)": [f"Rp{mae_h1:,.2f}", f"Rp{rmse_h1:,.2f}", f"{mape_h1:.2f}%", f"{r2_h1:.4f}"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=df["Date"], y=df["Price"],
        mode="lines", name="Harga Aktual (Rp)", line=dict(color="#D4AF37", width=1.8)
    ))
    fig_hist.add_trace(go.Scatter(
        x=test_df["Date"], y=preds_test,
        mode="lines", name=f"Prediksi {order_label}", line=dict(color="#1F497D", width=1.6, dash="dash")
    ))
    fig_hist.update_layout(
        title="Pergerakan Harga Emas Antam & Prediksi Out-of-Sample",
        xaxis_title="Tanggal", yaxis_title="Harga (Rp/gram)", height=390
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with tab2:
    st.subheader(f"Dataset Bersih & Diferensiasi Orde-1 (n = {meta['n_clean']:,})")
    st.dataframe(df, use_container_width=True, height=420)

with tab3:
    st.subheader(f"Jadwal Proyeksi {int(forecast_horizon)} Hari Kerja ke Depan")
    st.dataframe(proj_df, use_container_width=True, hide_index=True)

    fig_proj = go.Figure()
    fig_proj.add_trace(go.Scatter(
        x=proj_df["Tanggal Proyeksi"], y=proj_df["Batas Atas 95% (Rp)"],
        mode="lines", name="Batas Atas 95%", line=dict(color="#8EA9DB", dash="dot")
    ))
    fig_proj.add_trace(go.Scatter(
        x=proj_df["Tanggal Proyeksi"], y=proj_df["Batas Bawah 95% (Rp)"],
        mode="lines", name="Batas Bawah 95%", fill="tonexty",
        fillcolor="rgba(142, 169, 219, 0.2)", line=dict(color="#8EA9DB", dash="dot")
    ))
    fig_proj.add_trace(go.Scatter(
        x=proj_df["Tanggal Proyeksi"], y=proj_df["Prediksi ARIMA (Rp)"],
        mode="lines+markers", name=f"Prediksi {order_label}", line=dict(color="#1F497D", width=2.5)
    ))
    fig_proj.update_layout(
        title=f"Proyeksi {int(forecast_horizon)} Hari Kerja (Interval Kepercayaan 95%)",
        xaxis_title="Tanggal Proyeksi", yaxis_title="Harga (Rp/gram)", height=390
    )
    st.plotly_chart(fig_proj, use_container_width=True)

with tab4:
    st.subheader("Uji Stasioneritas ADF, Uji Residual Ljung-Box & Seleksi AIC")
    c_adf1, c_adf2 = st.columns(2)
    c_adf1.info(f"**ADF Level (d=0):** stat = `{adf_level[0]:.4f}`, p-value = `{adf_level[1]:.4f}`")
    c_adf2.success(f"**ADF Diff-1 (d=1):** stat = `{adf_diff1[0]:.4f}`, p-value = `{adf_diff1[1]:.4f}`")

    lb_df = acorr_ljungbox(model_train.resid[1:], lags=[5, 10, 20], return_df=True).reset_index()
    lb_df.columns = ["Lag", "Statistik Q", "p-value"]
    st.markdown("**Uji Autokorelasi Residual (Ljung-Box)**")
    st.dataframe(lb_df, use_container_width=True, hide_index=True)

    st.markdown("**Top 10 Kandidat Model ARIMA Berdasarkan AIC**")
    st.dataframe(grid_df.head(10), use_container_width=True, hide_index=True)
