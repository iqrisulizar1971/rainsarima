import streamlit as st
import pandas as pd
import numpy as np
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Dashboard SARIMA Curah Hujan",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DASHBOARD PREDIKSI CURAH HUJAN (SARIMA)")

# Fungsi Load Data dengan Cache & Multi-Path Fallback
@st.cache_data
def load_clean_data():
    # Daftar jalur pencarian dataset (di dalam folder data/ maupun root)
    possible_paths = [
        os.path.join("data", "CHPasuruanBLN.xlsx"),
        os.path.join("data", "CHPasuruanBLN.xlsx - Sheet1.csv"),
        "CHPasuruanBLN.xlsx",
        "CHPasuruanBLN.xlsx - Sheet1.csv"
    ]
    
    file_path = None
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            break
            
    if file_path is None:
        st.error("File dataset tidak ditemukan di folder 'data/' maupun di direktori utama.")
        st.stop()

    try:
        if file_path.endswith('.xlsx'):
            data = pd.read_excel(file_path, usecols=['Bulan', 'Curah Hujan'])
        else:
            data = pd.read_csv(file_path, usecols=['Bulan', 'Curah Hujan'])
    except Exception as e:
        st.error(f"Gagal membaca file dataset ({file_path}): {e}")
        st.stop()
    
    data['Bulan'] = pd.to_datetime(data['Bulan'])
    data.set_index('Bulan', inplace=True)
    data = data.asfreq('MS')
    return data

full_data = load_clean_data()
available_dates = full_data.index.strftime('%Y-%m').tolist()

# Sidebar Filter Tanggal
st.sidebar.header("⚙️ Filter Rentang Waktu")
start_filter = st.sidebar.selectbox("Dari Bulan/Tahun", available_dates, index=0)
end_filter = st.sidebar.selectbox("Sampai Bulan/Tahun", available_dates, index=len(available_dates)-1)

if start_filter > end_filter:
    start_filter, end_filter = end_filter, start_filter

data = full_data.loc[start_filter:end_filter].copy()

if len(data) < 15:
    st.sidebar.warning("Data terfilter terlalu sedikit. Menampilkan seluruh data.")
    data = full_data.copy()
    start_filter = available_dates[0]
    end_filter = available_dates[-1]

# --- KALKULASI & PENGOLAHAN DATA ---

# 1. Informasi Model
jumlah_data = len(data)
months_id = {
    1: 'Januari', 2: 'Februari', 3: 'Maret', 4: 'April', 5: 'Mei', 6: 'Juni',
    7: 'Juli', 8: 'Agustus', 9: 'September', 10: 'Oktober', 11: 'November', 12: 'Desember'
}
periode_data = f"{months_id[data.index[0].month]} {data.index[0].year} - {months_id[data.index[-1].month]} {data.index[-1].year}"
model_terbaik = "SARIMA(1,0,1)x(1,0,1)₁₂"

# 2. Uji Stasioneritas (ADF Test)
try:
    adf_result = adfuller(data['Curah Hujan'].dropna())
    adf_stat = round(adf_result[0], 4)
    p_value = round(adf_result[1], 4)
    crit_5 = round(adf_result[4]['5%'], 4)
    status_stasioner = "Stasioner (Menerima H1)" if p_value < 0.05 else "Tidak Stasioner (Menerima H0)"
except Exception:
    adf_stat, p_value, crit_5, status_stasioner = "-", "-", "-", "Gagal Uji"

# 3. Evaluasi Model (12 Bulan Terakhir)
train = data.iloc[:-12]
test = data.iloc[-12:]

model_eval = SARIMAX(train['Curah Hujan'], order=(1,0,1), seasonal_order=(1,0,1,12))
fit_eval = model_eval.fit(disp=False)
forecast_eval = fit_eval.forecast(steps=12)

rmse = np.sqrt(mean_squared_error(test['Curah Hujan'], forecast_eval))
mae = mean_absolute_error(test['Curah Hujan'], forecast_eval)
mape = np.mean(np.abs((test['Curah Hujan'] - forecast_eval) / np.where(test['Curah Hujan'] == 0, 1, test['Curah Hujan']))) * 100

# 4. Forecast Masa Depan
final_model = SARIMAX(data['Curah Hujan'], order=(1,0,1), seasonal_order=(1,0,1,12))
final_fit = final_model.fit(disp=False)
future_forecast = final_fit.forecast(steps=12)

future_dates = pd.date_range(start=data.index[-1], periods=13, freq='MS')[1:]
future_df = pd.DataFrame({'Curah Hujan (mm)': np.round(future_forecast, 2)}, index=future_dates)
future_df.index = future_df.index.strftime('%Y-%m')

# --- TAMPILAN DASHBOARD (3 KOLOM SEJAJAR) ---

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📁 Informasi Model")
    st.info(f"**Jumlah Data:** {jumlah_data} Bulan\n\n**Periode:** {periode_data}\n\n**Model:** {model_terbaik}")

with col2:
    st.subheader("📈 Uji Stasioneritas (ADF)")
    st.write(f"**ADF Statistic:** {adf_stat}")
    st.write(f"**P-Value:** {p_value}")
    st.write(f"**Critical Value (5%):** {crit_5}")
    if "Tidak" in status_stasioner:
        st.error(f"Status: {status_stasioner}")
    else:
        st.success(f"Status: {status_stasioner}")

with col3:
    st.subheader("🎯 Hasil Evaluasi Model")
    st.metric("RMSE", f"{round(rmse, 3)} mm")
    st.metric("MAE", f"{round(mae, 3)} mm")
    st.metric("MAPE", f"{round(mape, 2)} %")

st.divider()

# --- GRAFIK & TABEL HASIL PREDIKSI ---

col_chart, col_table = st.columns([2, 1])

with col_chart:
    st.subheader("📉 Grafik Tren & Hasil Prediksi Curah Hujan")
    
    df_plot = pd.DataFrame(index=data.index.union(future_dates))
    df_plot['Aktual / Historis'] = data['Curah Hujan']
    df_plot['Simulasi Evaluasi'] = pd.Series(forecast_eval, index=test.index)
    df_plot['Forecast Masa Depan'] = pd.Series(future_forecast, index=future_dates)
    
    st.line_chart(df_plot)

with col_table:
    st.subheader("📋 Prediksi 12 Bulan Ke Depan")
    st.dataframe(future_df, use_container_width=True)
