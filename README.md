# RainSARIMA Dashboard

Dashboard web (Flask) untuk model prediksi curah hujan berbasis SARIMA,
dibangun dari `CHPasuruanBLN.xlsx` dan pipeline pada `SARIMA_MODEL.ipynb`.

## Cara Menjalankan

```bash
cd rainsarima
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Lalu buka **http://127.0.0.1:5000** di browser.

## Struktur

```
rainsarima/
├── app.py                  # Backend Flask + pipeline SARIMA
├── data/
│   └── CHPasuruanBLN.xlsx  # Data curah hujan bulanan (2006–2025)
├── templates/
│   ├── base.html           # Layout sidebar + topbar
│   ├── dashboard.html      # Halaman utama (sesuai desain)
│   ├── analisis.html       # Analisis Time Series
│   ├── stasioneritas.html  # Detail Uji ADF
│   ├── evaluasi.html       # Detail Evaluasi Model
│   └── forecast.html       # Forecast 12 bulan ke depan + tabel
├── static/css/style.css
└── requirements.txt
```

## Apa yang dijalankan `app.py`

Persis mengikuti alur `SARIMA_MODEL.ipynb`:
1. Load `CHPasuruanBLN.xlsx` (kolom `Bulan`, `Curah Hujan`)
2. Uji stasioneritas dengan **ADF Test**
3. Split data 80% training / 20% testing
4. Fit **SARIMA(1,0,1)(1,0,1)[12]** pada data training
5. Evaluasi: **MAE, RMSE, MAPE (sMAPE), R²** pada data testing
6. Fit ulang model pada seluruh data, lalu **forecast 12 bulan ke depan**

Model di-fit sekali saat aplikasi start dan disimpan di memori (cache).
Buka `GET /api/refresh` untuk fit ulang model kalau data diganti.

## Catatan tentang MAPE

Data curah hujan punya banyak bulan kemarau dengan nilai mendekati 0 mm.
MAPE konvensional jadi tidak stabil pada kondisi ini (pembagi mendekati nol),
sehingga dashboard ini memakai **sMAPE (symmetric MAPE)** yang lebih stabil
dan tetap ditampilkan dengan label "MAPE" di kartu ringkas, dengan catatan
metodenya di halaman Evaluasi Model. Angka RMSE/MAE/R² dihitung standar.

## Order Model

Order `(p,d,q)=(1,0,1)` dan `(P,D,Q,s)=(1,0,1,12)` diambil langsung dari
hasil identifikasi ACF/PACF di notebook `SARIMA_MODEL.ipynb`. Kalau Anda
ingin mencoba order lain, ubah `ORDER` dan `SEASONAL_ORDER` di `app.py`.
