# LSTM Prediksi Stok Obat TB

Sistem prediksi stok obat tuberkulosis (TB) untuk 20 kecamatan di Kabupaten Bireuen, Aceh, menggunakan model LSTM (Long Short-Term Memory) berbasis data historis permintaan periode 2021-2024.

## Tech Stack

- Flask (web framework)
- TensorFlow / Keras (model LSTM)
- MySQL/MariaDB (penyimpanan dataset)
- Bootstrap 5

## Setup

1. Buat virtual environment dan install dependency:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Buat database MySQL/MariaDB bernama `db_lstm`, lalu import `db/db_lstm.sql`.
3. Salin `.env.example` menjadi `.env` dan sesuaikan `SECRET_KEY` serta kredensial database.
4. Jalankan aplikasi:
   ```
   python app.py
   ```
5. Buka `http://127.0.0.1:5000`.

Login admin default (dari seed database): `admin` / `admin`.

## Struktur Data

- `data/`, `uploads/` — dataset permintaan obat per kecamatan (CSV)
- `models/` — model LSTM (`.h5`) dan scaler (`.pkl`) terlatih per kecamatan
- `results/` — hasil training dan evaluasi (grafik, prediksi, metrik)
- `lstm_train.ipynb` — notebook pelatihan model
- `perhitungan_manual.ipynb` — perhitungan manual LSTM sebagai pembanding
