# Klasifikasi churn pelanggan E-Commerce — Grup 8

Alexander Rockford, Celine Claribel, dan Sutan Rangga.

**Demo publik:** [Dashboard Streamlit](https://grup8-ecommerce-churn.streamlit.app/)

## Menjalankan aplikasi

Gunakan Python 3.13. Ekstrak ZIP, lalu buka terminal di folder yang berisi app.py.

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Buka http://localhost:8501 untuk menggunakan dashboard.

- **Simulasi** menghitung skor untuk satu profil dan memungkinkan profil ditambahkan ke antrean.
- **Skor batch** menyediakan profil contoh dan templat CSV untuk menilai hingga 2.000 profil. Pilih nomor profil input yang ingin dimasukkan ke antrean.
- **Antrean tinjauan** mengatur prioritas, catatan, dan perubahan status beberapa profil sekaligus. Unduh cadangan untuk memulihkan hingga 5.000 profil, serta ekspor riwayat perubahan sesi secara terpisah.
- **Eksplorasi data** membandingkan segmen dan menampilkan status langganan per bulan atau kuartal pesanan pada dataset sintetis.
- **Evaluasi model** membandingkan metrik latih, validasi silang, dan uji, serta dampak pilihan ambang.

## Menjalankan ulang notebook

Gunakan file CSV dari paket. Buka Group8_FinalProject_Revisi.ipynb dari direktori yang sama dengan CSV, lalu pilih **Run All** dengan kernel Python 3.13.

    python -m pip install -r requirements.txt
    python -m pip install matplotlib seaborn ipykernel jupyterlab
    python -m jupyterlab

Notebook memuat teori, EDA, pemodelan, evaluasi, dan kesimpulan. Aplikasi memakai pipeline Random Forest dan ambang 0,50 dari `churn_model.joblib`. Lihat bagian 3–4 notebook untuk fitur dan EDA serta bagian 5–6 untuk konfigurasi model dan hasil evaluasi.

## Menerbitkan di Streamlit Community Cloud

1. Buat atau pilih repository GitHub yang dapat diakses oleh akun Streamlit kelompok.
2. Tambahkan `app.py`, `workspace.py`, `insights.py`, `requirements.txt`, `churn_model.joblib`, `grafik_notebook.zip`, `E_Commerce_Customer_Insights_and_Churn_Dataset.csv`, dan `.streamlit/config.toml` dengan struktur direktori yang sama ke root repository.
3. Di [Streamlit Community Cloud](https://share.streamlit.io/), klik **Create app**, lalu pilih repository, branch, dan app.py sebagai **Main file path**.
4. Di **Advanced settings**, pilih Python 3.13. Klik **Deploy**.
5. Uji **Hitung skor** dan buka **Eksplorasi data** dari URL hasil deployment.

[Panduan deployment resmi Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

Dataset berasal dari ZIP yang diberikan untuk praktikum. [Halaman dataset E-Commerce Churn Dataset 2025](https://www.kaggle.com/datasets/nabihazahid/e-commerce-customer-insights-and-churn-dataset)
Dataset sintetis Kaggle diperbarui 23 Agustus 2025 (WIB) dan berlisensi Apache 2.0.
