---
title: Dashboard Keuangan Kampanye Deposito
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Dashboard Keuangan Kampanye Deposito Berjangka

Proyek UAS Lab Teknologi Keuangan, Universitas Diponegoro. Dashboard Gradio untuk memantau pendapatan, biaya, laba, ROI, dan arus kas kampanye telemarketing deposito, serta memilih nasabah yang layak dihubungi dengan model prediksi.

## Fitur
| Tab | Isi |
|---|---|
| Analisis Keuangan | KPI keuangan, perbandingan skenario, kurva laba, arus kas, volatilitas ROI, sensitivitas |
| Ringkasan Data | Komposisi, perjalanan kampanye 2008-2010, profil nasabah, kualitas data |
| Prediksi Nasabah | Skor prospek dan perkiraan laba untuk satu nasabah |
| Perbandingan Model | Logistic Regression, KNN, Random Forest, dan uji ketahanan |
| Faktor dan Korelasi | Importance, koefisien korelasi 12 faktor, matriks korelasi, koefisien regresi |
| Prediksi Banyak (CSV) | Skor untuk banyak nasabah sekaligus, hasil bisa diunduh |

## Struktur
```
app.py                              aplikasi Gradio
dashboard_keuangan_deposito.ipynb   versi notebook dengan penjelasan
bank.csv                            dataset (45.211 baris, 17 kolom)
contoh_nasabah.csv                  contoh untuk tab CSV
requirements.txt                    daftar library
```

## Cara menjalankan
**Lokal:** `pip install -r requirements.txt`, lalu `python app.py`, dan buka http://127.0.0.1:7860. Pelatihan model saat awal perlu waktu sebentar.

**Google Colab:** buka file `.ipynb`, lalu pilih Runtime > Run all.

## Data dan asumsi
Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0). Salinan diambil dari GitHub PyCaret.

Data bersifat statis. Biaya per kontak (€5), nominal deposito (€3.000), margin bunga (2% per tahun), dan tenor (12 bulan) adalah **asumsi**, bukan bagian dari dataset, dan bisa diubah di dashboard.
