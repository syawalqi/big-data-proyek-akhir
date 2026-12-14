# Klasifikasi Kategori POI OpenStreetMap Indonesia — Proyek Akhir Analisis Big Data

Pipeline analisis Big Data ujung-ke-ujung (*ingest → Hadoop HDFS → preprocessing PySpark → pemodelan & perbandingan 3 algoritma → evaluasi uji satu kali → dasbor web interaktif berpeta OpenStreetMap*) untuk memprediksi **123 kategori** *Point of Interest* (POI) OpenStreetMap Indonesia dari **nama tempat saja** (`name -> label`), disertai mekanisme **penolakan prediksi (*abstention*)** pada nama ambigu.

- **Dasbor Web Interaktif (Live HTTPS):** https://poi.185.205.222.202.nip.io
- **Penulis:** Galih Maulana Syawalqi (NIM `20230140248`) — Program Studi Teknologi Informasi, Universitas Muhammadiyah Yogyakarta

---

## Ringkasan Hasil Terverifikasi (`test.csv`, 30.971 Baris, Evaluasi Satu Kali)

| Pendekatan | Akurasi Uji | Macro-F1 Uji | Catatan |
| --- | ---: | ---: | --- |
| Aturan kata kunci (cakupan 57,02%) | 52,98% | 0,2510 | Pembanding non-ML dari data latih |
| Baseline Minggu 11 (`balanced` LogReg, Word 20k) | 66,73% | 0,4823 | Tidak konvergen; over-prediksi kelas kecil |
| **Model Final `B2` (Word 50k + Char 50k + SGD `sqrt`)** | **78,54%** | **0,5944** | Konvergen (`val`: 78,46% / 0,5885; inferensi 2,08 dtk) |
| **Model Final `B2` + Penolakan (`t = 40%`)** | **90,13%** | — | Menjawab **76,27%** otomatis; menolak **23,73%** nama ambigu |

Perbandingan **3 keluarga algoritma** pada data validasi (`runs/week12/run-20261129-201000/comparison.json`, seluruhnya konvergen):
- **`SGDClassifier` log-loss `sqrt` (`B2` — terpilih):** 78,46% akurasi · **0,5885 Macro-F1** · 104,7 dtk
- **`LinearSVC` terkalibrasi (`C2`):** **79,18% akurasi** · 0,5857 Macro-F1 · 953,2 dtk
- **`ComplementNB` (`C3`):** 76,26% akurasi · 0,5343 Macro-F1 · **2,5 dtk**

---

## Struktur Repositori

- `scripts/` — Skrip ekstraksi OSM (`pyosmium`), pembersihan & deduplikasi spasial 75 m (`PySpark` + HDFS), eksperimen 3 algoritma (`scripts/week12/`), uji unit, evaluasi uji satu kali, dan buku catatan uji Colab `laya-multilingual`.
- `training/` — Pembagian data bersih terstratifikasi 80/10/10 (`train.csv`, `val.csv`, `test.csv`; total 309.652 baris, 123 kategori) beserta `cleaning_report.txt`.
- `models/` — Artefak model terlatih (`week11` baseline dan `week12` model final `B2` `model.joblib` terverifikasi SHA-256).
- `runs/` — Metrik validasi & uji, matriks kebingungan, kurva penolakan (*abstention*), perbandingan algoritma, serta catatan sumber daya eksekusi.
- `dashboard/` — Server dasbor web (`dashboard/server.py`), peta OpenStreetMap interaktif (Leaflet, indeks lokal 309.652 POI + pencarian opsional Nominatim), slider ambang penolakan, dan 4 visualisasi evaluasi SVG.

---

## Cara Menjalankan Dasbor Secara Lokal

Kebutuhan utama untuk dasbor: Python 3 dengan `scikit-learn==1.9.1`, `numpy==2.5.3`, `scipy==1.18.1`, dan `joblib==1.6.0`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 dashboard/server.py
```

Kemudian buka `http://127.0.0.1:8765` di peramban (lihat `dashboard/README.md` untuk opsi port dan hosting publik).

---

## Sumber Data & Lisensi

- **Sumber:** OpenStreetMap Indonesia regional extract melalui Geofabrik (`indonesia-latest.osm.pbf`, 1,74 GB / 327,5 juta elemen, September 2026 — https://download.geofabrik.de/asia/indonesia.html).
- **Lisensi & Atribusi:** Open Database License (ODbL) — `© OpenStreetMap contributors` (https://www.openstreetmap.org/copyright).
- Berkas mentah berukuran besar (`indonesia-latest.osm.pbf`, `poi_full.csv`, `poi_sample_500k.csv`) dan virtual environment lokal dikecualikan melalui `.gitignore`.
