# Dasbor Interaktif Klasifikasi Kategori POI OpenStreetMap Indonesia

**Tautan Dasbor Publik (Live HTTPS):** https://poi.185.205.222.202.nip.io

## Menjalankan Secara Lokal

Dari root repositori (dengan Python 3 + `scikit-learn==1.9.1`, `numpy==2.5.3`, `scipy==1.18.1`, `joblib==1.6.0`), jalankan:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 dashboard/server.py
```

Buka `http://127.0.0.1:8765`. Gunakan `Ctrl+C` untuk menghentikan server.

Opsi tambahan:
- `--port 8766` — mengubah port lokal.
- `--host 127.0.0.1 --public-host domain.anda` — mengizinkan akses publik melalui *reverse proxy* HTTPS (juga dapat diatur melalui `DASHBOARD_PUBLIC_HOSTS`).

## Fitur utama (diperbarui ke `run-20261129-201000`)
- **Model aktif:** `B2_word50k_char50k_logreg_sqrt` (Word 50k + Char_wb 3–5 50k + SGD log-loss sqrt; akurasi validasi **78,46%**, Macro-F1 **0,5885**, konvergen). Hash SHA-256 `model.joblib` diverifikasi terhadap `state.json` sebelum dimuat.
- **Panel uji prediksi + ambang penolakan (abstention):** Masukkan nama tempat apa saja (termasuk typo seperti `Mesjd Al-Barokah` atau kata majemuk seperti `SUROKOPI`) dan geser ambang penolakan `5%–95%` untuk melihat kapan model menjawab otomatis atau menandai `Tidak dapat ditentukan`.
- **Peta OpenStreetMap interaktif (309.652 POI lokal + OSM Live Nominatim):** Menampilkan lokasi nyata hasil pencarian 3 tingkat (persis, semua kata, atau tempat serupa) dengan pin berkode warna (cocok vs berbeda dari tag OSM asli) serta tombol opsional pencarian langsung ke OpenStreetMap Nominatim.
- **4 visualisasi evaluasi interaktif (SVG murni tanpa CDN eksternal):**
  1. Grafik batang perbandingan 3 algoritma & baseline (dengan tombol pilih Akurasi / Macro-F1 / Keduanya + tooltip hover).
  2. Grafik garis kurva penolakan (cakupan vs akurasi) yang tersinkronisasi langsung dengan slider ambang.
  3. Heatmap matriks kebingungan 12 kategori terbesar dengan tooltip hover per sel.
  4. Ringkasan perbaikan kesalahan Minggu 11 → Minggu 12 dan pasangan kategori OSM tersisa.
