# HTx Tissue Classifier

Aplikasi Streamlit untuk menampilkan hasil eksperimen seleksi fitur skripsi, menjelajahi
panel gen, memprediksi jaringan dari matriks TPM, dan melatih model baru. Aplikasi
berjalan lokal tanpa API eksternal; versi hosted di Vercel bersifat opsional.

Data berasal dari [GTEx Portal](https://gtexportal.org) V11: matriks gene TPM non-LCM
(`GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_tpm_non_lcm.gct`) dan atribut sampel
(`GTEx_Analysis_v11_Annotations_SampleAttributesDS.txt`). Rujukan: GTEx Consortium,
"The GTEx Consortium atlas of genetic regulatory effects across human tissues,"
*Science*, 369(6509), 1318–1330, 2020, doi: 10.1126/science.aaz1776.

## Fitur

- **Ringkasan**: hasil validasi silang 16 konfigurasi dan evaluasi holdout model
  terpilih dibanding baseline. Semua angka dibaca dari ekspor notebook, tidak dihitung ulang.
- **Prediksi Jaringan**: audit input, lalu probabilitas 13 jaringan dengan jumlah
  putaran boosting yang dapat diisi (1 sampai total putaran model); hasil dapat diunduh sebagai CSV.
- **Panel Gen**: panel model final dan panel setiap fold (ANOVA, MI, L1), diagnostik
  metode, dan stabilitas Jaccard antar-fold.
- **Latih Model**: melatih model pada data sendiri atau 807 sampel development
  notebook, dengan CV berbasis donor opsional (2–10 fold). Worker berjalan terpisah dan
  dapat di-Pause, Resume, Stop, atau dilanjutkan dari checkpoint.
- **Hasil Pelatihan**: gallery model yang lolos verifikasi dan status setiap proses.
- **Kamus Biologi**: istilah biologi molekuler dan 13 jaringan, dapat dibaca offline.
- **Workspace** memisahkan dataset, run, dan model pengguna. Workspace **Default**
  memuat hasil lama, dan hanya satu worker training yang dapat aktif sekaligus.

## Menjalankan

Aplikasi memakai Python 3.12 di `.venv`, terpisah dari environment notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Aplikasi terbuka di `http://127.0.0.1:8501` dan hanya menerima koneksi lokal.
Telemetri dan pemantauan berkas dimatikan di `.streamlit/config.toml`, jadi mulai ulang
server setelah kode diubah.

| Tugas | Perintah |
| --- | --- |
| Versi jendela desktop (pasang `requirements-desktop.txt`) | `.\.venv\Scripts\python.exe desktop.py` |
| Memulihkan data development notebook tanpa GCT asli | `python -m scripts.bundled_training_data restore` |
| Memeriksa worker training dengan fit ANOVA singkat | `python desktop.py --check-training` |
| Pengujian otomatis | `.\.venv\Scripts\python.exe -m pytest tests -q` |

Executable `.exe` tidak dapat dibuat ulang dari repository ini; lihat
[docs/DESKTOP.md](docs/DESKTOP.md) untuk runtime desktop.

## Format input prediksi

- CSV, TSV, atau GCT berisi **TPM mentah non-negatif**, dalam salah satu orientasi:
  baris = sampel dengan kolom pertama `SAMPID`, atau baris = gen dengan kolom pertama
  Ensembl gene ID.
- Gen dicocokkan dengan stable ID Ensembl, sehingga suffix versi boleh berbeda.
- Nilai negatif, tak hingga, non-numerik, dan ID duplikat ditolak. Gen model yang
  tidak tersedia diisi median training dan dilaporkan secara eksplisit.
- Ambang pengingat kelengkapan dan ekspresi nonzero (bawaan 90%) tidak memblokir
  prediksi. Aturan lengkap: [docs/prediction-input-policy.md](docs/prediction-input-policy.md).

## Memperbarui data dari notebook

Jalankan dari folder aplikasi setelah hasil notebook berubah. Setiap ekspor memeriksa
fingerprint eksperimen dan identitas fold, tanpa melatih ulang model; aplikasi tidak
membaca checkpoint joblib.

| Ekspor | Perintah | Hasil |
| --- | --- | --- |
| Model terpilih (`model_bundle/`) | `python -m scripts.export_model_bundle` | Harus berakhir `status: validated`, selisih metrik terhadap notebook ≤ `1e-10` |
| Diagnostik selector | `.\.venv\Scripts\python.exe -m scripts.export_selector_diagnostics` | Berkas diagnostik dan manifest hash |
| Panel gen CV | `.\.venv\Scripts\python.exe -m scripts.export_cv_gene_panels` | `data/cv_gene_rankings.csv.gz` dan manifestnya |

`export_model_bundle` dijalankan dari environment tesis dengan pandas, NumPy, joblib,
dan XGBoost 3.2.0. Model inferensi aplikasi adalah konfigurasi seleksi fitur terbaik
yang dilatih ulang pada seluruh data development; baseline hanya pembanding.

## Struktur

```text
main.py, desktop.py, cloud_app.py   Entry point lokal, desktop, dan hosted
gtex_explorer/
  ui/                 Halaman, komponen, tema, dan pengelolaan workspace
  inference/          Parsing, audit input, dan prediksi
  experiments/        Tabel hasil, panel gen, dan diagnostik notebook
  training/           Data, konfigurasi, worker, checkpoint, dan gallery
  platform/           Path, runtime desktop, registry model, workspace, dan cloud
scripts/              Ekspor notebook dan persiapan deployment
tests/                Pengujian otomatis
data/                 Tabel hasil eksperimen dan contoh input
model_bundle/, baseline_bundle/   Model terpilih dan baseline
resources/            Data development notebook terkompresi
```

Dataset unggahan, workspace, model pengguna, kredensial, dan cache tidak disimpan di
repository. Lokasi state aplikasi dapat diganti dengan `GTEX_DESKTOP_STATE_DIR`.

## Deployment Vercel

Versi hosted memakai `cloud_app.py` dan worker terpisah
(`python -m gtex_explorer.platform.cloud.daemon`). Jangan menyimpan `.env.local` atau
`.vercel/` ke Git. Build yang berhasil belum berarti penyimpanan dan training cloud
terverifikasi; status terbaru ada di
[docs/deployment-readiness-vercel.md](docs/deployment-readiness-vercel.md).

## Dokumentasi lain

- [docs/APP_REQUIREMENTS.md](docs/APP_REQUIREMENTS.md): kebutuhan aplikasi
- [docs/MODEL_CONTRACT.md](docs/MODEL_CONTRACT.md): kontrak bundle model
- [docs/design-qa.md](docs/design-qa.md) dan
  [design/experimental-ui-design-review.md](design/experimental-ui-design-review.md):
  verifikasi visual dan dasar desain antarmuka
