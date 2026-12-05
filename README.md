# Sistem Pemantau & Prakiraan Amonia (NH3) Kolam Mini Ikan Nila

Sistem pemantauan dan prakiraan konsentrasi amonia (`nh3_mgl`) 30 menit ke depan untuk kolam ikan nila berbasis IoT ESP32, Firebase Realtime Database, model **FEDformer** (`latih_terus.py`), loop prediksi 5 menitan (`predict_loop.py`) ke SQLite, dan dasbor **Streamlit** (`dashboard.py`) yang dapat dijalankan secara lokal maupun dipublikasikan online via GitHub + Streamlit Community Cloud.

---

## 1. Struktur Komponen Utama

- `config.py` — Konfigurasi terpusat (ambang `BATAS_WASPADA = 0.05`, `BATAS_BAHAYA = 0.20`, path SQLite, Firebase RTDB, serta pembacaan `.env`).
- `latih_terus.py` — Proses training FEDformer berkelanjutan, evaluasi validasi/uji adil terhadap Naif dan model aktif, serta penulisan artefak ke `artifacts/`.
- `predict_loop.py` — Loop inferensi setiap 5 menit (+45 detik setelah kelipatan 5 menit) yang menyimpan prakiraan, aktual 14 hari terakhir, pengisian galat tertunda, cek MAE bergulir 6 jam, dan detak jantung proses ke `riwayat.db`.
- `dashboard.py` — Dasbor Streamlit + Plotly berbahasa Indonesia, auto-refresh tiap 1 menit, nyaman dibuka di HP.
- `simulasi.py` — Harness pengujian dipercepat dari folder `sim/` terpisah untuk demo/uji end-to-end tanpa menunggu berhari-hari.
- `jalankan_semua.bat` — Peluncur 3 proses terpisah di Windows menggunakan environment conda `fedformer`.

---

## 2. Instalasi di Windows (Conda `fedformer`)

Seluruh skrip dijalankan dari dalam folder `Time-Series-Library`.

1. Buka **Anaconda Prompt** dan aktifkan environment conda Anda:
   ```bat
   conda activate fedformer
   cd path\ke\Time-Series-Library
   ```
2. Pasang paket tambahan yang dibutuhkan:
   ```bat
   pip install -r requirements.txt
   ```
3. Pastikan `data_amonia.csv` (berisi kolom `waktu`, `nh3_mgl`, `suhu`, `ph`, `catatan`) sudah berada di folder `Time-Series-Library` atau unggah langsung melalui panel kontrol di dasbor.

---

## 3. Konfigurasi Firebase Realtime Database (Aman Tanpa Hardcode)

1. Salin `.env.example` menjadi `.env`:
   ```bat
   copy .env.example .env
   ```
2. Unduh file JSON **Service Account** dari Firebase Console (**Project Settings → Service Accounts → Generate new private key**) dan simpan di folder aman di luar repositori (atau folder proyek yang diabaikan `.gitignore`).
3. Buka `.env` dan isi `FIREBASE_KUNCI` dengan path file JSON tersebut serta pastikan `FIREBASE_URL` dan `FIREBASE_PATH` sesuai node data ESP32 Anda:
   ```env
   FIREBASE_TIPE="rtdb"
   FIREBASE_URL="https://amonia-projet-ta-default-rtdb.asia-southeast1.firebasedatabase.app"
   FIREBASE_PATH="device/history"
   FIREBASE_FIELD_SUHU="suhu_c"
   FIREBASE_FIELD_CATATAN="status"
   FIREBASE_KUNCI="path\ke\file-service-account-anda.json"
   FIREBASE_PREDIKSI_PATH="prediksi_live"
   SYNC_PREDIKSI_KE_FIREBASE="1"
   ```
   > **Keamanan:** Jangan pernah menuliskan path file kunci atau isi JSON service account ke kode sumber, `README.md`, atau melakukan `git commit` atas file kunci tersebut.

---

### 3B. Konfigurasi Notifikasi Bot Telegram (Opsional)

Untuk menerima peringatan otomatis di Telegram saat kadar NH3 aktual atau prakiraan 30 menit ke depan memasuki zona **Waspada** (`>= 0.05 mg/L`) atau **Bahaya** (`>= 0.20 mg/L`):

1. Buat bot baru lewat `@BotFather` di Telegram untuk mendapatkan `TELEGRAM_BOT_TOKEN`, lalu kirim pesan `/start` ke bot Anda.
2. Cek ID chat Anda lewat `@userinfobot` untuk mendapatkan `TELEGRAM_CHAT_ID`.
3. Tambahkan ke berkas `.env` (dan ke bagian `[telegram]` pada Secrets Streamlit Cloud bila ingin tombol tes online):
   ```env
   TELEGRAM_AKTIF="1"
   TELEGRAM_BOT_TOKEN="ISI_TOKEN_BOT_ANDA"
   TELEGRAM_CHAT_ID="ISI_CHAT_ID_ANDA"
   TELEGRAM_JEDA_MENIT="30"
   ```
4. Uji koneksi langsung dari terminal:
   ```bat
   python predict_loop.py --uji-telegram
   ```

---

## 4. Cara Menjalankan di Windows

### Cara Cepat (Otomatis 3 Jendela)
Klik dua kali `jalankan_semua.bat` atau jalankan dari **Anaconda Prompt** di folder `Time-Series-Library`:
```bat
jalankan_semua.bat
```
Skrip ini akan membuka tiga jendela terpisah di environment `fedformer`:
1. `python latih_terus.py --terus`
2. `python predict_loop.py`
3. `streamlit run dashboard.py`

### Menjalankan Otomatis Saat Windows Menyala (Task Scheduler) & Mencegah Sleep

#### A. Agar Komputer Tidak Sleep
1. Buka **Control Panel → Power Options** (atau **Settings → System → Power & battery**).
2. Pada bagian **Screen and sleep**, ubah **Put the computer to sleep** (Plugged in) menjadi **Never**.
3. Di **Advanced power settings**, pastikan **Hard disk → Turn off hard disk after** diset ke `0` (Never) dan **USB selective suspend** ke **Disabled** bila memakai modem/Wi-Fi USB.

#### B. Menjalankan Otomatis via Windows Task Scheduler
1. Buka **Task Scheduler** → klik **Create Task...**
2. Tab **General**:
   - Beri nama: `Pemantau Amonia Kolam Nila`
   - Pilih **Run whether user is logged on or not** (atau **Run only when user is logged on** jika ingin jendela terminal terlihat).
3. Tab **Triggers** → **New...** → pilih **At startup** (tambahkan jeda *Delay task for* `30 seconds` agar jaringan Wi-Fi siap).
4. Tab **Actions** → **New...**:
   - **Program/script**: `cmd.exe`
   - **Add arguments**: `/c "cd /d D:\path\ke\Time-Series-Library && jalankan_semua.bat"`
   - **Start in**: `D:\path\ke\Time-Series-Library`
5. Tab **Conditions**: hilangkan centang **Start the task only if the computer is on AC power** jika laptop.
6. Tab **Settings**: pastikan **Stop the task if it runs longer than** tidak dicentang, dan centang **If the task fails, restart every 1 minute**.

---

## 5. Cara Membaca Dasbor

- **Kartu Ringkas (Atas)**: Menampilkan NH3 terakhir, status zona (`Aman` `< 0.05 mg/L`, `Waspada` `0.05–0.20 mg/L`, `Bahaya` `>= 0.20 mg/L`), waktu data terakhir, status loop (`Loop hidup`, `Menunggu data`, `Data basi`, `Error`), versi model aktif, mode (`MODEL` atau `NAIF`), dan waktu training terakhir.
- **Grafik Utama (3 Garis + Proyeksi)**:
  - **Aktual (T)**: Nilai sensor sebenarnya pada waktu `T`.
  - **Prediksi**: Prakiraan yang dibuat `H` menit sebelum `T` (bawaan `H = 30` menit).
  - **Naif**: Nilai aktual `H` menit sebelum `T` (baseline).
  - **Garis Putus-putus di Ujung Kanan**: Prakiraan terbaru 5–30 menit ke depan.
- **Evaluasi Jujur & Mode Naif**: Jika model belum mengalahkan Naif sebesar minimal 5% (`MARGIN_NAIF = 0.05`) di data uji, sistem otomatis memakai mode `NAIF` dan menampilkannya apa adanya di dasbor.
- **Panel Peringatan Dini**: Memberi peringatan dan saran tindakan (rekomendasi saja, tanpa kontrol aktuator) jika prakiraan 30 menit melewati `BATAS_WASPADA` atau `BATAS_BAHAYA`.
- **Panel Kontrol**: Unggah CSV baru (dengan validasi & backup otomatis), pemicu **Latih ulang sekarang**, **Latih paksa** (dipakai setelah ganti air atau kalibrasi sensor), pencatat waktu ganti air ke `artifacts/ganti_air.txt`, serta unduh riwayat prakiraan ke CSV.

---

## 6. Menjalankan Simulasi Dipercepat (`simulasi.py`)

Untuk menguji seluruh alur atau mendemokan ke dosen dari folder `sim/` yang terpisah:
```bat
conda activate fedformer
python simulasi.py --terpadu --detik 3 --sisa-replay 80
```
Mode ini akan:
1. Menyalin dataset ke `sim/data_amonia.csv` dan menyiapkan `sim/artifacts/` serta `sim/riwayat.db` terpisah.
2. Menjalankan training awal (`latih_terus.py --sekali`), lalu menjalankan `latih_terus.py --terus`, `predict_loop.py`, dan `dashboard.py`.
3. Menambahkan 1 baris data setiap 3 detik seolah-olah data ESP32 masuk tiap 5 menit.

Tambahkan opsi `--geser-waktu` bila ingin timestamp simulasi digeser mendekati jam sekarang agar status terbaca `ok` (bukan `data_basi`).

---

## 7. Cara Publish Dashboard Online di GitHub + Streamlit Community Cloud

Karena model FEDformer (PyTorch) dilatih dan dijalankan di komputer lokal Windows Anda, arsitektur online bekerja sebagai berikut:
- **Komputer Lokal Windows**: Menjalankan `latih_terus.py --terus` dan `predict_loop.py`. Data aktual masuk dari ESP32 ke Firebase `/device/history`, dan `predict_loop.py` menyinkronkan hasil prakiraan serta status model ke Firebase node `/prediksi_live` (diatur oleh `SYNC_PREDIKSI_KE_FIREBASE=1`).
- **Streamlit Cloud (Online)**: Menjalankan `dashboard.py` langsung dari GitHub; membaca data aktual dari `/device/history` dan hasil prakiraan dari `/prediksi_live` secara real-time tanpa perlu PyTorch di cloud.

### Langkah Publikasi:
1. **Siapkan Repositori GitHub**:
   Pastikan `.gitignore` aktif agar file kunci Firebase JSON, `.env`, `.streamlit/secrets.toml`, `riwayat.db`, `artifacts/`, dan `data_amonia.csv` **tidak** ter-push ke GitHub.
   ```bat
   git init
   git add config.py dashboard.py predict_loop.py latih_terus.py simulasi.py jalankan_semua.bat requirements.txt README.md .gitignore .env.example .streamlit/config.toml .streamlit/secrets.toml.example
   git commit -m "Sistem pemantau dan prakiraan amonia kolam nila"
   git branch -M main
   git remote add origin https://github.com/USERNAME/REPO-ANDA.git
   git push -u origin main
   ```
2. **Deploy di Streamlit Community Cloud**:
   - Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub Anda.
   - Klik **New app**, pilih repositori `USERNAME/REPO-ANDA`, branch `main`, dan **Main file path**: `dashboard.py`.
   - Buka menu **Advanced settings → Secrets**, lalu tempel konfigurasi sesuai format di `.streamlit/secrets.toml.example` (isi bagian `[firebase.service_account]` dengan data dari file JSON service account Firebase Anda).
   - Klik **Deploy!**. Dalam 1–2 menit dasbor online siap diakses dari HP maupun komputer dosen penguji.
