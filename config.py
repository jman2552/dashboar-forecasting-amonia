"""
config.py - Konfigurasi terpusat sistem pemantau & prakiraan amonia (NH3) kolam ikan nila.

Semua path sensitif (seperti kredensial service account Firebase) dibaca dari variabel lingkungan
atau berkas .env lokal agar tidak pernah di-hardcode di kode maupun repositori GitHub.
"""
import os


def _muat_env_lokal(path=".env"):
    """Muat berkas .env sederhana ke os.environ tanpa menimpa variabel yang sudah diset."""
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for baris in f:
                baris = baris.strip()
                if not baris or baris.startswith("#") or "=" not in baris:
                    continue
                k, v = baris.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
    except OSError:
        pass


_muat_env_lokal()

# --- Identitas & Lingkungan ---
CONDA_ENV = os.environ.get("CONDA_ENV", "fedformer")
ZONA_WAKTU = os.environ.get("ZONA_WAKTU", "Asia/Jakarta")

# --- Path Proyek & Berkas ---
TSLIB_PATH = os.environ.get("TSLIB_PATH", ".")
ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")


def _default_csv_path() -> str:
    if os.path.exists("data_amonia.csv"):
        return "data_amonia.csv"
    if os.path.exists("data_valid_semua.csv"):
        return "data_valid_semua.csv"
    return "data_amonia.csv"


CSV_PATH = os.environ.get("CSV_PATH", _default_csv_path())
DB_PATH = os.environ.get("DB_PATH", "riwayat.db")
PREDIKSI_CSV_PATH = os.environ.get("PREDIKSI_CSV_PATH", "prediksi_30menit.csv")
BACKUP_DIR = os.environ.get("BACKUP_DIR", "backups")

# --- Model & Sumber Data ---
MODEL_AKTIF = [m.strip() for m in os.environ.get("MODEL_AKTIF", "FEDformer,DLinear").split(",") if m.strip()]
SUMBER = [s.strip() for s in os.environ.get("SUMBER", "csv,firebase").split(",") if s.strip()]

# --- Konfigurasi Firebase Realtime Database ---
FIREBASE_TIPE = os.environ.get("FIREBASE_TIPE", "rtdb")
FIREBASE_URL = os.environ.get(
    "FIREBASE_URL",
    "https://amonia-projet-ta-default-rtdb.asia-southeast1.firebasedatabase.app",
)
FIREBASE_PATH = os.environ.get("FIREBASE_PATH", "device/history")
# Path file service account JSON diset lewat variabel lingkungan FIREBASE_KUNCI (tidak di-hardcode).
FIREBASE_KUNCI = os.environ.get("FIREBASE_KUNCI", "")

FIREBASE_FIELD = dict(
    waktu=os.environ.get("FIREBASE_FIELD_WAKTU", "waktu"),
    nh3_mgl=os.environ.get("FIREBASE_FIELD_NH3", "nh3_mgl"),
    suhu=os.environ.get("FIREBASE_FIELD_SUHU", "suhu_c"),
    ph=os.environ.get("FIREBASE_FIELD_PH", "ph"),
    catatan=os.environ.get("FIREBASE_FIELD_CATATAN", "status"),
)

# Node RTDB terpisah untuk menyinkronkan ringkasan hasil prediksi ke dashboard online (Streamlit Cloud)
FIREBASE_PREDIKSI_PATH = os.environ.get("FIREBASE_PREDIKSI_PATH", "prediksi_live")
SYNC_PREDIKSI_KE_FIREBASE = os.environ.get("SYNC_PREDIKSI_KE_FIREBASE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)

# --- Ambang Kualitas Air NH3 (mg/L) - perkiraan awal, sesuaikan dengan kalibrasi kolam ---
BATAS_WASPADA = float(os.environ.get("BATAS_WASPADA", "0.8"))
BATAS_BAHAYA = float(os.environ.get("BATAS_BAHAYA", "2.0"))

# --- Parameter Loop Prediksi ---
INTERVAL_MENIT = 5
TUNDA_SETELAH_KELIPATAN_DETIK = int(os.environ.get("TUNDA_SETELAH_KELIPATAN_DETIK", "45"))
RETENSI_AKTUAL_HARI = int(os.environ.get("RETENSI_AKTUAL_HARI", "14"))
MAKS_UMUR_DATA_MENIT = int(os.environ.get("MAKS_UMUR_DATA_MENIT", "15"))
MAKS_UMUR_LOOP_MENIT = int(os.environ.get("MAKS_UMUR_LOOP_MENIT", "10"))
AUTO_RETRAIN_JAM = float(os.environ.get("AUTO_RETRAIN_JAM", "6"))
MIN_PASANGAN_MAE_6J = int(os.environ.get("MIN_PASANGAN_MAE_6J", "24"))
MIN_EVENT_GANTI_AIR = int(os.environ.get("MIN_EVENT_GANTI_AIR", "3"))
