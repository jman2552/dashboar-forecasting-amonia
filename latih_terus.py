"""
latih_terus.py - Training HYBRID BERKELANJUTAN untuk prediksi amonia (nh3_mgl, mg/L) 30 menit ke depan.

Gabungan dua program sebelumnya:
  - prediksi_hybrid.py : FEDformer + DLinear + Naif ("nilai terakhir") dengan bobot dari validasi
  - latih_terus.py     : model disimpan, dilatih ulang otomatis, dan hanya diganti jika terbukti lebih baik

Rumus prakiraan (semua model menebak SELISIH dari nilai terakhir, data log1p, terstandar):
    hasil = nilai_terakhir + w_FEDformer * selisih_FEDformer + w_DLinear * selisih_DLinear
Bobot (>= 0, jumlah > 0 dan <= 1) dipilih dari data VALIDASI, per seed. Sisa bobot (1 - jumlah) jatuh ke Naif.
Sistem selalu mempertahankan mode "model" (Hybrid) agar prediksi terus memakai gabungan model.

Cara pakai (jalankan dari folder Time-Series-Library, atau atur TSLIB_PATH):
  python latih_terus.py --sekali       latih sekali, putuskan apakah model baru dipakai, lalu selesai
  python latih_terus.py --terus        jalan terus: cek tiap CEK_MENIT, latih ulang bila perlu
  python latih_terus.py --prakiraan    cetak prakiraan 30 menit dari model aktif (tanpa training)
  python latih_terus.py --evaluasi     validasi bergulir (Naif vs tiap model vs Hybrid) -> "rapor"
  tambahan: --paksa (abaikan model lama, mis. setelah ganti air/kalibrasi), --cek-menit N

Cara kerja satu siklus training:
  1. Data dibagi urut waktu: latih (~80%) | validasi (~10%) | uji (~10%, terbaru). Uji TIDAK dipakai untuk
     early stopping, memilih learning rate, maupun bobot hybrid.
  2. Tiap model (FEDformer, DLinear) memilih learning rate dari LR_PILIHAN (seed pertama), lalu semua SEEDS
     dilatih dengan LR terbaik. Bobot hybrid dipilih per seed dari validasi.
  3. Kandidat diadu di data uji melawan Naif dan melawan model aktif. Model aktif hanya diuji pada window
     yang target-nya belum pernah dilihatnya (adil).
  4. Aturan: kandidat baru dipakai jika lebih baik dari model aktif (mode tetap "model"/Hybrid).
  5. Ukuran FEDformer menyesuaikan jumlah window (kecil/sedang/besar) lewat cfg_untuk().

Berkas di folder artifacts/ (dibaca dashboard):
  aktif.json, status_training.json, rapor_terakhir.json, riwayat_training.csv, log_training.txt,
  model_<waktu>/ (meta.json + <Model>_seed*.pt), picu_latih.flag (dashboard menulis ini untuk meminta
  training; isi "paksa" = abaikan model lama), ganti_air.txt (satu waktu per baris, ditulis dashboard).

Untuk loop prediksi di dashboard: from latih_terus import prakiraan_aktif, ambil_mentah, muat_aktif
Model aktif hasil versi lama (FEDformer saja / SEQ_LEN berbeda) tidak kompatibel; otomatis dianggap
"belum ada model" lalu dilatih ulang.
"""
import argparse
import inspect
import itertools
import json
import os
import shutil
import sys
import time
import traceback
from collections import namedtuple
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================ PENGATURAN ============================
try:
    import config as _cfg
except ImportError:
    _cfg = None

VERSI = "Fourier"
MODE_SELECT = "random"            # "random" atau "low" (hanya untuk FEDformer)
TSLIB_PATH = os.environ.get("TSLIB_PATH", getattr(_cfg, "TSLIB_PATH", "."))                  # folder Time-Series-Library
ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", getattr(_cfg, "ARTIFACT_DIR", "artifacts"))

# --- model yang digabung ---
MODEL_TERSEDIA = ("FEDformer", "DLinear")
_model_def = ",".join(getattr(_cfg, "MODEL_AKTIF", ["FEDformer", "DLinear"]))
MODEL_AKTIF = [m.strip() for m in os.environ.get("MODEL_AKTIF", _model_def).split(",") if m.strip()]
for _m in MODEL_AKTIF:
    if _m not in MODEL_TERSEDIA:
        raise SystemExit(f'MODEL_AKTIF berisi "{_m}", yang tersedia: {MODEL_TERSEDIA}.')
if not MODEL_AKTIF:
    raise SystemExit("MODEL_AKTIF kosong.")

# --- sumber data ---
_sumber_def = ",".join(getattr(_cfg, "SUMBER", ["csv", "firebase"]))
SUMBER = [s.strip() for s in os.environ.get("SUMBER", _sumber_def).split(",") if s.strip()]
CSV_PATH = os.environ.get("CSV_PATH", getattr(_cfg, "CSV_PATH", "data_valid_semua.csv"))
# nama kolom CSV yang dikenali (nama lain dibiarkan); kolom wajib: waktu dan nh3_mgl
PETA_KOLOM_CSV = {"Waktu": "waktu", "NH3 (mg/L)": "nh3_mgl", "Suhu (°C)": "suhu", "pH": "ph", "Catatan": "catatan"}
ZONA_WAKTU = getattr(_cfg, "ZONA_WAKTU", "Asia/Jakarta")       # untuk waktu epoch/UTC dari Firebase dan untuk jam "sekarang"
FIREBASE_TIPE = os.environ.get("FIREBASE_TIPE", getattr(_cfg, "FIREBASE_TIPE", "rtdb"))            # "rtdb" atau "firestore"
FIREBASE_KUNCI = os.environ.get("FIREBASE_KUNCI", getattr(_cfg, "FIREBASE_KUNCI", ""))
FIREBASE_URL = os.environ.get(
    "FIREBASE_URL",
    getattr(_cfg, "FIREBASE_URL", "https://amonia-projet-ta-default-rtdb.asia-southeast1.firebasedatabase.app"),
)
FIREBASE_PATH = os.environ.get("FIREBASE_PATH", getattr(_cfg, "FIREBASE_PATH", "device/history"))          # path rtdb ATAU nama koleksi firestore
_ff_def = getattr(_cfg, "FIREBASE_FIELD", {})
FIREBASE_FIELD = dict(
    waktu=os.environ.get("FIREBASE_FIELD_WAKTU", _ff_def.get("waktu", "waktu")),
    nh3_mgl=os.environ.get("FIREBASE_FIELD_NH3", _ff_def.get("nh3_mgl", "nh3_mgl")),
    suhu=os.environ.get("FIREBASE_FIELD_SUHU", _ff_def.get("suhu", "suhu_c")),
    ph=os.environ.get("FIREBASE_FIELD_PH", _ff_def.get("ph", "ph")),
    catatan=os.environ.get("FIREBASE_FIELD_CATATAN", _ff_def.get("catatan", "status")),
)

# --- pembersihan data ---
DATA_MULAI = "2026-11-25 00:00"   # data sebelum ini dibuang (definisi nh3_mgl berbeda). None = pakai semua
FITUR = []                        # [] = hanya nh3_mgl. Boleh ["suhu"], ["ph"], atau keduanya
SEQ_LEN = 24                      # 24 titik x 5 menit = 2 jam yang dilihat model
PRED_LEN = 6                      # 6 titik x 5 menit = 30 menit yang ditebak
PH_LO, PH_HI = 3.0, 10.0
BUANG_NH3_EKSTREM = True
BUANG_NH3_SUHU_ANEH = True
WAKTU_GANTI_AIR = []              # opsional, mis. ["2026-12-03 08:00"]; ditambah isi artifacts/ganti_air.txt
MIN_EVENT_GANTI_AIR = 3           # fitur "jam sejak ganti air" baru dipakai jika ada >= segini kejadian
PAKAI_KALENDER = False
ISI_CELAH_MAKS = 3                # celah <= segini titik berurutan (3 = 15 menit) diisi interpolasi linear
                                  # pada data LATIH. Celah lebih panjang tetap dibuang. 0 = matikan.
ISI_INPUT_MAKS = 8                # prakiraan: maks. titik hilang di jendela input yang boleh diinterpolasi

# --- kapan melatih ulang (mode --terus) ---
CEK_MENIT = 30                    # seberapa sering memeriksa kondisi
JAM_RETRAIN_MAKS = 24             # latih ulang bila model lebih tua dari ini
TITIK_BARU_RETRAIN = 250          # atau bila ada segini titik valid baru (250 titik ~ 21 jam)
JEDA_MIN_MENIT = 60               # jarak minimum antar percobaan otomatis (flag manual tidak dibatasi)
MAKS_UMUR_MENIT = 15              # data terakhir lebih tua dari ini = status "data_basi" di prakiraan_aktif
SIMPAN_MODEL = 3                  # jumlah folder model lama yang disimpan

# --- pembagian data dan keputusan ---
RASIO_VAL, RASIO_UJI = 0.10, 0.10
MIN_WINDOW_TOTAL = 300            # di bawah ini training ditolak (terlalu sedikit untuk dipercaya)
MIN_TRAIN = 100
MIN_UJI = 20                      # minimal window uji agar keputusan sah
MARGIN_NAIF = 0.05                # hybrid harus lebih baik >= 5% dari Naif di data uji agar dipakai

# --- evaluasi bergulir (--evaluasi) ---
FOLD, RASIO_UJI_FOLD = 3, 0.12

# --- training ---
STRIDE = 1
BATCH = 16
MOVING_AVG = 25                   # kernel dekomposisi (ganjil)
LR_BAWAAN = {"FEDformer": 1e-4, "DLinear": 1e-3}
PILIH_LR = True
LR_PILIHAN = {"FEDformer": [1e-4, 3e-4, 1e-3], "DLinear": [3e-4, 1e-3, 3e-3]}
SEEDS = [0, 1, 2]                 # uji cepat: SEEDS = [0] dan PILIH_LR = False
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)   # kandidat bobot per model
# ====================================================================

_v = VERSI.strip().lower()
if _v.startswith("wavelet"):
    VERSI = "Wavelets"
elif _v.startswith("fourier"):
    VERSI = "Fourier"
else:
    raise SystemExit(f'VERSI="{VERSI}" tidak dikenal. Pakai "Fourier" atau "Wavelets".')

DEV = "cuda" if torch.cuda.is_available() else "cpu"
LABEL_LEN = SEQ_LEN // 2
LANGKAH = pd.Timedelta("5min")
PATH_AKTIF = os.path.join(ARTIFACT_DIR, "aktif.json")
PATH_STATUS = os.path.join(ARTIFACT_DIR, "status_training.json")
PATH_RAPOR = os.path.join(ARTIFACT_DIR, "rapor_terakhir.json")
PATH_RIWAYAT = os.path.join(ARTIFACT_DIR, "riwayat_training.csv")
PATH_LOSS_CSV = os.path.join(ARTIFACT_DIR, "riwayat_loss.csv")
PATH_LOSS_PNG = os.path.join(ARTIFACT_DIR, "kurva_loss.png")
PATH_LOSS_FED_PNG = os.path.join(ARTIFACT_DIR, "kurva_loss_fedformer.png")
PATH_UJI_METRIK_CSV = os.path.join(ARTIFACT_DIR, "tabel_metrik_uji.csv")
PATH_UJI_HORIZON_CSV = os.path.join(ARTIFACT_DIR, "tabel_metrik_horizon_uji.csv")
PATH_UJI_PREDIKSI_CSV = os.path.join(ARTIFACT_DIR, "hasil_uji_prediksi.csv")
PATH_UJI_PNG = os.path.join(ARTIFACT_DIR, "hasil_uji_prediksi_vs_aktual.png")
PATH_UJI_BASELINE_PNG = os.path.join(ARTIFACT_DIR, "perbandingan_baseline_uji.png")
PATH_UJI_FED_HYB_PNG = os.path.join(ARTIFACT_DIR, "perbandingan_fedformer_vs_hybrid.png")
FILE_PICU = os.path.join(ARTIFACT_DIR, "picu_latih.flag")
FILE_GANTI_AIR = os.path.join(ARTIFACT_DIR, "ganti_air.txt")
KOLOM_RIWAYAT = ["waktu", "alasan_latih", "keputusan", "alasan_keputusan", "versi_baru", "versi_aktif", "tier",
                 "n_titik_valid", "n_window", "lr", "n_uji", "mae_naif", "mae_model_mentah", "mae_model_alpha",
                 "mae_model_aktif_lama", "perbaikan_vs_naif_persen", "alpha_rata", "detik",
                 "mae_mentah_per_model", "bobot_rata"]
# Catatan nama kolom: mae_model_mentah = rata-rata prediksi mentah semua model (bobot sama, tanpa Naif);
# mae_model_alpha = HYBRID (nama dipertahankan agar dashboard lama tetap jalan); alpha_rata = rata-rata total bobot model.
Data = namedtuple("Data", "X0 kol v Xraw mark")


class ArtifactTidakCocok(Exception):
    pass


# ------------------------- utilitas -------------------------
def sekarang():
    return pd.Timestamp.now(tz=ZONA_WAKTU).tz_localize(None)


def log(*a):
    teks = f"[{sekarang():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(teks, flush=True)
    try:
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        with open(os.path.join(ARTIFACT_DIR, "log_training.txt"), "a", encoding="utf-8") as f:
            f.write(teks + "\n")
    except OSError:
        pass


def tulis_json(path, obj):
    """Tulis atomik: dashboard tidak pernah membaca file setengah jadi."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def baca_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


_STATUS = {}


def status(**kw):
    _STATUS.update(kw)
    _STATUS["diperbarui"] = str(sekarang())
    try:
        tulis_json(PATH_STATUS, _STATUS)
    except OSError:
        pass


def cfg_untuk(nw):
    """Ukuran FEDformer menyesuaikan jumlah window. Data kecil = model kecil + dropout besar (cegah overfitting).
    d_model harus kelipatan n_heads. DLinear tidak memakai ukuran ini. Model hanya dipakai bila lolos uji."""
    if nw < 2500:      # sampai ~9 hari data
        return dict(tier="kecil", modes=8, d_model=16, n_heads=4, d_ff=32, e_layers=1, d_layers=1,
                    dropout=0.3, epoch=30, patience=5)
    if nw < 8000:      # sampai ~4 minggu
        return dict(tier="sedang", modes=12, d_model=32, n_heads=4, d_ff=64, e_layers=1, d_layers=1,
                    dropout=0.2, epoch=40, patience=6)
    return dict(tier="besar", modes=16, d_model=64, n_heads=8, d_ff=128, e_layers=2, d_layers=1,
                dropout=0.1, epoch=50, patience=8)


# ------------------------- data -------------------------
def _ke_waktu_lokal(s):
    """Kolom waktu apa pun (teks, epoch detik/milidetik, timestamp Firestore) -> waktu lokal tanpa zona."""
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().median() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True).dt.tz_convert(ZONA_WAKTU).dt.tz_localize(None)
    t = pd.to_datetime(s, errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(ZONA_WAKTU).dt.tz_localize(None)
    return t


def baca_csv():
    df = pd.read_csv(CSV_PATH).rename(columns=PETA_KOLOM_CSV)
    for wajib in ("waktu", "nh3_mgl"):
        if wajib not in df.columns:
            raise SystemExit(f"Kolom '{wajib}' tidak ada di {CSV_PATH}. Kolom yang ditemukan: {list(df.columns)}. "
                             "Sesuaikan PETA_KOLOM_CSV.")
    df["waktu"] = _ke_waktu_lokal(df["waktu"])
    return df


def baca_firebase():
    """BELUM DIUJI dengan Firebase-mu. Asumsi: tiap record datar dengan field seperti FIREBASE_FIELD."""
    import firebase_admin
    from firebase_admin import credentials
    if not firebase_admin._apps:
        cred = credentials.Certificate(FIREBASE_KUNCI)
        firebase_admin.initialize_app(cred, {"databaseURL": FIREBASE_URL} if FIREBASE_TIPE == "rtdb" else None)
    if FIREBASE_TIPE == "rtdb":
        from firebase_admin import db
        data = db.reference(FIREBASE_PATH).get() or {}
        baris = list(data.values()) if isinstance(data, dict) else [r for r in data if r]
    else:
        from firebase_admin import firestore
        baris = [d.to_dict() for d in firestore.client().collection(FIREBASE_PATH).stream()]
    df = pd.DataFrame(baris).rename(columns={v: k for k, v in FIREBASE_FIELD.items()})
    for wajib in ("waktu", "nh3_mgl"):
        if wajib not in df.columns:
            raise SystemExit(f"Field '{wajib}' tidak ada di data Firebase. Kolom yang ditemukan: {list(df.columns)}. "
                             "Sesuaikan FIREBASE_PATH dan FIREBASE_FIELD.")
    df["waktu"] = _ke_waktu_lokal(df["waktu"])
    return df


def ambil_mentah():
    """Grid 5 menit hasil gabungan semua sumber (belum difilter per fitur). Dipakai training dan prediksi."""
    bagian = []
    if "csv" in SUMBER:
        bagian.append(baca_csv())
    if "firebase" in SUMBER:
        bagian.append(baca_firebase())
    if not bagian:
        raise SystemExit("SUMBER kosong. Isi dengan 'csv' dan/atau 'firebase'.")
    df = pd.concat(bagian, ignore_index=True).dropna(subset=["waktu"])
    for k in ("nh3_mgl", "suhu", "ph"):
        if k in df:
            df[k] = pd.to_numeric(df[k], errors="coerce")
    df = df.set_index("waktu").sort_index()
    # asfreq hanya menyimpan baris yang tepat kelipatan 5 menit, jadi bulatkan dulu (ESP32 punya detik).
    df.index = df.index.round("5min")
    df = df[~df.index.duplicated(keep="first")]
    if DATA_MULAI:
        df = df[df.index >= pd.Timestamp(DATA_MULAI)]
    if len(df) == 0:
        raise SystemExit("Tidak ada data setelah DATA_MULAI. Cek sumber data dan format waktu.")
    return df.asfreq("5min")


def daftar_ganti_air():
    ts = list(WAKTU_GANTI_AIR)
    if os.path.exists(FILE_GANTI_AIR):
        with open(FILE_GANTI_AIR, encoding="utf-8") as f:
            ts += [b.strip() for b in f if b.strip() and not b.startswith("#")]
    hasil = []
    for t in ts:
        try:
            hasil.append(pd.Timestamp(t))
        except (ValueError, TypeError):
            log(f"PERINGATAN: waktu ganti air tidak terbaca, dilewati: {t!r}")
    return sorted(set(hasil))


def isi_celah(X, kolom, maks):
    """Isi celah NaN yang panjangnya <= maks dan diapit data valid dengan interpolasi linear. Celah lebih panjang
    dibiarkan utuh (bukan diisi sebagian)."""
    if maks <= 0:
        return X
    for k in kolom:
        na = X[k].isna()
        if not na.any():
            continue
        panjang = na.groupby((na != na.shift()).cumsum()).transform("sum")
        pendek = na & (panjang <= maks)
        penuh = X[k].interpolate(method="linear", limit_area="inside")
        X.loc[pendek, k] = penuh[pendek]
    return X


def siapkan(df, fitur, pakai_ganti_air):
    cat = df["catatan"].fillna("").astype(str) if "catatan" in df else pd.Series("", index=df.index)
    kol = ["nh3_mgl"] + list(fitur)
    X = df[kol].copy()
    if BUANG_NH3_EKSTREM:
        X.loc[cat.str.contains("nh3 outlier ekstrem"), "nh3_mgl"] = np.nan
    if BUANG_NH3_SUHU_ANEH:
        X.loc[cat.str.contains("nh3 dihitung dari suhu tidak wajar"), "nh3_mgl"] = np.nan
    if "ph" in fitur:
        X.loc[~X["ph"].between(PH_LO, PH_HI), "ph"] = np.nan
    X = isi_celah(X, kol, ISI_CELAH_MAKS)
    ga = daftar_ganti_air() if pakai_ganti_air else []
    if ga:
        tg = np.sort(pd.to_datetime(ga).values)
        pos = np.searchsorted(tg, X.index.values, side="right") - 1
        jam = (X.index.values - tg[np.maximum(pos, 0)]) / np.timedelta64(1, "h")
        X["jam_sejak_ganti_air"] = np.clip(np.where(pos >= 0, jam, 72), 0, 72) / 72
        kol = kol + ["jam_sejak_ganti_air"]
    v = X[kol].notna().all(axis=1).values
    X0 = X[kol]
    Xraw = X0.values.astype(np.float32)
    Xraw[:, 0] = np.log1p(np.clip(Xraw[:, 0], 0, None))      # amonia: log1p (NaN tetap NaN)
    return Data(X0, kol, v, Xraw, tanda_waktu(X0.index))


def runs(v):
    hasil, i, n = [], 0, len(v)
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            hasil.append((i, j))
            i = j
        else:
            i += 1
    return hasil


def semua_window(v):
    panjang = SEQ_LEN + PRED_LEN
    return np.array([s for a, b in runs(v) for s in range(a, b - panjang + 1)], dtype=int)


def buat_fold(v):
    """Validasi bergulir: potongan uji berurutan di akhir (untuk --evaluasi)."""
    panjang = SEQ_LEN + PRED_LEN
    semua = semua_window(v)
    nw = len(semua)
    tgt = semua + SEQ_LEN
    bte, bva = int(nw * RASIO_UJI_FOLD), int(nw * RASIO_VAL)
    folds = []
    for k in range(FOLD):
        i_end = nw - (FOLD - 1 - k) * bte
        i_te0 = i_end - bte
        i_va0 = i_te0 - bva
        if i_va0 <= 0:
            continue
        va0, te0 = int(tgt[i_va0]), int(tgt[i_te0])
        te_end = int(tgt[i_end]) if i_end < nw else len(v) + 1
        tr, va, te = [], [], []
        for s in semua:
            e, t = s + panjang, s + SEQ_LEN
            if e <= va0:
                tr.append(int(s))
            elif t >= va0 and e <= te0:
                va.append(int(s))
            elif t >= te0 and e <= te_end:
                te.append(int(s))
        folds.append(dict(no=k + 1, tr=tr, va=va, te=te, va0=va0))
    return folds


def tanda_waktu(ix):
    """[bulan, hari-bulan, hari-minggu, jam, menit//15]. Bila PAKAI_KALENDER False, tiga kolom pertama dinolkan."""
    jam, mnt = ix.hour.to_numpy(), (ix.minute // 15).to_numpy()
    if PAKAI_KALENDER:
        kal = [ix.month.to_numpy(), ix.day.to_numpy(), ix.dayofweek.to_numpy()]
    else:
        kal = [np.zeros(len(ix), dtype=np.int64)] * 3
    return np.stack(kal + [jam, mnt], axis=1).astype(np.int64)


class Jendela(Dataset):
    """Kanal amonia dikurangi nilai terakhir jendela input, jadi model belajar SELISIH dari nilai terakhir."""

    def __init__(self, X, mark, starts):
        self.X, self.M, self.s = torch.from_numpy(X), torch.from_numpy(mark), starts

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]
        b, c = s + SEQ_LEN, s + SEQ_LEN + PRED_LEN
        d = b - LABEL_LEN
        base = self.X[b - 1, 0].clone()
        x, y = self.X[s:b].clone(), self.X[d:c].clone()
        x[:, 0] -= base
        y[:, 0] -= base
        return x, self.M[s:b], y, self.M[d:c], base


# ------------------------- model -------------------------
_MODEL_CLS = {}


def impor_model(names=None):
    """Return {nama: kelas Model} dari Time-Series-Library untuk nama yang diminta."""
    names = list(names or MODEL_AKTIF)
    if TSLIB_PATH not in sys.path:
        sys.path.insert(0, TSLIB_PATH)
    for n in names:
        if n in _MODEL_CLS:
            continue
        try:
            if n == "FEDformer":
                from models.FEDformer import Model
            elif n == "DLinear":
                from models.DLinear import Model
            else:
                raise SystemExit(f"Model '{n}' tidak dikenal.")
        except ImportError as e:
            raise SystemExit(f"Gagal impor {n}: {e}\nJalankan dari folder Time-Series-Library atau atur "
                             "TSLIB_PATH, dan pasang paket yang kurang (pip install matplotlib scipy sympy einops).")
        _MODEL_CLS[n] = Model
    return {n: _MODEL_CLS[n] for n in names}


def buat_model(Model, nama, n_fitur, cfg):
    c = SimpleNamespace(
        task_name="long_term_forecast", seq_len=SEQ_LEN, label_len=LABEL_LEN, pred_len=PRED_LEN,
        enc_in=n_fitur, dec_in=n_fitur, c_out=n_fitur, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"], e_layers=cfg["e_layers"], d_layers=cfg["d_layers"], dropout=cfg["dropout"],
        activation="gelu", moving_avg=MOVING_AVG, embed="fixed", freq="t", output_attention=False, factor=1, L=1,
        base="legendre", cross_activation="tanh", version=VERSI, mode_select=MODE_SELECT, modes=cfg["modes"])
    if nama != "FEDformer":
        return Model(c)
    ingin = dict(version=VERSI, mode_select=MODE_SELECT, modes=cfg["modes"])
    ada = inspect.signature(Model.__init__).parameters
    kw = {k: v for k, v in ingin.items() if k in ada}
    if len(kw) < len(ingin):
        log(f"PERINGATAN: FEDformer di library-mu tidak menerima {sorted(set(ingin) - set(kw))}; diabaikan.")
    return Model(c, **kw)


def buat_model_berseed(Model, nama, seed, n_fitur, cfg):
    """mode_select='random' memilih frekuensi lewat np.random saat model DIBANGUN. Seed yang sama = frekuensi
    yang sama, jadi bobot tersimpan cocok saat dimuat. Jangan ubah urutan dua baris seed ini."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    return buat_model(Model, nama, n_fitur, cfg)


def dekoder_input(y):
    return torch.cat([y[:, :LABEL_LEN], torch.zeros_like(y[:, LABEL_LEN:])], dim=1)


def prediksi(model, dl):
    """Prediksi (terstandar, log1p) dalam bentuk nilai mutlak = selisih + nilai terakhir."""
    model.eval()
    hasil = []
    with torch.no_grad():
        for x, xm, y, ym, base in dl:
            x, xm, y, ym = x.to(DEV), xm.to(DEV), y.to(DEV), ym.to(DEV)
            out = model(x, xm, dekoder_input(y), ym)[:, -PRED_LEN:, 0].cpu()
            hasil.append(out + base[:, None])
    return torch.cat(hasil).numpy()


def latih(Model, nama, seed, dl_tr, dl_va, t_va, n_fitur, cfg, lr, tag="", hist=None):
    model = buat_model_berseed(Model, nama, seed, n_fitur, cfg).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=1.0)
    terbaik, state, sabar, ep_terbaik = float("inf"), None, 0, 0
    for ep in range(1, cfg["epoch"] + 1):
        model.train()
        tot_tr, n_tr = 0.0, 0
        for x, xm, y, ym, _ in dl_tr:
            x, xm, y, ym = x.to(DEV), xm.to(DEV), y.to(DEV), ym.to(DEV)
            out = model(x, xm, dekoder_input(y), ym)
            loss = loss_fn(out[:, -PRED_LEN:, 0], y[:, -PRED_LEN:, 0])   # y sudah berupa selisih
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_tr += float(loss.item()) * x.size(0)
            n_tr += x.size(0)
        loss_tr = tot_tr / max(n_tr, 1)

        model.eval()
        tot_va, n_va, preds_va = 0.0, 0, []
        with torch.no_grad():
            for x, xm, y, ym, base in dl_va:
                x, xm, y, ym = x.to(DEV), xm.to(DEV), y.to(DEV), ym.to(DEV)
                out_raw = model(x, xm, dekoder_input(y), ym)[:, -PRED_LEN:, 0]
                v_loss = loss_fn(out_raw, y[:, -PRED_LEN:, 0])
                tot_va += float(v_loss.item()) * x.size(0)
                n_va += x.size(0)
                preds_va.append(out_raw.cpu() + base[:, None])
        loss_va = tot_va / max(n_va, 1)
        lv = float(np.abs(torch.cat(preds_va).numpy() - t_va).mean())

        log(f"  {tag} epoch {ep:02d}/{cfg['epoch']}  loss_latih = {loss_tr:.4f} | loss_val = {loss_va:.4f} | "
            f"MAE validasi (terstandar) = {lv:.4f}")
        status(tahap=tag, epoch=ep, epoch_total=cfg["epoch"], val_mae=round(lv, 4),
               train_loss=round(loss_tr, 4), val_loss=round(loss_va, 4))
        if hist is not None:
            hist.append(dict(model=nama, seed=int(seed), lr=float(lr), tag=tag, epoch=int(ep),
                             loss_latih=round(loss_tr, 6), loss_val=round(loss_va, 6), val_mae=round(lv, 6)))
        if lv < terbaik - 1e-4:
            terbaik, sabar, ep_terbaik = lv, 0, ep
            state = {k: w.detach().clone() for k, w in model.state_dict().items()}
        else:
            sabar += 1
            if sabar >= cfg["patience"]:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return model, terbaik, ep_terbaik


def ke_mgl(p, mu0, sd0):
    return np.clip(np.expm1(p * sd0 + mu0), 0, None)


def metrik(p, t, mu0, sd0):
    p = ke_mgl(p, mu0, sd0)
    t = np.expm1(t * sd0 + mu0)
    return dict(MAE=float(np.abs(p - t).mean()), RMSE=float(np.sqrt(((p - t) ** 2).mean())))


def pilih_bobot(P_va, t_va, b_va, mu0, sd0):
    """Bobot tiap model (>= 0, 0 < jumlah <= 1) dipilih HANYA dari data validasi (bukan data uji).
    Sisa bobot jatuh ke Naif. Bobot nol semua dilewati agar mode Hybrid selalu aktif."""
    t_mgl = np.expm1(t_va * sd0 + mu0)
    D = [p - b_va for p in P_va]
    n_m = len(P_va)
    terbaik = np.inf
    w_terbaik = tuple([round(1.0 / n_m, 2)] * n_m)
    for w in itertools.product(ALPHAS, repeat=n_m):
        total_w = sum(w)
        if total_w <= 1e-9 or total_w > 1 + 1e-9:
            continue
        p = b_va + sum(wi * d for wi, d in zip(w, D))
        g = np.abs(ke_mgl(p, mu0, sd0) - t_mgl).mean()
        if g < terbaik - 1e-12:
            terbaik, w_terbaik = g, w
    return [float(x) for x in w_terbaik]


# ------------------------- artefak -------------------------
_CACHE = {}


def muat_artifact(dir_path):
    meta = baca_json(os.path.join(dir_path, "meta.json"))
    if meta is None:
        raise FileNotFoundError(f"meta.json tidak ada di {dir_path}")
    if "bobot" not in meta or "model_names" not in meta:
        raise ArtifactTidakCocok("dibuat oleh versi lama (FEDformer saja)")
    if meta.get("seq_len") != SEQ_LEN or meta.get("pred_len") != PRED_LEN:
        raise ArtifactTidakCocok(f"seq_len/pred_len model ({meta.get('seq_len')}/{meta.get('pred_len')}) "
                                 f"beda dengan pengaturan ({SEQ_LEN}/{PRED_LEN})")
    kelas = impor_model(meta["model_names"])
    models = {}
    for nama in meta["model_names"]:
        models[nama] = []
        for sd_ in meta["seeds"]:
            m = buat_model_berseed(kelas[nama], nama, sd_, len(meta["kol"]), meta["cfg"]).to(DEV)
            m.load_state_dict(torch.load(os.path.join(dir_path, f"{nama}_seed{sd_}.pt"), map_location=DEV))
            m.eval()
            models[nama].append(m)
    meta["models"] = models
    meta["dir"] = dir_path
    n = len(meta["model_names"])
    bobot_tersimpan = [list(w) for w in meta["bobot"]]
    bobot_paksa_hybrid = []
    for w in bobot_tersimpan:
        if sum(w) <= 1e-9:
            bobot_paksa_hybrid.append([round(1.0 / n, 2)] * n)
        else:
            bobot_paksa_hybrid.append(w)
    meta["mode"] = "model"
    meta["bobot_pakai"] = bobot_paksa_hybrid
    return meta


def muat_aktif():
    """Model aktif (di-cache per versi). None bila belum ada atau tidak kompatibel."""
    ptr = baca_json(PATH_AKTIF)
    if not ptr:
        return None
    if _CACHE.get("versi") == ptr["versi"]:
        return _CACHE["art"]
    dir_path = os.path.join(ARTIFACT_DIR, ptr["dir"])
    if not os.path.isdir(dir_path):
        return None
    try:
        art = muat_artifact(dir_path)
    except ArtifactTidakCocok as e:
        log(f"Model aktif {ptr['versi']} tidak bisa dipakai ({e}); dianggap belum ada model dan akan dilatih ulang.")
        art = None
    _CACHE.update(versi=ptr["versi"], art=art)
    return art


def prediksi_window(art, data, starts, bobot=None):
    """Return (prediksi, aktual, naif) dalam mg/L, bentuk (n, PRED_LEN). Normalisasi memakai mu/sd milik artefak.
    bobot: opsional, daftar bobot per seed (urutan = art['model_names']); bawaan = bobot_pakai artefak."""
    mu = np.array(art["mu"], dtype=np.float32)
    sd = np.array(art["sd"], dtype=np.float32)
    X = np.nan_to_num((data.Xraw - mu) / sd).astype(np.float32)
    starts = [int(s) for s in starts]
    dl = DataLoader(Jendela(X, data.mark, starts), batch_size=256)
    t = np.stack([X[s + SEQ_LEN:s + SEQ_LEN + PRED_LEN, 0] for s in starts])
    b = X[np.array(starts) + SEQ_LEN - 1, 0][:, None]
    names = art["model_names"]
    bobot = art["bobot_pakai"] if bobot is None else bobot
    cache, hasil = {}, []
    for si in range(len(art["seeds"])):
        w = bobot[si]
        gab = b.copy()
        for ni, nama in enumerate(names):
            if w[ni] <= 0:
                continue
            if (nama, si) not in cache:
                cache[(nama, si)] = prediksi(art["models"][nama][si], dl)
            gab = gab + w[ni] * (cache[(nama, si)] - b)
        hasil.append(ke_mgl(gab, mu[0], sd[0]))
    return (np.mean(hasil, axis=0), np.expm1(t * sd[0] + mu[0]),
            ke_mgl(np.repeat(b, PRED_LEN, axis=1), mu[0], sd[0]))


def bersihkan_lama():
    aktif = (baca_json(PATH_AKTIF) or {}).get("dir")
    dirs = sorted(d for d in os.listdir(ARTIFACT_DIR) if d.startswith("model_") and os.path.isdir(
        os.path.join(ARTIFACT_DIR, d)))
    for d in dirs[:-SIMPAN_MODEL]:
        if d != aktif:
            shutil.rmtree(os.path.join(ARTIFACT_DIR, d), ignore_errors=True)


def tambah_riwayat(rapor):
    baris = {}
    for k in KOLOM_RIWAYAT:
        val = rapor.get(k)
        baris[k] = json.dumps(val) if isinstance(val, (dict, list)) else val
    ada = os.path.exists(PATH_RIWAYAT)
    if ada:
        try:
            with open(PATH_RIWAYAT, encoding="utf-8") as f:
                kepala = f.readline().strip().split(",")
        except OSError:
            kepala = []
        if kepala != KOLOM_RIWAYAT:            # format lama: simpan terpisah, mulai berkas baru
            os.replace(PATH_RIWAYAT, PATH_RIWAYAT.replace(".csv", f"_lama_{sekarang():%Y%m%d_%H%M%S}.csv"))
            ada = False
    pd.DataFrame([baris]).to_csv(PATH_RIWAYAT, mode="a", header=not ada, index=False)


def simpan_kurva_loss(hist_loss, lr_pakai, eps, names):
    """Simpan riwayat loss latih & validasi per epoch ke CSV dan gambar grafik PNG di artifacts/."""
    if not hist_loss:
        return
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    df_l = pd.DataFrame(hist_loss)
    df_l["lr_terpilih"] = df_l.apply(lambda r: abs(float(r["lr"]) - float(lr_pakai[r["model"]])) < 1e-12, axis=1)
    df_l.to_csv(PATH_LOSS_CSV, index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(names)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.2), squeeze=False)
        for i, nama in enumerate(names):
            ax = axes[0, i]
            sub = df_l[(df_l["model"] == nama) & (df_l["lr_terpilih"]) & (df_l["seed"] == SEEDS[0])]
            if len(sub):
                ax.plot(sub["epoch"], sub["loss_latih"], marker="o", markersize=3, linewidth=1.8, label="Loss latih (Huber)")
                ax.plot(sub["epoch"], sub["loss_val"], marker="s", markersize=3, linewidth=1.8, label="Loss validasi (Huber)")
                ep_best = eps[nama][0]
                ax.axvline(ep_best, color="gray", linestyle="--", linewidth=1.1, label=f"Terbaik (putaran {ep_best})")
            ax.set_title(f"{nama} (lr={lr_pakai[nama]:g}, seed {SEEDS[0]})")
            ax.set_xlabel("Putaran (Epoch)")
            ax.set_ylabel("Huber Loss (terstandar)")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PATH_LOSS_PNG, dpi=150)
        plt.close(fig)

        if "FEDformer" in names:
            sub_f = df_l[(df_l["model"] == "FEDformer") & (df_l["lr_terpilih"]) & (df_l["seed"] == SEEDS[0])]
            if len(sub_f):
                fig_f, ax_f = plt.subplots(figsize=(7.2, 4.5))
                ax_f.plot(sub_f["epoch"], sub_f["loss_latih"], marker="o", markersize=4, linewidth=2.0,
                          label="Loss latih (Huber)")
                ax_f.plot(sub_f["epoch"], sub_f["loss_val"], marker="s", markersize=4, linewidth=2.0,
                          label="Loss validasi (Huber)")
                ep_best_f = eps["FEDformer"][0]
                ax_f.axvline(ep_best_f, color="gray", linestyle="--", linewidth=1.2,
                             label=f"Berhenti terbaik (putaran {ep_best_f})")
                ax_f.set_title(f"Kurva Loss Latih dan Validasi FEDformer (lr={lr_pakai['FEDformer']:g})")
                ax_f.set_xlabel("Putaran (Epoch)")
                ax_f.set_ylabel("Huber Loss (terstandar)")
                ax_f.grid(True, linestyle=":", alpha=0.5)
                ax_f.legend()
                fig_f.tight_layout()
                fig_f.savefig(PATH_LOSS_FED_PNG, dpi=180)
                plt.close(fig_f)
        log(f"Kurva loss disimpan: {PATH_LOSS_CSV} & {PATH_LOSS_PNG}")
    except Exception as e:
        log(f"PERINGATAN: gagal membuat gambar kurva loss ({e}); data angka tetap ada di {PATH_LOSS_CSV}")


def _mae(p, t):
    return float(np.abs(p - t).mean())


def _hitung_metrik_lengkap(p_mgl, t_mgl, mae_naif_ref=None):
    """Hitung MAE, MSE, RMSE, MAPE (%), R2, dan perbaikan vs Naif dalam satuan asli mg/L."""
    p_arr = np.asarray(p_mgl, dtype=np.float64)
    t_arr = np.asarray(t_mgl, dtype=np.float64)
    err = p_arr - t_arr
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    mse = float(ss_res / max(err.size, 1))
    rmse = float(np.sqrt(mse))
    mask = np.abs(t_arr) > 1e-6
    mape = float(np.mean(np.abs(err[mask]) / np.abs(t_arr[mask])) * 100.0) if np.any(mask) else None
    ss_tot = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if (err.size >= 2 and ss_tot > 1e-12) else None
    perb = float((1.0 - mae / mae_naif_ref) * 100.0) if (mae_naif_ref is not None and mae_naif_ref > 0) else None
    return dict(mae=mae, mse=mse, rmse=rmse, mape=mape, r2=r2, perbaikan_vs_naif_persen=perb)


def simpan_hasil_uji(data, uji, t_mgl, model_preds, names, mae_n):
    """Simpan tabel metrik mg/L, perbandingan baseline, prediksi vs aktual (+30 mnt), dan grafik PNG di artifacts/."""
    if not uji or len(t_mgl) == 0:
        return [], [], []
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    # 1. Tabel metrik lengkap (satuan asli mg/L setelah dikembalikan dari standardisasi & log1p)
    baris_metrik = []
    for label_model, p_arr in model_preds:
        m_all = _hitung_metrik_lengkap(p_arr, t_mgl, mae_naif_ref=mae_n)
        m_30 = _hitung_metrik_lengkap(p_arr[:, -1], t_mgl[:, -1], mae_naif_ref=_hitung_metrik_lengkap(model_preds[0][1][:, -1], t_mgl[:, -1])["mae"])
        baris_metrik.append({
            "Model": label_model,
            "MAE (mg/L)": round(m_all["mae"], 6),
            "MSE": round(m_all["mse"], 8),
            "RMSE (mg/L)": round(m_all["rmse"], 6),
            "MAPE (%)": round(m_all["mape"], 2) if m_all["mape"] is not None else None,
            "R2": round(m_all["r2"], 4) if m_all["r2"] is not None else None,
            "Perbaikan vs Naif (%)": round(m_all["perbaikan_vs_naif_persen"], 2) if m_all["perbaikan_vs_naif_persen"] is not None else None,
            "MAE +30m (mg/L)": round(m_30["mae"], 6),
            "RMSE +30m (mg/L)": round(m_30["rmse"], 6),
            "R2 +30m": round(m_30["r2"], 4) if m_30["r2"] is not None else None,
        })
    df_metrik = pd.DataFrame(baris_metrik)
    df_metrik.to_csv(PATH_UJI_METRIK_CSV, index=False)

    # 2. Tabel metrik per horizon (+5 s/d +30 menit)
    baris_horizon = []
    for h_idx in range(PRED_LEN):
        menit = 5 * (h_idx + 1)
        mae_n_h = float(np.mean(np.abs(model_preds[0][1][:, h_idx] - t_mgl[:, h_idx])))
        for label_model, p_arr in model_preds:
            mh = _hitung_metrik_lengkap(p_arr[:, h_idx], t_mgl[:, h_idx], mae_naif_ref=mae_n_h)
            baris_horizon.append({
                "Horizon (menit)": menit,
                "Model": label_model,
                "MAE (mg/L)": round(mh["mae"], 6),
                "RMSE (mg/L)": round(mh["rmse"], 6),
                "R2": round(mh["r2"], 4) if mh["r2"] is not None else None,
            })
    df_horizon = pd.DataFrame(baris_horizon)
    df_horizon.to_csv(PATH_UJI_HORIZON_CSV, index=False)

    # 3. Tabel seri Prediksi vs Aktual pada horizon +30 menit (mg/L)
    ix = data.X0.index
    w_awal = [str(ix[s + SEQ_LEN - 1]) for s in uji]
    w_target = [str(ix[s + SEQ_LEN + PRED_LEN - 1]) for s in uji]
    pred_map = {lbl: arr for lbl, arr in model_preds}
    df_seri = pd.DataFrame({
        "waktu_prediksi_dibuat": w_awal,
        "waktu_target_30m": w_target,
        "aktual_mgl": np.round(t_mgl[:, -1], 6),
        "hybrid_mgl": np.round(pred_map["Hybrid"][:, -1], 6),
        "baseline_naif_mgl": np.round(pred_map["Baseline Naif"][:, -1], 6),
        "baseline_ma2j_mgl": np.round(pred_map["Baseline MA (2 Jam)"][:, -1], 6),
    })
    for nama in names:
        if nama in pred_map:
            df_seri[f"{nama}_mgl"] = np.round(pred_map[nama][:, -1], 6)
    if "Rata-rata Mentah" in pred_map:
        df_seri["rata_mentah_mgl"] = np.round(pred_map["Rata-rata Mentah"][:, -1], 6)
    df_seri["galat_hybrid_mgl"] = np.round(np.abs(df_seri["hybrid_mgl"] - df_seri["aktual_mgl"]), 6)
    df_seri["galat_naif_mgl"] = np.round(np.abs(df_seri["baseline_naif_mgl"] - df_seri["aktual_mgl"]), 6)
    df_seri.to_csv(PATH_UJI_PREDIKSI_CSV, index=False)

    # 4. Grafik PNG siap pakai untuk skripsi
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        ts_target = pd.to_datetime(df_seri["waktu_target_30m"])
        m_hyb_30 = _hitung_metrik_lengkap(pred_map["Hybrid"][:, -1], t_mgl[:, -1], mae_naif_ref=None)
        m_naif_30 = _hitung_metrik_lengkap(pred_map["Baseline Naif"][:, -1], t_mgl[:, -1], mae_naif_ref=None)

        # Gambar 1: Prediksi vs Aktual (+30 menit) + Galat Absolut
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(11.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
        )
        ax1.plot(ts_target, df_seri["aktual_mgl"], color="#0f172a", linewidth=2.1, label="Aktual (mg/L)")
        ax1.plot(ts_target, df_seri["hybrid_mgl"], color="#0d9488", linewidth=2.0, label="Hybrid (FEDformer+DLinear+Naif)")
        if "FEDformer_mgl" in df_seri:
            ax1.plot(ts_target, df_seri["FEDformer_mgl"], color="#2563eb", linewidth=1.2, alpha=0.75, linestyle="--", label="FEDformer")
        if "DLinear_mgl" in df_seri:
            ax1.plot(ts_target, df_seri["DLinear_mgl"], color="#7c3aed", linewidth=1.2, alpha=0.75, linestyle="-.", label="DLinear")
        ax1.plot(ts_target, df_seri["baseline_naif_mgl"], color="#d97706", linewidth=1.3, alpha=0.85, linestyle=":", label="Baseline Naif")
        r2_txt = f"{m_hyb_30['r2']:.4f}" if m_hyb_30["r2"] is not None else "-"
        ax1.set_title(
            f"Hasil Prediksi pada Data Uji (Horizon +30 Menit, n={len(uji)} window)\n"
            f"Hybrid: MAE={m_hyb_30['mae']:.4f} mg/L, RMSE={m_hyb_30['rmse']:.4f} mg/L, R²={r2_txt} | "
            f"Baseline Naif: MAE={m_naif_30['mae']:.4f} mg/L, RMSE={m_naif_30['rmse']:.4f} mg/L",
            fontsize=10.5, fontweight="bold",
        )
        ax1.set_ylabel("Kadar NH3 (mg/L)")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best", ncol=3, fontsize=8.5)

        ax2.plot(ts_target, df_seri["galat_hybrid_mgl"], color="#0d9488", linewidth=1.5, label="Galat |Hybrid - Aktual|")
        ax2.plot(ts_target, df_seri["galat_naif_mgl"], color="#d97706", linewidth=1.3, linestyle=":", label="Galat |Naif - Aktual|")
        ax2.set_ylabel("Galat Absolut (mg/L)")
        ax2.set_xlabel("Waktu Target (WIB)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="best", fontsize=8.5)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))
        fig.autofmt_xdate(rotation=25)
        fig.tight_layout()
        fig.savefig(PATH_UJI_PNG, dpi=180, facecolor="white")
        plt.close(fig)

        # Gambar 2: Perbandingan Metrik dengan Baseline & MAE per Horizon
        fig_b, (bx1, bx2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
        labels_b = list(df_metrik["Model"])
        x_pos = np.arange(len(labels_b))
        lebar = 0.36
        bars1 = bx1.bar(x_pos - lebar / 2, df_metrik["MAE (mg/L)"], width=lebar, color="#0d9488", label="MAE (mg/L)")
        bars2 = bx1.bar(x_pos + lebar / 2, df_metrik["RMSE (mg/L)"], width=lebar, color="#2563eb", label="RMSE (mg/L)")
        for b in list(bars1) + list(bars2):
            val_b = b.get_height()
            bx1.text(b.get_x() + b.get_width() / 2, val_b, f"{val_b:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
        bx1.set_xticks(x_pos)
        bx1.set_xticklabels(labels_b, rotation=20, ha="right", fontsize=8.5)
        bx1.set_ylabel("Galat dalam Satuan Asli (mg/L)")
        bx1.set_title("Perbandingan MAE & RMSE dengan Baseline (Data Uji)", fontsize=10, fontweight="bold")
        bx1.grid(True, axis="y", linestyle=":", alpha=0.5)
        bx1.legend(fontsize=8.5)

        gaya = {
            "Baseline Naif": dict(color="#d97706", linestyle=":", marker="o"),
            "Baseline MA (2 Jam)": dict(color="#64748b", linestyle="--", marker="x"),
            "FEDformer": dict(color="#2563eb", linestyle="--", marker="^"),
            "DLinear": dict(color="#7c3aed", linestyle="-.", marker="s"),
            "Hybrid": dict(color="#0d9488", linestyle="-", marker="D"),
        }
        for mdl in ["Baseline Naif", "Baseline MA (2 Jam)"] + list(names) + ["Hybrid"]:
            sub_h = df_horizon[df_horizon["Model"] == mdl]
            if len(sub_h):
                st_g = gaya.get(mdl, dict(linestyle="-", marker="o"))
                bx2.plot(sub_h["Horizon (menit)"], sub_h["MAE (mg/L)"], linewidth=1.8, markersize=5, label=mdl, **st_g)
        bx2.set_xticks([5 * (i + 1) for i in range(PRED_LEN)])
        bx2.set_xlabel("Horizon Prediksi (Menit ke Depan)")
        bx2.set_ylabel("MAE (mg/L)")
        bx2.set_title("MAE per Horizon (+5 s/d +30 Menit)", fontsize=10, fontweight="bold")
        bx2.grid(True, linestyle=":", alpha=0.5)
        bx2.legend(fontsize=8)
        fig_b.tight_layout()
        fig_b.savefig(PATH_UJI_BASELINE_PNG, dpi=180, facecolor="white")
        plt.close(fig_b)

        # Gambar 3: Perbandingan khusus FEDformer vs Hybrid (FEDformer + DLinear)
        if "FEDformer" in pred_map and "Hybrid" in pred_map:
            m_fed_30 = _hitung_metrik_lengkap(pred_map["FEDformer"][:, -1], t_mgl[:, -1], mae_naif_ref=None)
            m_fed_all = _hitung_metrik_lengkap(pred_map["FEDformer"], t_mgl, mae_naif_ref=None)
            m_hyb_all = _hitung_metrik_lengkap(pred_map["Hybrid"], t_mgl, mae_naif_ref=None)

            fig_fh, (fx1, fx2) = plt.subplots(
                2, 1, figsize=(11.5, 7.2), gridspec_kw={"height_ratios": [2.0, 1.1]}
            )
            fx1.plot(ts_target, df_seri["aktual_mgl"], color="#0f172a", linewidth=2.1, label="Aktual (mg/L)")
            fx1.plot(
                ts_target,
                df_seri["FEDformer_mgl"],
                color="#2563eb",
                linewidth=1.7,
                linestyle="--",
                label=f"FEDformer (MAE +30m={m_fed_30['mae']:.4f})",
            )
            fx1.plot(
                ts_target,
                df_seri["hybrid_mgl"],
                color="#0d9488",
                linewidth=2.1,
                label=f"Hybrid FEDformer + DLinear (MAE +30m={m_hyb_30['mae']:.4f})",
            )
            fx1.set_title(
                f"Perbandingan FEDformer vs Hybrid (FEDformer + DLinear) pada Data Uji (+30 Menit, n={len(uji)} window)",
                fontsize=10.5,
                fontweight="bold",
            )
            fx1.set_ylabel("Kadar NH3 (mg/L)")
            fx1.set_xlabel("Waktu Target (WIB)")
            fx1.grid(True, linestyle=":", alpha=0.5)
            fx1.legend(loc="best", fontsize=8.5)
            fx1.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))

            lbl_fh = ["FEDformer", "Hybrid (FEDformer + DLinear)"]
            mae_fh = [m_fed_all["mae"], m_hyb_all["mae"]]
            rmse_fh = [m_fed_all["rmse"], m_hyb_all["rmse"]]
            x_fh = np.arange(len(lbl_fh))
            w_fh = 0.28
            bf1 = fx2.bar(x_fh - w_fh / 2, mae_fh, width=w_fh, color="#0d9488", label="MAE (mg/L)")
            bf2 = fx2.bar(x_fh + w_fh / 2, rmse_fh, width=w_fh, color="#2563eb", label="RMSE (mg/L)")
            for b in list(bf1) + list(bf2):
                vb = b.get_height()
                fx2.text(b.get_x() + b.get_width() / 2, vb, f"{vb:.4f}", ha="center", va="bottom", fontsize=8.5)
            fx2.set_xticks(x_fh)
            fx2.set_xticklabels(lbl_fh, fontsize=9.5, fontweight="bold")
            fx2.set_ylabel("Galat (mg/L)")
            fx2.set_title("Perbandingan Galat Keseluruhan Data Uji (MAE & RMSE, Satuan Asli mg/L)", fontsize=10, fontweight="bold")
            fx2.grid(True, axis="y", linestyle=":", alpha=0.5)
            fx2.legend(fontsize=8.5)

            fig_fh.tight_layout()
            fig_fh.savefig(PATH_UJI_FED_HYB_PNG, dpi=180, facecolor="white")
            plt.close(fig_fh)

        log(f"Hasil uji & grafik disimpan: {PATH_UJI_METRIK_CSV}, {PATH_UJI_PNG}, {PATH_UJI_BASELINE_PNG}, {PATH_UJI_FED_HYB_PNG}")
    except Exception as e:
        log(f"PERINGATAN: gagal membuat gambar hasil uji ({e}); tabel CSV tetap disimpan.")

    # Ringkas untuk rapor_terakhir.json (untuk sinkronisasi dashboard & Firebase)
    seri_limit = df_seri.tail(350)
    return (
        json.loads(df_metrik.to_json(orient="records")),
        json.loads(df_horizon.to_json(orient="records")),
        json.loads(seri_limit.to_json(orient="records")),
    )


# ------------------------- training + keputusan -------------------------
def jalankan_training(alasan, paksa=False):
    """Satu siklus: latih kandidat hybrid, uji, putuskan. Return dict rapor (atau None bila dilewati)."""
    t0 = time.time()
    status(state="melatih", alasan=alasan, mulai=str(sekarang()), tahap="data", epoch=0)
    df = ambil_mentah()
    pakai_ga = len(daftar_ganti_air()) >= MIN_EVENT_GANTI_AIR
    data = siapkan(df, FITUR, pakai_ga)
    X0, kol, v, Xraw, mark = data
    semua = semua_window(v)
    nw = len(semua)
    names = list(MODEL_AKTIF)
    log(f"Mulai training ({alasan}{', PAKSA' if paksa else ''}) | model {names} | grid {len(X0)} titik, "
        f"valid {int(v.sum())} ({v.mean():.1%}), window {nw} | {X0.index[0]} -> {X0.index[-1]}")
    if v.mean() < 0.3:
        log("PERINGATAN: kurang dari 30% titik valid. Cek format waktu, kolom catatan, dan filter di PENGATURAN.")
    cfg = cfg_untuk(nw)
    n_te, n_va = max(int(nw * RASIO_UJI), MIN_UJI), max(int(nw * RASIO_VAL), 10)
    if nw < MIN_WINDOW_TOTAL or nw - n_te - n_va < MIN_TRAIN:
        log(f"Window terlalu sedikit ({nw}; minimal {MIN_WINDOW_TOTAL}). Training dilewati.")
        status(state="menunggu_data", pesan=f"window {nw} < {MIN_WINDOW_TOTAL}")
        return None
    panjang = SEQ_LEN + PRED_LEN
    te0 = int(semua[nw - n_te] + SEQ_LEN)
    va0 = int(semua[nw - n_te - n_va] + SEQ_LEN)
    tr = [int(s) for s in semua if s + panjang <= va0][::STRIDE]
    va = [int(s) for s in semua if s + SEQ_LEN >= va0 and s + panjang <= te0]
    te = [int(s) for s in semua if s + SEQ_LEN >= te0]
    if len(tr) < MIN_TRAIN or len(va) < 10 or len(te) < MIN_UJI:
        log(f"Pembagian data tidak cukup (latih/val/uji = {len(tr)}/{len(va)}/{len(te)}). Dilewati.")
        status(state="menunggu_data", pesan="pembagian data tidak cukup")
        return None

    # --- model aktif sebagai pembanding (hanya pada window yang target-nya belum pernah dilihatnya) ---
    art_ch = None if paksa else muat_aktif()
    data_ch, uji = None, te
    if art_ch is not None:
        c = int(X0.index.searchsorted(pd.Timestamp(art_ch["data_sampai"]), side="right"))
        uji = [s for s in te if s + SEQ_LEN >= c]
        if art_ch["mode"] == "model":
            same = art_ch["fitur_pilihan"] == list(FITUR) and art_ch["pakai_ganti_air"] == pakai_ga
            data_ch = data if same else siapkan(df, art_ch["fitur_pilihan"], art_ch["pakai_ganti_air"])
            uji = [s for s in uji if data_ch.v[s:s + panjang].all()]
        if len(uji) < MIN_UJI:
            log(f"Data baru sejak model aktif belum cukup untuk uji yang adil ({len(uji)} < {MIN_UJI} window). "
                "Training dilewati; model aktif tetap dipakai.")
            status(state="idle", pesan="data baru belum cukup untuk uji adil", terakhir_selesai=str(sekarang()))
            return None

    ref = Xraw[:va0][v[:va0]]
    mu, sd = ref.mean(0), ref.std(0) + 1e-6                      # statistik hanya dari data latih
    X = np.nan_to_num((Xraw - mu) / sd).astype(np.float32)
    t_va = np.stack([X[s + SEQ_LEN:s + SEQ_LEN + PRED_LEN, 0] for s in va])
    b_va = X[np.array(va) + SEQ_LEN - 1, 0][:, None]
    dl_tr = DataLoader(Jendela(X, mark, tr), batch_size=BATCH, shuffle=True, drop_last=True)
    dl_va = DataLoader(Jendela(X, mark, va), batch_size=BATCH)
    log(f"Tier FEDformer '{cfg['tier']}' | window latih/val/uji = {len(tr)}/{len(va)}/{len(uji)} | "
        f"d_model={cfg['d_model']} dropout={cfg['dropout']}")

    kelas = impor_model(names)
    n_fitur = len(kol)
    models = {n: [] for n in names}
    vals = {n: [] for n in names}
    eps = {n: [] for n in names}
    lr_pakai = {}
    hist_loss = []
    for nama in names:
        Model = kelas[nama]
        pilihan = LR_PILIHAN.get(nama, [LR_BAWAAN.get(nama, 1e-4)]) if PILIH_LR else [LR_BAWAAN.get(nama, 1e-4)]
        if len(pilihan) > 1:
            percobaan = []
            for lr in pilihan:
                m, lv, ep = latih(Model, nama, SEEDS[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr,
                                  tag=f"{nama} lr={lr:g}", hist=hist_loss)
                percobaan.append((lv, lr, m, ep))
            lv0, lr0, m0, ep0 = min(percobaan, key=lambda z: z[0])
            log(f"Pilih LR {nama}: " + ", ".join(f"{lr:g}->{lv:.4f}" for lv, lr, _, _ in percobaan)
                + f" | dipakai {lr0:g}")
            del percobaan
        else:
            lr0 = pilihan[0]
            m0, lv0, ep0 = latih(Model, nama, SEEDS[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr0,
                                 tag=f"{nama} seed{SEEDS[0]}", hist=hist_loss)
        lr_pakai[nama] = lr0
        models[nama].append(m0), vals[nama].append(lv0), eps[nama].append(ep0)
        for seed in SEEDS[1:]:
            m, lv, ep = latih(Model, nama, seed, dl_tr, dl_va, t_va, n_fitur, cfg, lr0,
                              tag=f"{nama} seed{seed}", hist=hist_loss)
            models[nama].append(m), vals[nama].append(lv), eps[nama].append(ep)
    simpan_kurva_loss(hist_loss, lr_pakai, eps, names)

    bobot = []
    for si in range(len(SEEDS)):
        P = [prediksi(models[n][si], dl_va) for n in names]
        bobot.append(pilih_bobot(P, t_va, b_va, mu[0], sd[0]))
    log(f"Bobot hybrid per seed (urutan {names}; sisa = Naif): {bobot}")

    # --- simpan kandidat, muat ulang dari disk (menguji jalur yang dipakai prediksi), lalu uji ---
    versi = sekarang().strftime("%Y%m%d_%H%M%S")
    dir_k = os.path.join(ARTIFACT_DIR, f"kandidat_{versi}")
    os.makedirs(dir_k, exist_ok=True)
    for nama in names:
        for sd_, m in zip(SEEDS, models[nama]):
            torch.save(m.state_dict(), os.path.join(dir_k, f"{nama}_seed{sd_}.pt"))
    data_sampai = X0.index[int(va[-1]) + SEQ_LEN + PRED_LEN - 1]
    meta = dict(versi=versi, dibuat=str(sekarang()), data_sampai=str(data_sampai), n_valid=int(v.sum()),
                n_window=int(nw), cfg=cfg, lr=lr_pakai, fitur_pilihan=list(FITUR), pakai_ganti_air=bool(pakai_ga),
                kol=list(kol), mu=[float(x) for x in mu], sd=[float(x) for x in sd], seeds=list(SEEDS),
                model_names=names, bobot=bobot, seq_len=SEQ_LEN, pred_len=PRED_LEN, epoch_terbaik=eps,
                val_mae={n: [round(x, 5) for x in vals[n]] for n in names}, mode="model", alasan_latih=alasan)
    tulis_json(os.path.join(dir_k, "meta.json"), meta)
    cand = muat_artifact(dir_k)
    cek = va[:16]
    dl_cek = DataLoader(Jendela(X, mark, cek), batch_size=16)
    for nama in names:
        if not np.allclose(prediksi(models[nama][0], dl_cek), prediksi(cand["models"][nama][0], dl_cek), atol=1e-5):
            shutil.rmtree(dir_k, ignore_errors=True)
            raise RuntimeError(f"Model {nama} hasil simpan/muat tidak identik dengan yang dilatih. "
                               "Training dibatalkan.")

    status(tahap="uji", pesan="menguji kandidat")
    p, t, n = prediksi_window(cand, data, uji)
    mae_n, mae_c = _mae(n, t), _mae(p, t)
    mae_per = {}
    pred_per_model = {}
    for ni, nama in enumerate(names):
        bw = [[1.0 if j == ni else 0.0 for j in range(len(names))] for _ in SEEDS]
        p_m_uji = prediksi_window(cand, data, uji, bobot=bw)[0]
        pred_per_model[nama] = p_m_uji
        mae_per[nama] = _mae(p_m_uji, t)
    p_raw = prediksi_window(cand, data, uji, bobot=[[1.0 / len(names)] * len(names) for _ in SEEDS])[0]
    mae_raw = _mae(p_raw, t)
    p_ma2j = np.stack([np.repeat(np.mean(np.expm1(data.Xraw[s:s + SEQ_LEN, 0])), PRED_LEN) for s in uji])
    layak_c = mae_c < mae_n * (1 - MARGIN_NAIF)
    mae_ch, layak_ch = None, False
    if art_ch is not None and data_ch is not None:
        p_ch, t_ch, _ = prediksi_window(art_ch, data_ch, uji)
        mae_ch = _mae(p_ch, t_ch)
        layak_ch = mae_ch < mae_n * (1 - MARGIN_NAIF)

    if art_ch is None:
        deploy, mode = True, "model"
        ket = ("model pertama, lebih baik dari Naif (mode hybrid)" if layak_c else
               "model pertama dipakai dalam mode hybrid")
        if paksa:
            ket = "paksa: " + ket
    elif art_ch.get("mode") != "model" or mae_ch is None or mae_c <= mae_ch:
        deploy, mode = True, "model"
        ket = ("kandidat lebih baik dari model aktif (mode hybrid)"
               if layak_c else "kandidat dipakai dalam mode hybrid")
    else:
        deploy, mode, ket = False, "model", "model aktif hybrid masih lebih baik; kandidat dibuang"

    perbaikan = (1 - mae_c / mae_n) * 100 if mae_n > 0 else 0.0
    bobot_rata = {nama: float(np.mean([w[i] for w in bobot])) for i, nama in enumerate(names)}
    log(f"UJI ({len(uji)} window, mg/L): Naif {mae_n:.4f} | mentah " + ", ".join(
        f"{k} {x:.4f}" for k, x in mae_per.items()) + f" | HYBRID {mae_c:.4f} ({perbaikan:+.1f}% vs Naif)"
        + (f" | model aktif lama {mae_ch:.4f}" if mae_ch is not None else ""))
    log(f"KEPUTUSAN: {'PAKAI kandidat' if deploy else 'PERTAHANKAN model aktif'} (mode {mode}) - {ket}")

    urutan_uji = [("Baseline Naif", n), ("Baseline MA (2 Jam)", p_ma2j)] + [
        (nama, pred_per_model[nama]) for nama in names
    ] + [("Rata-rata Mentah", p_raw), ("Hybrid", p)]
    metrik_uji_tbl, metrik_horizon_tbl, seri_uji_30m = simpan_hasil_uji(data, uji, t, urutan_uji, names, mae_n)

    rapor = dict(waktu=str(sekarang()), alasan_latih=alasan, keputusan="pakai_kandidat" if deploy else "pertahankan",
                 alasan_keputusan=ket, versi_baru=versi if deploy else None,
                 versi_aktif=versi if deploy else (art_ch or {}).get("versi"), mode=mode, tier=cfg["tier"],
                 model_names=names, n_titik_valid=int(v.sum()), n_window=int(nw), lr=lr_pakai, n_uji=len(uji),
                 mae_naif=mae_n, mae_model_mentah=mae_raw, mae_model_alpha=mae_c, mae_model_aktif_lama=mae_ch,
                 mae_mentah_per_model=mae_per, perbaikan_vs_naif_persen=perbaikan, bobot=bobot,
                 bobot_rata=bobot_rata, alpha_rata=float(np.mean([sum(w) for w in bobot])),
                 epoch_terbaik=eps, val_mae=vals, detik=round(time.time() - t0, 1),
                 tabel_metrik_uji=metrik_uji_tbl, metrik_per_horizon_uji=metrik_horizon_tbl,
                 seri_uji_30m=seri_uji_30m)
    if deploy:
        meta["mode"], meta["alasan"] = mode, ket
        meta["metrik_uji"] = dict(n=len(uji), mae_naif=mae_n, mae_mentah=mae_raw, mae_hybrid=mae_c,
                                  mae_per_model=mae_per)
        tulis_json(os.path.join(dir_k, "meta.json"), meta)
        final = os.path.join(ARTIFACT_DIR, f"model_{versi}")
        os.replace(dir_k, final)
        tulis_json(PATH_AKTIF, dict(versi=versi, dir=f"model_{versi}", mode=mode, model_names=names,
                                    diperbarui=str(sekarang())))
        bersihkan_lama()
    else:
        shutil.rmtree(dir_k, ignore_errors=True)
    tulis_json(PATH_RAPOR, rapor)
    tambah_riwayat(rapor)
    status(state="idle", tahap="selesai", pesan=ket, terakhir_selesai=str(sekarang()), versi_aktif=rapor["versi_aktif"],
           mode=mode)
    return rapor


# ------------------------- loop terus-menerus -------------------------
def perlu_latih(df, art, terakhir_coba):
    """Return (alasan, paksa). alasan None = tidak perlu."""
    if os.path.exists(FILE_PICU):
        try:
            with open(FILE_PICU, encoding="utf-8") as f:
                isi = f.read().lower()
        except OSError:
            isi = ""
        return "diminta lewat flag" + (" (paksa)" if "paksa" in isi else ""), "paksa" in isi
    if art is None:
        return "belum ada model aktif", False
    if terakhir_coba is not None and (sekarang() - terakhir_coba) < pd.Timedelta(minutes=JEDA_MIN_MENIT):
        return None, False
    umur_jam = (sekarang() - pd.Timestamp(art["dibuat"])).total_seconds() / 3600
    if umur_jam >= JAM_RETRAIN_MAKS:
        return f"model berumur {umur_jam:.0f} jam", False
    d = siapkan(df, art["fitur_pilihan"], art["pakai_ganti_air"])
    baru = int(d.v[d.X0.index > pd.Timestamp(art["data_sampai"])].sum())
    if baru >= TITIK_BARU_RETRAIN:
        return f"{baru} titik valid baru", False
    return None, False


def loop_terus():
    log(f"Mode terus-menerus aktif | model {MODEL_AKTIF} | cek tiap {CEK_MENIT} menit | retrain bila model > "
        f"{JAM_RETRAIN_MAKS} jam, >= {TITIK_BARU_RETRAIN} titik baru, atau ada {FILE_PICU}")
    terakhir_coba = None
    while True:
        diminta = False
        try:
            df = ambil_mentah()
            alasan, paksa = perlu_latih(df, muat_aktif(), terakhir_coba)
            diminta = os.path.exists(FILE_PICU)
            if alasan:
                terakhir_coba = sekarang()
                jalankan_training(alasan, paksa)
            else:
                status(state="idle", pesan="tidak perlu latih ulang", dicek=str(sekarang()))
        except KeyboardInterrupt:
            raise
        except SystemExit as e:
            log(f"BERHENTI: {e}")
            raise
        except Exception:
            log("ERROR saat siklus training:\n" + traceback.format_exc())
            status(state="gagal", pesan=traceback.format_exc().splitlines()[-1])
        finally:
            if diminta and os.path.exists(FILE_PICU):
                try:
                    os.remove(FILE_PICU)
                except OSError:
                    pass
        time.sleep(CEK_MENIT * 60)


# ------------------------- prakiraan dari model aktif -------------------------
def prakiraan_aktif(df=None):
    """Prakiraan 30 menit dari model aktif TANPA training. Cepat, aman dipanggil tiap 5 menit.
    Return dict: status ('ok' | 'data_basi' | 'menunggu_data' | 'belum_ada_model'), versi, mode,
    waktu_data_terakhir, umur_menit, nilai_terakhir, alpha (rata-rata total bobot model; 0 = murni Naif),
    bobot ({model: bobot rata-rata}), n_diisi (titik jendela input yang diisi interpolasi), tabel (DataFrame:
    waktu, menit_ke_depan, prediksi_nh3_mgl [hybrid], prediksi_mentah_model [rata-rata mentah semua model],
    mentah_<Model>, naif_nh3_mgl)."""
    art = muat_aktif()
    if art is None:
        return dict(status="belum_ada_model", tabel=None)
    if df is None:
        df = ambil_mentah()
    d = siapkan(df, art["fitur_pilihan"], art["pakai_ganti_air"])
    X0, kol, v, Xraw, mark = d
    info = dict(versi=art["versi"], mode=art["mode"])
    rr = runs(v)
    if not rr:
        return dict(status="menunggu_data", pesan="tidak ada data valid", tabel=None, **info)
    b_ = rr[-1][1]
    s0 = b_ - SEQ_LEN
    if s0 < 0:
        return dict(status="menunggu_data", pesan="data terlalu pendek untuk jendela input", tabel=None, **info)
    n_hilang = int((~v[s0:b_]).sum())
    if n_hilang > ISI_INPUT_MAKS:
        return dict(status="menunggu_data", tabel=None, **info,
                    pesan=f"jendela input punya {n_hilang} titik hilang (batas {ISI_INPUT_MAKS})")
    idx_x = X0.index[s0:b_]
    waktu_f = pd.date_range(idx_x[-1] + LANGKAH, periods=PRED_LEN, freq="5min")
    mu = np.array(art["mu"], dtype=np.float32)
    sd = np.array(art["sd"], dtype=np.float32)
    seg = pd.DataFrame(Xraw[s0:b_]).interpolate(limit_direction="both").values   # data mentah, bukan terstandar
    xs = ((seg - mu) / sd).astype(np.float32)
    base = float(xs[-1, 0])
    xs[:, 0] -= base
    x = torch.from_numpy(xs)[None].to(DEV)
    xm = torch.from_numpy(tanda_waktu(idx_x))[None].to(DEV)
    yd = np.concatenate([xs[-LABEL_LEN:], np.zeros((PRED_LEN, xs.shape[1]), np.float32)])
    y = torch.from_numpy(yd)[None].to(DEV)
    ym = torch.from_numpy(tanda_waktu(idx_x[-LABEL_LEN:].append(waktu_f)))[None].to(DEV)
    names = art["model_names"]
    akhir, mentah = [], {n: [] for n in names}
    for si in range(len(art["seeds"])):
        out = {}
        for nama in names:
            with torch.no_grad():
                out[nama] = art["models"][nama][si](x, xm, dekoder_input(y), ym)[:, -PRED_LEN:, 0].cpu().numpy()[0] + base
            mentah[nama].append(ke_mgl(out[nama], mu[0], sd[0]))
        w = art["bobot_pakai"][si]
        gab = base + sum(wi * (out[n] - base) for wi, n in zip(w, names))
        akhir.append(ke_mgl(gab, mu[0], sd[0]))
    terakhir = float(ke_mgl(np.array([base]), mu[0], sd[0])[0])
    mentah_rata = {n: np.mean(mentah[n], axis=0) for n in names}
    tabel = pd.DataFrame({
        "waktu": waktu_f, "menit_ke_depan": [5 * (i + 1) for i in range(PRED_LEN)],
        "prediksi_nh3_mgl": np.mean(akhir, axis=0),
        "prediksi_mentah_model": np.mean([mentah_rata[n] for n in names], axis=0)})
    for n in names:
        tabel[f"mentah_{n}"] = mentah_rata[n]
    tabel["naif_nh3_mgl"] = terakhir
    umur = (sekarang() - idx_x[-1]).total_seconds() / 60
    bobot_rata = {n: float(np.mean([w[i] for w in art["bobot_pakai"]])) for i, n in enumerate(names)}
    return dict(status="data_basi" if umur > MAKS_UMUR_MENIT else "ok", waktu_data_terakhir=idx_x[-1],
                umur_menit=round(umur, 1), nilai_terakhir=terakhir, alpha=float(sum(bobot_rata.values())),
                bobot=bobot_rata, n_diisi=n_hilang, tabel=tabel, **info)


# ------------------------- evaluasi bergulir ("rapor") -------------------------
def ringkas(hasil):
    df = pd.DataFrame(hasil)
    print("\n" + "=" * 72 + "\nHASIL DATA UJI (mg/L), rata-rata semua fold dan seed\n" + "=" * 72)
    print(df.groupby("model", sort=False)[["MAE", "RMSE", "detik"]].agg(["mean", "std"]).round(4).to_string())
    pv = df.pivot_table(index="model", columns="fold", values="MAE", aggfunc="mean", sort=False)
    print("\nMAE per fold:")
    print(pv.round(4).to_string())
    naif = pv.loc["Naif (nilai terakhir)"]
    perb = (1 - pv.drop(index="Naif (nilai terakhir)") / naif) * 100
    print("\nPerbaikan dibanding Naif per fold, % (positif = lebih baik dari Naif):")
    print(perb.round(1).to_string())
    hy = df[df["model"] == "Hybrid"]
    if len(hy):
        w_kol = [c for c in hy.columns if c.startswith("w_")]
        print("\nBobot hybrid terpilih per fold (rata-rata seed; sisanya = Naif):")
        print(hy.groupby("fold")[w_kol].mean().round(2).to_string())
        print(f"\nRata-rata total bobot model: {hy['total_bobot'].mean():.2f} (0 = murni Naif, 1 = tanpa Naif)")
    return df


def evaluasi():
    df = ambil_mentah()
    d = siapkan(df, FITUR, len(daftar_ganti_air()) >= MIN_EVENT_GANTI_AIR)
    X0, kol, v, Xraw, mark = d
    names = list(MODEL_AKTIF)
    kelas = impor_model(names)
    cfg = cfg_untuk(len(semua_window(v)))
    folds = buat_fold(v)
    ok = [f for f in folds if len(f["tr"]) >= MIN_TRAIN and len(f["va"]) >= 10 and len(f["te"]) >= 10]
    print("Window latih/val/uji per fold: " + " | ".join(
        f"F{f['no']}={len(f['tr'])}/{len(f['va'])}/{len(f['te'])}" for f in folds))
    if not ok:
        print("Window terlalu sedikit untuk validasi bergulir, evaluasi dilewati.")
        return
    hasil = []
    for f in ok:
        va0 = f["va0"]
        ref = Xraw[:va0][v[:va0]]
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        X = np.nan_to_num((Xraw - mu) / sd).astype(np.float32)
        tr, va, te = f["tr"][::STRIDE], f["va"], f["te"]
        t_va = np.stack([X[s + SEQ_LEN:s + SEQ_LEN + PRED_LEN, 0] for s in va])
        t_te = np.stack([X[s + SEQ_LEN:s + SEQ_LEN + PRED_LEN, 0] for s in te])
        b_va = X[np.array(va) + SEQ_LEN - 1, 0][:, None]
        b_te = X[np.array(te) + SEQ_LEN - 1, 0][:, None]
        print(f"\n##### Fold {f['no']} | window latih/val/uji dipakai = {len(tr)}/{len(va)}/{len(te)} #####")
        hasil.append(dict(model="Naif (nilai terakhir)", fold=f["no"], seed=0, detik=0.0,
                          **metrik(np.repeat(b_te, PRED_LEN, axis=1), t_te, mu[0], sd[0])))
        dl_tr = DataLoader(Jendela(X, mark, tr), batch_size=BATCH, shuffle=True, drop_last=True)
        dl_va = DataLoader(Jendela(X, mark, va), batch_size=BATCH)
        dl_te = DataLoader(Jendela(X, mark, te), batch_size=BATCH)
        for seed in SEEDS:
            P_va, P_te, total = {}, {}, 0.0
            for nama in names:
                print(f"\n== {nama} | fold {f['no']} | seed {seed} ==")
                t0 = time.time()
                m, _, _ = latih(kelas[nama], nama, seed, dl_tr, dl_va, t_va, len(kol), cfg,
                                LR_BAWAAN.get(nama, 1e-4), tag=f"{nama} F{f['no']}s{seed}")
                P_va[nama], P_te[nama] = prediksi(m, dl_va), prediksi(m, dl_te)
                dt = time.time() - t0
                total += dt
                hasil.append(dict(model=f"{nama} (mentah)", fold=f["no"], seed=seed, detik=dt,
                                  **metrik(P_te[nama], t_te, mu[0], sd[0])))
            w = pilih_bobot([P_va[n] for n in names], t_va, b_va, mu[0], sd[0])
            p_h = b_te + sum(wi * (P_te[n] - b_te) for wi, n in zip(w, names))
            hasil.append(dict(model="Hybrid", fold=f["no"], seed=seed, detik=total, total_bobot=float(sum(w)),
                              **{f"w_{n}": float(wi) for n, wi in zip(names, w)},
                              **metrik(p_h, t_te, mu[0], sd[0])))
    tab = ringkas(hasil)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    tab.to_csv(os.path.join(ARTIFACT_DIR, "rapor_evaluasi.csv"), index=False)
    print(f"\nTersimpan di {os.path.join(ARTIFACT_DIR, 'rapor_evaluasi.csv')}")


def main():
    global CEK_MENIT
    ap = argparse.ArgumentParser(description="Training hybrid FEDformer+DLinear berkelanjutan untuk prediksi amonia")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sekali", action="store_true", help="latih sekali lalu selesai (bawaan)")
    g.add_argument("--terus", action="store_true", help="jalan terus, latih ulang otomatis")
    g.add_argument("--prakiraan", action="store_true", help="cetak prakiraan dari model aktif")
    g.add_argument("--evaluasi", action="store_true", help="validasi bergulir (rapor)")
    ap.add_argument("--paksa", action="store_true", help="abaikan model aktif (mis. setelah ganti air)")
    ap.add_argument("--cek-menit", type=float, help="ganti CEK_MENIT")
    a = ap.parse_args()
    if a.cek_menit:
        CEK_MENIT = a.cek_menit
    impor_model(MODEL_AKTIF)
    print(f"device={DEV} | model={MODEL_AKTIF} | seq_len={SEQ_LEN} pred_len={PRED_LEN} ({PRED_LEN * 5} menit) | "
          f"versi={VERSI} mode_select={MODE_SELECT} | sumber={SUMBER}")
    if a.terus:
        loop_terus()
    elif a.prakiraan:
        r = prakiraan_aktif()
        print({k: r[k] for k in r if k != "tabel"})
        if r.get("tabel") is not None:
            print(r["tabel"].to_string(index=False, float_format=lambda z: f"{z:.4f}"))
    elif a.evaluasi:
        evaluasi()
    else:
        jalankan_training("dijalankan manual", a.paksa)


if __name__ == "__main__":
    main()
