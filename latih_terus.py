"""
latih_terus.py - Training FEDformer BERKELANJUTAN untuk prediksi amonia (nh3_mgl, mg/L) 30 menit ke depan.

Pengganti prediksi_fedformer_final.py. Logika data dan model sama (log1p, model menebak SELISIH dari nilai
terakhir, normalisasi dari data latih saja, HuberLoss, early stopping, alpha dipilih dari validasi, rata-rata
beberapa seed). Yang baru: model disimpan, dilatih ulang otomatis, dan hanya diganti jika terbukti lebih baik.

Cara pakai (jalankan dari folder Time-Series-Library, atau atur TSLIB_PATH):
  python latih_terus.py --sekali       latih sekali, putuskan apakah model baru dipakai, lalu selesai
  python latih_terus.py --terus        jalan terus: cek tiap CEK_MENIT, latih ulang bila perlu
  python latih_terus.py --prakiraan    cetak prakiraan 30 menit dari model aktif (tanpa training)
  python latih_terus.py --evaluasi     validasi bergulir (Naif vs FEDformer vs FEDformer+alpha) -> "rapor"
  tambahan: --paksa (abaikan model lama, mis. setelah ganti air/kalibrasi), --cek-menit N

Cara kerja satu siklus training:
  1. Data dibagi urut waktu: latih (~80%) | validasi (~10%) | uji (~10%, terbaru). Uji TIDAK dipakai untuk
     early stopping, memilih learning rate, maupun alpha.
  2. Learning rate dipilih dari LR_PILIHAN (seed pertama), lalu semua SEEDS dilatih dengan LR terbaik.
  3. Kandidat diadu di data uji melawan Naif ("nilai terakhir") dan melawan model aktif. Model aktif juga
     diuji hanya pada window yang target-nya belum pernah dilihatnya (adil).
  4. Aturan: kandidat dipakai hanya jika mengalahkan Naif sebesar MARGIN_NAIF dan tidak lebih buruk dari model
     aktif. Jika tidak ada model yang mengalahkan Naif, mode jatuh ke "naif" (alpha 0) dan itu dicatat jujur.
  5. Ukuran model menyesuaikan jumlah window (kecil/sedang/besar) lewat cfg_untuk().

Berkas di folder artifacts/ (dibaca dashboard):
  aktif.json, status_training.json, rapor_terakhir.json, riwayat_training.csv, log_training.txt,
  model_<waktu>/ (meta.json + seed*.pt), picu_latih.flag (dashboard menulis ini untuk meminta training),
  ganti_air.txt (satu waktu per baris, ditulis dashboard).

Untuk loop prediksi: from latih_terus import prakiraan_aktif, ambil_mentah, muat_aktif
"""
import argparse
import inspect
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
MODE_SELECT = "random"            # "random" atau "low"
TSLIB_PATH = os.environ.get("TSLIB_PATH", getattr(_cfg, "TSLIB_PATH", "."))                  # folder Time-Series-Library
ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", getattr(_cfg, "ARTIFACT_DIR", "artifacts"))

# --- sumber data ---
_sumber_def = ",".join(getattr(_cfg, "SUMBER", ["csv", "firebase"]))
SUMBER = [s.strip() for s in os.environ.get("SUMBER", _sumber_def).split(",") if s.strip()]
CSV_PATH = os.environ.get("CSV_PATH", getattr(_cfg, "CSV_PATH", "data_amonia.csv"))      # kolom: waktu, nh3_mgl, suhu, ph, catatan
ZONA_WAKTU = getattr(_cfg, "ZONA_WAKTU", "Asia/Jakarta")       # untuk waktu epoch/UTC dari Firebase dan untuk jam "sekarang"
FIREBASE_TIPE = os.environ.get("FIREBASE_TIPE", getattr(_cfg, "FIREBASE_TIPE", "rtdb"))            # "rtdb" (Realtime Database) atau "firestore"
FIREBASE_KUNCI = os.environ.get("FIREBASE_KUNCI", getattr(_cfg, "FIREBASE_KUNCI", ""))
FIREBASE_URL = os.environ.get(
    "FIREBASE_URL",
    getattr(_cfg, "FIREBASE_URL", "https://amonia-projet-ta-default-rtdb.asia-southeast1.firebasedatabase.app"),
)
FIREBASE_PATH = os.environ.get("FIREBASE_PATH", getattr(_cfg, "FIREBASE_PATH", "device/history"))          # path rtdb ATAU nama koleksi firestore; isinya record datar berfield di bawah
_ff_def = getattr(_cfg, "FIREBASE_FIELD", {})
FIREBASE_FIELD = dict(
    waktu=os.environ.get("FIREBASE_FIELD_WAKTU", _ff_def.get("waktu", "waktu")),
    nh3_mgl=os.environ.get("FIREBASE_FIELD_NH3", _ff_def.get("nh3_mgl", "nh3_mgl")),
    suhu=os.environ.get("FIREBASE_FIELD_SUHU", _ff_def.get("suhu", "suhu_c")),
    ph=os.environ.get("FIREBASE_FIELD_PH", _ff_def.get("ph", "ph")),
    catatan=os.environ.get("FIREBASE_FIELD_CATATAN", _ff_def.get("catatan", "status")),
)

# --- pembersihan data (sama seperti skrip lama) ---
DATA_MULAI = "2026-11-25 00:00"   # data sebelum ini dibuang (definisi nh3_mgl berbeda). None = pakai semua
FITUR = []                        # [] = hanya nh3_mgl. Boleh ["suhu"], ["ph"], atau keduanya
SEQ_LEN = 48                      # 48 titik x 5 menit = 4 jam yang dilihat model
PRED_LEN = 6                      # 6 titik x 5 menit = 30 menit yang ditebak
PH_LO, PH_HI = 3.0, 10.0
BUANG_NH3_EKSTREM = True
BUANG_NH3_SUHU_ANEH = True
WAKTU_GANTI_AIR = []              # opsional, mis. ["2026-12-03 08:00"]; ditambah isi artifacts/ganti_air.txt
MIN_EVENT_GANTI_AIR = 3           # fitur "jam sejak ganti air" baru dipakai jika ada >= segini kejadian
PAKAI_KALENDER = False
ISI_CELAH_MAKS = 3                # celah <= segini titik berurutan (3 = 15 menit) diisi interpolasi linear.
                                  # Satu titik kosong memutus 54 window di sekitarnya, jadi ini memulihkan banyak
                                  # data latih. Celah lebih panjang tetap dibuang. 0 = matikan (perilaku skrip lama).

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
MARGIN_NAIF = 0.05                # model harus lebih baik >= 5% dari Naif di data uji agar dipakai

# --- evaluasi bergulir (--evaluasi) ---
FOLD, RASIO_UJI_FOLD = 3, 0.12

# --- training ---
STRIDE = 1
BATCH = 16
LR_BAWAAN = 1e-4
PILIH_LR, LR_PILIHAN = True, [1e-4, 3e-4, 1e-3]
SEEDS = [0, 1, 2]                 # uji cepat: SEEDS = [0] dan PILIH_LR = False
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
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
FILE_PICU = os.path.join(ARTIFACT_DIR, "picu_latih.flag")
FILE_GANTI_AIR = os.path.join(ARTIFACT_DIR, "ganti_air.txt")
KOLOM_RIWAYAT = ["waktu", "alasan_latih", "keputusan", "alasan_keputusan", "versi_baru", "versi_aktif", "tier",
                 "n_titik_valid", "n_window", "lr", "n_uji", "mae_naif", "mae_model_mentah", "mae_model_alpha",
                 "mae_model_aktif_lama", "perbaikan_vs_naif_persen", "alpha_rata", "detik"]
Data = namedtuple("Data", "X0 kol v Xraw mark")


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
    """Ukuran model menyesuaikan jumlah window. Data kecil = model kecil + dropout besar (cegah overfitting).
    d_model harus kelipatan n_heads (dan 8). Apa pun yang dipilih, model hanya dipakai bila lolos uji."""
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
    df = pd.read_csv(CSV_PATH)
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
    Xraw[:, 0] = np.log1p(np.clip(Xraw[:, 0], 0, None))      # amonia: log1p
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
_MODEL_CLS = None


def impor_model():
    global _MODEL_CLS
    if _MODEL_CLS is None:
        if TSLIB_PATH not in sys.path:
            sys.path.insert(0, TSLIB_PATH)
        try:
            from models.FEDformer import Model
        except ImportError as e:
            raise SystemExit(f"Gagal impor FEDformer: {e}\nJalankan dari folder Time-Series-Library atau atur "
                             "TSLIB_PATH, dan pasang paket yang kurang (pip install matplotlib scipy sympy einops).")
        _MODEL_CLS = Model
    return _MODEL_CLS


def buat_model(Model, n_fitur, cfg):
    c = SimpleNamespace(
        task_name="long_term_forecast", seq_len=SEQ_LEN, label_len=LABEL_LEN, pred_len=PRED_LEN,
        enc_in=n_fitur, dec_in=n_fitur, c_out=n_fitur, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        d_ff=cfg["d_ff"], e_layers=cfg["e_layers"], d_layers=cfg["d_layers"], dropout=cfg["dropout"],
        activation="gelu", moving_avg=25, embed="fixed", freq="t", output_attention=False, factor=1, L=1,
        base="legendre", cross_activation="tanh", version=VERSI, mode_select=MODE_SELECT, modes=cfg["modes"])
    ingin = dict(version=VERSI, mode_select=MODE_SELECT, modes=cfg["modes"])
    ada = inspect.signature(Model.__init__).parameters
    kw = {k: v for k, v in ingin.items() if k in ada}
    if len(kw) < len(ingin):
        log(f"PERINGATAN: FEDformer di library-mu tidak menerima {sorted(set(ingin) - set(kw))}; diabaikan.")
    return Model(c, **kw)


def buat_model_berseed(Model, seed, n_fitur, cfg):
    """mode_select='random' memilih frekuensi lewat np.random saat model DIBANGUN. Seed yang sama = frekuensi
    yang sama, jadi bobot tersimpan cocok saat dimuat. Jangan ubah urutan dua baris seed ini."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    return buat_model(Model, n_fitur, cfg)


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


def latih(Model, seed, dl_tr, dl_va, t_va, n_fitur, cfg, lr, tag=""):
    model = buat_model_berseed(Model, seed, n_fitur, cfg).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=1.0)
    terbaik, state, sabar, ep_terbaik = float("inf"), None, 0, 0
    for ep in range(1, cfg["epoch"] + 1):
        model.train()
        for x, xm, y, ym, _ in dl_tr:
            x, xm, y, ym = x.to(DEV), xm.to(DEV), y.to(DEV), ym.to(DEV)
            out = model(x, xm, dekoder_input(y), ym)
            loss = loss_fn(out[:, -PRED_LEN:, 0], y[:, -PRED_LEN:, 0])   # y sudah berupa selisih
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        lv = float(np.abs(prediksi(model, dl_va) - t_va).mean())
        log(f"  {tag} epoch {ep:02d}/{cfg['epoch']}  MAE validasi (terstandar) = {lv:.4f}")
        status(tahap=tag, epoch=ep, epoch_total=cfg["epoch"], val_mae=round(lv, 4))
        if lv < terbaik - 1e-4:
            terbaik, sabar, ep_terbaik = lv, 0, ep
            state = {k: w.detach().clone() for k, w in model.state_dict().items()}
        else:
            sabar += 1
            if sabar >= cfg["patience"]:
                break
    model.load_state_dict(state)
    model.eval()
    return model, terbaik, ep_terbaik


def ke_mgl(p, mu0, sd0):
    return np.clip(np.expm1(p * sd0 + mu0), 0, None)


def metrik(p, t, mu0, sd0):
    p = ke_mgl(p, mu0, sd0)
    t = np.expm1(t * sd0 + mu0)
    return dict(MAE=float(np.abs(p - t).mean()), RMSE=float(np.sqrt(((p - t) ** 2).mean())))


def pilih_alpha(p_va, t_va, b_va, mu0, sd0):
    """alpha dipilih HANYA dari data validasi (bukan data uji)."""
    t_mgl = np.expm1(t_va * sd0 + mu0)
    galat = [np.abs(ke_mgl(b_va + a * (p_va - b_va), mu0, sd0) - t_mgl).mean() for a in ALPHAS]
    return float(ALPHAS[int(np.argmin(galat))])


# ------------------------- artefak -------------------------
_CACHE = {}


def muat_artifact(dir_path):
    meta = baca_json(os.path.join(dir_path, "meta.json"))
    if meta is None:
        raise FileNotFoundError(f"meta.json tidak ada di {dir_path}")
    Model = impor_model()
    models = []
    for sd_ in meta["seeds"]:
        m = buat_model_berseed(Model, sd_, len(meta["kol"]), meta["cfg"]).to(DEV)
        m.load_state_dict(torch.load(os.path.join(dir_path, f"seed{sd_}.pt"), map_location=DEV))
        m.eval()
        models.append(m)
    meta["models"] = models
    meta["dir"] = dir_path
    meta["alpha_pakai"] = list(meta["alphas"]) if meta["mode"] == "model" else [0.0] * len(models)
    return meta


def muat_aktif():
    """Model aktif (di-cache per versi). None bila belum ada."""
    ptr = baca_json(PATH_AKTIF)
    if not ptr:
        return None
    if _CACHE.get("versi") == ptr["versi"]:
        return _CACHE["art"]
    dir_path = os.path.join(ARTIFACT_DIR, ptr["dir"])
    if not os.path.isdir(dir_path):
        return None
    art = muat_artifact(dir_path)
    _CACHE.update(versi=ptr["versi"], art=art)
    return art


def prediksi_window(art, data, starts, alphas=None):
    """Return (prediksi, aktual, naif) dalam mg/L, bentuk (n, PRED_LEN). Normalisasi memakai mu/sd milik artefak."""
    mu = np.array(art["mu"], dtype=np.float32)
    sd = np.array(art["sd"], dtype=np.float32)
    X = np.nan_to_num((data.Xraw - mu) / sd).astype(np.float32)
    starts = [int(s) for s in starts]
    dl = DataLoader(Jendela(X, data.mark, starts), batch_size=256)
    t = np.stack([X[s + SEQ_LEN:s + SEQ_LEN + PRED_LEN, 0] for s in starts])
    b = X[np.array(starts) + SEQ_LEN - 1, 0][:, None]
    alphas = art["alpha_pakai"] if alphas is None else alphas
    ps = []
    for m, a in zip(art["models"], alphas):
        p = prediksi(m, dl) if a > 0 else np.repeat(b, PRED_LEN, axis=1)
        ps.append(ke_mgl(b + a * (p - b), mu[0], sd[0]))
    return (np.mean(ps, axis=0), np.expm1(t * sd[0] + mu[0]),
            ke_mgl(np.repeat(b, PRED_LEN, axis=1), mu[0], sd[0]))


def bersihkan_lama():
    aktif = (baca_json(PATH_AKTIF) or {}).get("dir")
    dirs = sorted(d for d in os.listdir(ARTIFACT_DIR) if d.startswith("model_") and os.path.isdir(
        os.path.join(ARTIFACT_DIR, d)))
    for d in dirs[:-SIMPAN_MODEL]:
        if d != aktif:
            shutil.rmtree(os.path.join(ARTIFACT_DIR, d), ignore_errors=True)


def _mae(p, t):
    return float(np.abs(p - t).mean())


# ------------------------- training + keputusan -------------------------
def jalankan_training(alasan, paksa=False):
    """Satu siklus: latih kandidat, uji, putuskan. Return dict rapor (atau None bila dilewati)."""
    t0 = time.time()
    status(state="melatih", alasan=alasan, mulai=str(sekarang()), tahap="data", epoch=0)
    df = ambil_mentah()
    pakai_ga = len(daftar_ganti_air()) >= MIN_EVENT_GANTI_AIR
    data = siapkan(df, FITUR, pakai_ga)
    X0, kol, v, Xraw, mark = data
    semua = semua_window(v)
    nw = len(semua)
    log(f"Mulai training ({alasan}{', PAKSA' if paksa else ''}) | grid {len(X0)} titik, valid {int(v.sum())} "
        f"({v.mean():.1%}), window {nw} | {X0.index[0]} -> {X0.index[-1]}")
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
    log(f"Tier model '{cfg['tier']}' | window latih/val/uji = {len(tr)}/{len(va)}/{len(uji)} | "
        f"d_model={cfg['d_model']} dropout={cfg['dropout']}")

    Model = impor_model()
    n_fitur = len(kol)
    if PILIH_LR and len(LR_PILIHAN) > 1:
        percobaan = []
        for lr in LR_PILIHAN:
            m, lv, ep = latih(Model, SEEDS[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr, tag=f"lr={lr:g}")
            percobaan.append((lv, lr, m, ep))
        lv0, lr_pakai, m0, ep0 = min(percobaan, key=lambda z: z[0])
        log("Pilih LR: " + ", ".join(f"{lr:g}->{lv:.4f}" for lv, lr, _, _ in percobaan) + f" | dipakai {lr_pakai:g}")
        del percobaan
    else:
        lr_pakai = LR_BAWAAN
        m0, lv0, ep0 = latih(Model, SEEDS[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr_pakai, tag=f"seed{SEEDS[0]}")
    models, vals, eps = [m0], [lv0], [ep0]
    for seed in SEEDS[1:]:
        m, lv, ep = latih(Model, seed, dl_tr, dl_va, t_va, n_fitur, cfg, lr_pakai, tag=f"seed{seed}")
        models.append(m), vals.append(lv), eps.append(ep)
    alphas = [pilih_alpha(prediksi(m, dl_va), t_va, b_va, mu[0], sd[0]) for m in models]
    log(f"alpha per seed (dari validasi): {alphas}")

    # --- simpan kandidat, muat ulang dari disk (menguji jalur yang dipakai prediksi), lalu uji ---
    versi = sekarang().strftime("%Y%m%d_%H%M%S")
    dir_k = os.path.join(ARTIFACT_DIR, f"kandidat_{versi}")
    os.makedirs(dir_k, exist_ok=True)
    for sd_, m in zip(SEEDS, models):
        torch.save(m.state_dict(), os.path.join(dir_k, f"seed{sd_}.pt"))
    data_sampai = X0.index[int(va[-1]) + SEQ_LEN + PRED_LEN - 1]
    meta = dict(versi=versi, dibuat=str(sekarang()), data_sampai=str(data_sampai), n_valid=int(v.sum()),
                n_window=int(nw), cfg=cfg, lr=lr_pakai, fitur_pilihan=list(FITUR), pakai_ganti_air=bool(pakai_ga),
                kol=list(kol), mu=[float(x) for x in mu], sd=[float(x) for x in sd], seeds=list(SEEDS),
                alphas=[float(a) for a in alphas], epoch_terbaik=eps, val_mae=[round(x, 5) for x in vals],
                mode="model", alasan_latih=alasan)
    tulis_json(os.path.join(dir_k, "meta.json"), meta)
    cand = muat_artifact(dir_k)
    cek = va[:16]
    dl_cek = DataLoader(Jendela(X, mark, cek), batch_size=16)
    if not np.allclose(prediksi(models[0], dl_cek), prediksi(cand["models"][0], dl_cek), atol=1e-5):
        shutil.rmtree(dir_k, ignore_errors=True)
        raise RuntimeError("Model hasil simpan/muat tidak identik dengan model yang dilatih. Training dibatalkan.")

    status(tahap="uji", pesan="menguji kandidat")
    p, t, n = prediksi_window(cand, data, uji)
    p_mentah, _, _ = prediksi_window(cand, data, uji, alphas=[1.0] * len(models))
    mae_n, mae_c, mae_raw = _mae(n, t), _mae(p, t), _mae(p_mentah, t)
    layak_c = mae_c < mae_n * (1 - MARGIN_NAIF)
    mae_ch, layak_ch = None, False
    if art_ch is not None and data_ch is not None:
        p_ch, t_ch, _ = prediksi_window(art_ch, data_ch, uji)
        mae_ch = _mae(p_ch, t_ch)
        layak_ch = mae_ch < mae_n * (1 - MARGIN_NAIF)

    if art_ch is None:
        deploy, mode = True, ("model" if layak_c else "naif")
        ket = ("model pertama, lebih baik dari Naif" if layak_c else
               "model pertama BELUM mengalahkan Naif di data uji; dipakai mode Naif (alpha 0)")
        if paksa:
            ket = "paksa: " + ket
    elif layak_c and (not layak_ch or mae_c <= mae_ch):
        deploy, mode, ket = True, "model", "kandidat lebih baik dari Naif dan dari model aktif"
    elif layak_ch:
        deploy, mode, ket = False, "model", "model aktif masih lebih baik; kandidat dibuang"
    elif art_ch["mode"] == "model":
        deploy, mode, ket = True, "naif", "tidak ada model yang mengalahkan Naif; kembali ke mode Naif"
    else:
        deploy, mode, ket = False, "naif", "kandidat belum mengalahkan Naif; tetap mode Naif"

    perbaikan = (1 - mae_c / mae_n) * 100 if mae_n > 0 else 0.0
    log(f"UJI ({len(uji)} window, mg/L): Naif {mae_n:.4f} | model mentah {mae_raw:.4f} | model+alpha {mae_c:.4f} "
        f"({perbaikan:+.1f}% vs Naif)" + (f" | model aktif lama {mae_ch:.4f}" if mae_ch is not None else ""))
    log(f"KEPUTUSAN: {'PAKAI kandidat' if deploy else 'PERTAHANKAN model aktif'} (mode {mode}) - {ket}")

    rapor = dict(waktu=str(sekarang()), alasan_latih=alasan, keputusan="pakai_kandidat" if deploy else "pertahankan",
                 alasan_keputusan=ket, versi_baru=versi if deploy else None,
                 versi_aktif=versi if deploy else (art_ch or {}).get("versi"), mode=mode, tier=cfg["tier"],
                 n_titik_valid=int(v.sum()), n_window=int(nw), lr=lr_pakai, n_uji=len(uji),
                 mae_naif=mae_n, mae_model_mentah=mae_raw, mae_model_alpha=mae_c, mae_model_aktif_lama=mae_ch,
                 perbaikan_vs_naif_persen=perbaikan, alpha_rata=float(np.mean(alphas)), alphas=alphas,
                 epoch_terbaik=eps, val_mae=vals, detik=round(time.time() - t0, 1))
    if deploy:
        meta["mode"], meta["alasan"] = mode, ket
        meta["metrik_uji"] = dict(n=len(uji), mae_naif=mae_n, mae_mentah=mae_raw, mae_model_alpha=mae_c)
        tulis_json(os.path.join(dir_k, "meta.json"), meta)
        final = os.path.join(ARTIFACT_DIR, f"model_{versi}")
        os.replace(dir_k, final)
        tulis_json(PATH_AKTIF, dict(versi=versi, dir=f"model_{versi}", mode=mode, diperbarui=str(sekarang())))
        bersihkan_lama()
    else:
        shutil.rmtree(dir_k, ignore_errors=True)
    tulis_json(PATH_RAPOR, rapor)
    baris = pd.DataFrame([{k: rapor.get(k) for k in KOLOM_RIWAYAT}])
    baris.to_csv(PATH_RIWAYAT, mode="a", header=not os.path.exists(PATH_RIWAYAT), index=False)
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
    log(f"Mode terus-menerus aktif | cek tiap {CEK_MENIT} menit | retrain bila model > {JAM_RETRAIN_MAKS} jam, "
        f">= {TITIK_BARU_RETRAIN} titik baru, atau ada {FILE_PICU}")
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
    waktu_data_terakhir, umur_menit, nilai_terakhir, alpha, tabel (DataFrame: waktu, menit_ke_depan,
    prediksi_nh3_mgl, prediksi_mentah_model, naif_nh3_mgl)."""
    art = muat_aktif()
    if art is None:
        return dict(status="belum_ada_model", tabel=None)
    if df is None:
        df = ambil_mentah()
    d = siapkan(df, art["fitur_pilihan"], art["pakai_ganti_air"])
    X0, kol, v, Xraw, mark = d
    rr = runs(v)
    info = dict(versi=art["versi"], mode=art["mode"])
    if not rr or rr[-1][1] - rr[-1][0] < SEQ_LEN:
        n = (rr[-1][1] - rr[-1][0]) if rr else 0
        return dict(status="menunggu_data", pesan=f"data valid terbaru {n} titik < {SEQ_LEN}", tabel=None, **info)
    a_, b_ = rr[-1]
    s0 = b_ - SEQ_LEN
    idx_x = X0.index[s0:b_]
    waktu_f = pd.date_range(idx_x[-1] + LANGKAH, periods=PRED_LEN, freq="5min")
    mu = np.array(art["mu"], dtype=np.float32)
    sd = np.array(art["sd"], dtype=np.float32)
    X = np.nan_to_num((Xraw - mu) / sd).astype(np.float32)
    xs = X[s0:b_].copy()
    base = float(xs[-1, 0])
    xs[:, 0] -= base
    x = torch.from_numpy(xs)[None].to(DEV)
    xm = torch.from_numpy(tanda_waktu(idx_x))[None].to(DEV)
    yd = np.concatenate([xs[-LABEL_LEN:], np.zeros((PRED_LEN, xs.shape[1]), np.float32)])
    y = torch.from_numpy(yd)[None].to(DEV)
    ym = torch.from_numpy(tanda_waktu(idx_x[-LABEL_LEN:].append(waktu_f)))[None].to(DEV)
    akhir, mentah = [], []
    for m, a in zip(art["models"], art["alpha_pakai"]):
        with torch.no_grad():
            out = m(x, xm, dekoder_input(y), ym)[:, -PRED_LEN:, 0].cpu().numpy()[0] + base
        mentah.append(ke_mgl(out, mu[0], sd[0]))
        akhir.append(ke_mgl(base + a * (out - base), mu[0], sd[0]))
    terakhir = float(ke_mgl(np.array([base]), mu[0], sd[0])[0])
    tabel = pd.DataFrame({
        "waktu": waktu_f, "menit_ke_depan": [5 * (i + 1) for i in range(PRED_LEN)],
        "prediksi_nh3_mgl": np.mean(akhir, axis=0), "prediksi_mentah_model": np.mean(mentah, axis=0),
        "naif_nh3_mgl": terakhir})
    umur = (sekarang() - idx_x[-1]).total_seconds() / 60
    return dict(status="data_basi" if umur > MAKS_UMUR_MENIT else "ok", waktu_data_terakhir=idx_x[-1],
                umur_menit=round(umur, 1), nilai_terakhir=terakhir, alpha=float(np.mean(art["alpha_pakai"])),
                tabel=tabel, **info)


# ------------------------- evaluasi bergulir ("rapor") -------------------------
def ringkas(hasil):
    df = pd.DataFrame(hasil)
    print("\n" + "=" * 72 + "\nHASIL DATA UJI (mg/L), rata-rata semua fold dan seed\n" + "=" * 72)
    print(df.groupby("model", sort=False)[["MAE", "RMSE", "detik"]].agg(["mean", "std"]).round(4).to_string())
    pv = df.pivot_table(index="model", columns="fold", values="MAE", aggfunc="mean", sort=False)
    print("\nMAE per fold:")
    print(pv.round(4).to_string())
    naif = pv.loc["Naif (nilai terakhir)"]
    print("\nPerbaikan dibanding Naif per fold (positif = lebih baik dari Naif):")
    for m in pv.index:
        if not m.startswith("Naif"):
            print((1 - pv.loc[m] / naif).mul(100).round(1).astype(str).add(" %").to_frame(m).T.to_string())
    alpha = df[df["model"].str.contains(r"\+ alpha")]["alpha"]
    if len(alpha):
        print(f"\nalpha terpilih: rata-rata {alpha.mean():.2f} (0 = model tidak dipakai, 1 = model dipakai penuh)")
    return df


def evaluasi():
    Model = impor_model()
    df = ambil_mentah()
    d = siapkan(df, FITUR, len(daftar_ganti_air()) >= MIN_EVENT_GANTI_AIR)
    X0, kol, v, Xraw, mark = d
    cfg = cfg_untuk(len(semua_window(v)))
    folds = buat_fold(v)
    ok = [f for f in folds if len(f["tr"]) >= MIN_TRAIN and len(f["va"]) >= 10 and len(f["te"]) >= 10]
    print("Window latih/val/uji per fold: " + " | ".join(
        f"F{f['no']}={len(f['tr'])}/{len(f['va'])}/{len(f['te'])}" for f in folds))
    if not ok:
        print("Window terlalu sedikit untuk validasi bergulir, evaluasi dilewati.")
        return
    nama = f"FEDformer-{VERSI}"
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
        hasil.append(dict(model="Naif (nilai terakhir)", fold=f["no"], seed=0, detik=0.0, alpha=np.nan,
                          **metrik(np.repeat(b_te, PRED_LEN, axis=1), t_te, mu[0], sd[0])))
        dl_tr = DataLoader(Jendela(X, mark, tr), batch_size=BATCH, shuffle=True, drop_last=True)
        dl_va = DataLoader(Jendela(X, mark, va), batch_size=BATCH)
        dl_te = DataLoader(Jendela(X, mark, te), batch_size=BATCH)
        for seed in SEEDS:
            print(f"\n== {nama} | fold {f['no']} | seed {seed} ==")
            t0 = time.time()
            model, _, _ = latih(Model, seed, dl_tr, dl_va, t_va, len(kol), cfg, LR_BAWAAN, tag=f"F{f['no']}s{seed}")
            p_va, p_te = prediksi(model, dl_va), prediksi(model, dl_te)
            a = pilih_alpha(p_va, t_va, b_va, mu[0], sd[0])
            dt = time.time() - t0
            hasil.append(dict(model=nama + " (mentah)", fold=f["no"], seed=seed, detik=dt, alpha=np.nan,
                              **metrik(p_te, t_te, mu[0], sd[0])))
            hasil.append(dict(model=nama + " + alpha", fold=f["no"], seed=seed, detik=dt, alpha=a,
                              **metrik(b_te + a * (p_te - b_te), t_te, mu[0], sd[0])))
    tab = ringkas(hasil)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    tab.to_csv(os.path.join(ARTIFACT_DIR, "rapor_evaluasi.csv"), index=False)
    print(f"\nTersimpan di {os.path.join(ARTIFACT_DIR, 'rapor_evaluasi.csv')}")


def main():
    global CEK_MENIT
    ap = argparse.ArgumentParser(description="Training FEDformer berkelanjutan untuk prediksi amonia")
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
    impor_model()
    print(f"device={DEV} | seq_len={SEQ_LEN} pred_len={PRED_LEN} ({PRED_LEN * 5} menit) | versi={VERSI} "
          f"mode_select={MODE_SELECT} | sumber={SUMBER}")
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
