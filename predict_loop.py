"""
predict_loop.py - Loop prediksi 5 menitan yang berjalan terus dan menyimpan riwayat ke SQLite (riwayat.db).

Tugas tiap siklus (berjalan ~45 detik setelah menit kelipatan 5):
  1. Memanggil ambil_mentah() satu kali dan prakiraan_aktif(df).
  2. Menyimpan/upsert data aktual 14 hari terakhir ke tabel `aktual`.
  3. Menyimpan prakiraan 6 langkah (5-30 menit) ke tabel `prakiraan` tanpa duplikasi/timpa.
  4. Mengisi kolom `aktual`, `galat_model`, dan `galat_naif` untuk prakiraan yang waktu targetnya sudah lewat.
  5. Menghitung MAE bergulir horizon 30 menit selama 6 jam terakhir (min. 24 pasangan); bila MAE model > Naif,
     menulis `artifacts/picu_latih.flag` kosong paling sering sekali tiap 6 jam.
  6. Mencatat detak jantung siklus ke tabel `status_loop`.
  7. (Opsional) Menyinkronkan ringkasan prediksi & status artefak ke Firebase RTDB untuk dashboard online.
"""
import argparse
import json
import os
import sqlite3
import time
import traceback
from typing import Optional

import numpy as np
import pandas as pd

import config
from latih_terus import ARTIFACT_DIR, ambil_mentah, baca_json, prakiraan_aktif, sekarang

DB_PATH = config.DB_PATH
LOG_PATH = os.path.join(ARTIFACT_DIR, "log_prediksi.txt")
FILE_PICU = os.path.join(ARTIFACT_DIR, "picu_latih.flag")
FMT_WAKTU = "%Y-%m-%d %H:%M:%S"


def log_prediksi(*pesan: object) -> None:
    teks = f"[{sekarang():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in pesan)
    print(teks, flush=True)
    try:
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(teks + "\n")
    except OSError:
        pass


def buka_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def inisialisasi_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS prakiraan (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu_dibuat TEXT NOT NULL,
            waktu_data_terakhir TEXT NOT NULL,
            waktu_target TEXT NOT NULL,
            menit_ke_depan INTEGER NOT NULL,
            prediksi REAL NOT NULL,
            prediksi_mentah REAL NOT NULL,
            naif REAL NOT NULL,
            versi_model TEXT,
            mode TEXT,
            status TEXT NOT NULL,
            aktual REAL,
            galat_model REAL,
            galat_naif REAL,
            UNIQUE(waktu_data_terakhir, waktu_target)
        );
        CREATE INDEX IF NOT EXISTS idx_prakiraan_target ON prakiraan(waktu_target);
        CREATE INDEX IF NOT EXISTS idx_prakiraan_data ON prakiraan(waktu_data_terakhir);
        CREATE INDEX IF NOT EXISTS idx_prakiraan_horizon ON prakiraan(menit_ke_depan, waktu_target);

        CREATE TABLE IF NOT EXISTS aktual (
            waktu TEXT PRIMARY KEY,
            nh3_mgl REAL,
            suhu REAL,
            ph REAL,
            catatan TEXT
        );

        CREATE TABLE IF NOT EXISTS status_loop (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            waktu_sukses_terakhir TEXT,
            waktu_data_terakhir TEXT,
            status_prakiraan TEXT,
            status_loop TEXT,
            pesan TEXT,
            terakhir_picu_latih TEXT,
            terakhir_notif_telegram TEXT,
            level_notif_terakhir TEXT,
            diperbarui TEXT
        );
        """
    )
    cols_sl = {r[1] for r in conn.execute("PRAGMA table_info(status_loop)").fetchall()}
    if "terakhir_notif_telegram" not in cols_sl:
        conn.execute("ALTER TABLE status_loop ADD COLUMN terakhir_notif_telegram TEXT")
    if "level_notif_terakhir" not in cols_sl:
        conn.execute("ALTER TABLE status_loop ADD COLUMN level_notif_terakhir TEXT")
    conn.commit()


def _fmt_ts(ts: object) -> str:
    return pd.Timestamp(ts).strftime(FMT_WAKTU)


def _ke_float_atau_none(val: object) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def upsert_aktual(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Simpan data aktual 14 hari terakhir ke tabel `aktual` dan pangkas data yang lebih tua."""
    if df is None or df.empty:
        return 0
    waktu_akhir = pd.Timestamp(df.index.max())
    batas_14h = waktu_akhir - pd.Timedelta(days=config.RETENSI_AKTUAL_HARI)
    sub = df[df.index >= batas_14h]
    baris = []
    for ts, row in sub.iterrows():
        nh3 = _ke_float_atau_none(row["nh3_mgl"]) if "nh3_mgl" in sub.columns else None
        suhu = _ke_float_atau_none(row["suhu"]) if "suhu" in sub.columns else None
        ph = _ke_float_atau_none(row["ph"]) if "ph" in sub.columns else None
        cat = None
        if "catatan" in sub.columns and pd.notna(row["catatan"]):
            cat = str(row["catatan"])
        if nh3 is None and suhu is None and ph is None and not cat:
            continue
        baris.append((_fmt_ts(ts), nh3, suhu, ph, cat))

    if baris:
        conn.executemany(
            """
            INSERT INTO aktual (waktu, nh3_mgl, suhu, ph, catatan)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(waktu) DO UPDATE SET
                nh3_mgl = excluded.nh3_mgl,
                suhu = excluded.suhu,
                ph = excluded.ph,
                catatan = excluded.catatan
            """,
            baris,
        )
    conn.execute("DELETE FROM aktual WHERE waktu < ?", (_fmt_ts(batas_14h),))
    return len(baris)


def simpan_prakiraan(conn: sqlite3.Connection, hasil: dict, waktu_dibuat: str) -> int:
    """Simpan 6 baris prakiraan baru jika waktu_data_terakhir belum pernah disimpan."""
    tabel = hasil.get("tabel")
    if tabel is None or len(tabel) == 0:
        return 0

    w_data = _fmt_ts(hasil["waktu_data_terakhir"])
    sudah_ada = conn.execute(
        "SELECT 1 FROM prakiraan WHERE waktu_data_terakhir = ? LIMIT 1",
        (w_data,),
    ).fetchone()
    if sudah_ada is not None:
        return 0

    baris = []
    for _, r in tabel.iterrows():
        baris.append(
            (
                waktu_dibuat,
                w_data,
                _fmt_ts(r["waktu"]),
                int(r["menit_ke_depan"]),
                float(r["prediksi_nh3_mgl"]),
                float(r["prediksi_mentah_model"]),
                float(r["naif_nh3_mgl"]),
                hasil.get("versi"),
                hasil.get("mode"),
                hasil.get("status", "ok"),
                None,
                None,
                None,
            )
        )
    conn.executemany(
        """
        INSERT OR IGNORE INTO prakiraan (
            waktu_dibuat, waktu_data_terakhir, waktu_target, menit_ke_depan,
            prediksi, prediksi_mentah, naif, versi_model, mode, status,
            aktual, galat_model, galat_naif
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        baris,
    )
    return len(baris)


def isi_aktual_dan_galat(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Isi kolom aktual, galat_model, dan galat_naif pada baris prakiraan yang targetnya sudah ada di df."""
    if df is None or df.empty:
        return 0

    belum = conn.execute(
        "SELECT id, waktu_target, prediksi, naif FROM prakiraan WHERE aktual IS NULL"
    ).fetchall()
    if not belum:
        return 0

    peta_nh3 = {}
    has_cat = "catatan" in df.columns
    for ts, row in df.iterrows():
        val = _ke_float_atau_none(row["nh3_mgl"]) if "nh3_mgl" in df.columns else None
        if val is None:
            continue
        if has_cat and pd.notna(row["catatan"]):
            cat = str(row["catatan"])
            if "nh3 outlier ekstrem" in cat or "nh3 dihitung dari suhu tidak wajar" in cat:
                continue
        peta_nh3[_fmt_ts(ts)] = val

    pembaruan = []
    for r in belum:
        val = peta_nh3.get(r["waktu_target"])
        if val is None:
            continue
        galat_m = abs(float(r["prediksi"]) - val)
        galat_n = abs(float(r["naif"]) - val)
        pembaruan.append((val, galat_m, galat_n, r["id"]))

    if pembaruan:
        conn.executemany(
            """
            UPDATE prakiraan
            SET aktual = ?, galat_model = ?, galat_naif = ?
            WHERE id = ?
            """,
            pembaruan,
        )
    return len(pembaruan)


def evaluasi_mae_6jam_dan_picu(conn: sqlite3.Connection, ref_waktu: pd.Timestamp) -> dict:
    """Hitung MAE bergulir horizon 30 menit selama 6 jam terakhir (minimal 24 pasangan).
    Jika model lebih buruk dari Naif, tulis picu_latih.flag kosong paling sering sekali per 6 jam.
    """
    batas = _fmt_ts(pd.Timestamp(ref_waktu) - pd.Timedelta(hours=6))
    rows = conn.execute(
        """
        SELECT galat_model, galat_naif
        FROM prakiraan
        WHERE menit_ke_depan = 30
          AND aktual IS NOT NULL
          AND waktu_target >= ?
        """,
        (batas,),
    ).fetchall()

    n = len(rows)
    if n < config.MIN_PASANGAN_MAE_6J:
        return dict(n=n, mae_model=None, mae_naif=None, dipicu=False)

    mae_model = float(np.mean([r["galat_model"] for r in rows]))
    mae_naif = float(np.mean([r["galat_naif"] for r in rows]))
    dipicu = False

    if mae_model > mae_naif:
        st_row = conn.execute("SELECT terakhir_picu_latih FROM status_loop WHERE id = 1").fetchone()
        terakhir_picu = None
        if st_row and st_row["terakhir_picu_latih"]:
            try:
                terakhir_picu = pd.Timestamp(st_row["terakhir_picu_latih"])
            except (ValueError, TypeError):
                terakhir_picu = None

        sekarang_ts = sekarang()
        boleh_picu = (
            terakhir_picu is None
            or (sekarang_ts - terakhir_picu) >= pd.Timedelta(hours=config.AUTO_RETRAIN_JAM)
        )
        if boleh_picu and not os.path.exists(FILE_PICU):
            os.makedirs(ARTIFACT_DIR, exist_ok=True)
            with open(FILE_PICU, "w", encoding="utf-8") as f:
                f.write("")
            conn.execute(
                """
                INSERT INTO status_loop (id, terakhir_picu_latih, diperbarui)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    terakhir_picu_latih = excluded.terakhir_picu_latih,
                    diperbarui = excluded.diperbarui
                """,
                (_fmt_ts(sekarang_ts), _fmt_ts(sekarang_ts)),
            )
            dipicu = True
            log_prediksi(
                f"PERINGATAN: MAE 6 jam model ({mae_model:.4f}) > Naif ({mae_naif:.4f}) "
                f"pada {n} pasangan. Menulis {FILE_PICU} kosong."
            )

    return dict(n=n, mae_model=mae_model, mae_naif=mae_naif, dipicu=dipicu)


def evaluasi_dan_kirim_telegram(conn: sqlite3.Connection, df: pd.DataFrame, hasil: dict) -> dict:
    """Kirim notifikasi Telegram bila NH3 aktual atau prakiraan 30 menit melewati batas waspada/bahaya
    (dengan jeda anti-spam TELEGRAM_JEDA_MENIT) atau kembali aman setelah waspada/bahaya."""
    if not config.TELEGRAM_AKTIF or not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        return dict(terkirim=False, alasan="tidak aktif/belum dikonfigurasi")

    nh3_akt = suhu_akt = ph_akt = None
    w_akt = "-"
    if df is not None and not df.empty and "nh3_mgl" in df.columns:
        df_v = df.dropna(subset=["nh3_mgl"])
        if not df_v.empty:
            ts_last = pd.Timestamp(df_v.index[-1])
            w_akt = f"{ts_last:%Y-%m-%d %H:%M} WIB"
            nh3_akt = _ke_float_atau_none(df_v["nh3_mgl"].iloc[-1])
            if "suhu" in df_v.columns:
                suhu_akt = _ke_float_atau_none(df_v["suhu"].iloc[-1])
            if "ph" in df_v.columns:
                ph_akt = _ke_float_atau_none(df_v["ph"].iloc[-1])

    pred_30 = None
    w_target = "-"
    tabel = hasil.get("tabel") if isinstance(hasil, dict) else None
    if tabel is not None and len(tabel) > 0:
        sub30 = tabel[tabel["menit_ke_depan"] == 30] if "menit_ke_depan" in tabel.columns else tabel.tail(1)
        if sub30.empty:
            sub30 = tabel.tail(1)
        pred_30 = _ke_float_atau_none(sub30["prediksi_nh3_mgl"].iloc[-1])
        w_target = f"{pd.Timestamp(sub30['waktu'].iloc[-1]):%H:%M} WIB"

    nilai_uji = [x for x in (nh3_akt, pred_30) if x is not None]
    if not nilai_uji:
        return dict(terkirim=False, alasan="belum ada nilai NH3")

    puncak = max(nilai_uji)
    if puncak >= config.BATAS_BAHAYA:
        level, rank = "BAHAYA", 2
    elif puncak >= config.BATAS_WASPADA:
        level, rank = "WASPADA", 1
    else:
        level, rank = "AMAN", 0

    rank_map = {"AMAN": 0, "WASPADA": 1, "BAHAYA": 2}
    st_row = conn.execute(
        "SELECT terakhir_notif_telegram, level_notif_terakhir FROM status_loop WHERE id = 1"
    ).fetchone()
    prev_level = (st_row["level_notif_terakhir"] if st_row and st_row["level_notif_terakhir"] else "AMAN")
    prev_rank = rank_map.get(prev_level, 0)
    last_ts = None
    if st_row and st_row["terakhir_notif_telegram"]:
        try:
            last_ts = pd.Timestamp(st_row["terakhir_notif_telegram"])
        except (ValueError, TypeError):
            last_ts = None

    sekarang_ts = sekarang()
    kirim = False
    if rank >= 1:
        if rank > prev_rank or last_ts is None:
            kirim = True
        elif (sekarang_ts - last_ts) >= pd.Timedelta(minutes=config.TELEGRAM_JEDA_MENIT):
            kirim = True
    elif rank == 0 and prev_rank >= 1:
        kirim = True

    if not kirim:
        return dict(terkirim=False, level=level, alasan="masih dalam jeda atau kondisi aman")

    ikon = "🚨" if level == "BAHAYA" else ("⚠️" if level == "WASPADA" else "✅")
    akt_str = f"{nh3_akt:.4f} mg/L" if nh3_akt is not None else "-"
    pred_str = f"{pred_30:.4f} mg/L (pukul {w_target})" if pred_30 is not None else "-"
    suhu_str = f"{suhu_akt:.1f} °C" if suhu_akt is not None else "-"
    ph_str = f"{ph_akt:.2f}" if ph_akt is not None else "-"

    if level == "BAHAYA":
        saran = "Saran: segera ganti air sebagian, hentikan pakan sementara, maksimalkan aerator, dan cek sensor."
    elif level == "WASPADA":
        saran = "Saran: pantau kolam ketat, kurangi pakan sementara, pastikan aerator optimal."
    else:
        saran = "Kadar NH3 aktual dan prakiraan +30 menit kembali berada di bawah batas waspada."

    teks = (
        f"{ikon} <b>PEMANTAU AMONIA KOLAM NILA — STATUS {level}</b>\n"
        f"Waktu data: {w_akt}\n"
        f"• NH3 Aktual: <b>{akt_str}</b>\n"
        f"• Prakiraan +30 mnt: <b>{pred_str}</b>\n"
        f"• Suhu / pH: {suhu_str} / {ph_str}\n"
        f"• Ambang: Waspada &ge; {config.BATAS_WASPADA:.2f} | Bahaya &ge; {config.BATAS_BAHAYA:.2f} mg/L\n\n"
        f"{saran}"
    )

    ok, ket = config.kirim_telegram(teks)
    if ok:
        conn.execute(
            """
            INSERT INTO status_loop (id, terakhir_notif_telegram, level_notif_terakhir, diperbarui)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                terakhir_notif_telegram = excluded.terakhir_notif_telegram,
                level_notif_terakhir = excluded.level_notif_terakhir,
                diperbarui = excluded.diperbarui
            """,
            (_fmt_ts(sekarang_ts), level, _fmt_ts(sekarang_ts)),
        )
        log_prediksi(f"Telegram [{level}]: {ket}")
    else:
        log_prediksi(f"PERINGATAN Telegram [{level}]: {ket}")
    return dict(terkirim=ok, level=level, keterangan=ket)


def catat_status_loop(
    conn: sqlite3.Connection,
    status_loop: str,
    status_prakiraan: str,
    pesan: str,
    waktu_data_terakhir: Optional[str] = None,
    sukses: bool = True,
) -> None:
    kini = _fmt_ts(sekarang())
    if sukses:
        conn.execute(
            """
            INSERT INTO status_loop (
                id, waktu_sukses_terakhir, waktu_data_terakhir,
                status_prakiraan, status_loop, pesan, diperbarui
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                waktu_sukses_terakhir = excluded.waktu_sukses_terakhir,
                waktu_data_terakhir = COALESCE(excluded.waktu_data_terakhir, status_loop.waktu_data_terakhir),
                status_prakiraan = excluded.status_prakiraan,
                status_loop = excluded.status_loop,
                pesan = excluded.pesan,
                diperbarui = excluded.diperbarui
            """,
            (kini, waktu_data_terakhir, status_prakiraan, status_loop, pesan, kini),
        )
    else:
        conn.execute(
            """
            INSERT INTO status_loop (
                id, status_prakiraan, status_loop, pesan, diperbarui
            ) VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status_prakiraan = excluded.status_prakiraan,
                status_loop = excluded.status_loop,
                pesan = excluded.pesan,
                diperbarui = excluded.diperbarui
            """,
            (status_prakiraan, status_loop, pesan, kini),
        )


def _baca_csv_dict(path: str, limit: int = 200) -> list:
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
        if len(df) > limit:
            df = df.tail(limit)
        return json.loads(df.to_json(orient="records"))
    except Exception:
        return []


def sinkron_ke_firebase(conn: sqlite3.Connection) -> None:
    """Sinkronkan ringkasan hasil prediksi & artefak ke Firebase RTDB agar dashboard online dapat membacanya."""
    if not config.SYNC_PREDIKSI_KE_FIREBASE:
        return
    if config.FIREBASE_TIPE != "rtdb":
        return
    kunci = config.FIREBASE_KUNCI
    if not kunci or not os.path.exists(kunci):
        return

    try:
        import firebase_admin
        from firebase_admin import credentials, db

        if not firebase_admin._apps:
            cred = credentials.Certificate(kunci)
            firebase_admin.initialize_app(cred, {"databaseURL": config.FIREBASE_URL})

        st_row = conn.execute("SELECT * FROM status_loop WHERE id = 1").fetchone()
        w_terakhir_row = conn.execute(
            "SELECT waktu_data_terakhir FROM prakiraan ORDER BY waktu_data_terakhir DESC LIMIT 1"
        ).fetchone()
        prakiraan_terbaru = []
        if w_terakhir_row:
            rows_latest = conn.execute(
                """
                SELECT waktu_dibuat, waktu_data_terakhir, waktu_target, menit_ke_depan,
                       prediksi, prediksi_mentah, naif, versi_model, mode, status
                FROM prakiraan
                WHERE waktu_data_terakhir = ?
                ORDER BY menit_ke_depan ASC
                """,
                (w_terakhir_row["waktu_data_terakhir"],),
            ).fetchall()
            prakiraan_terbaru = [dict(r) for r in rows_latest]

        rows_hist = conn.execute(
            """
            SELECT waktu_dibuat, waktu_data_terakhir, waktu_target, menit_ke_depan,
                   prediksi, prediksi_mentah, naif, versi_model, mode, status,
                   aktual, galat_model, galat_naif
            FROM prakiraan
            ORDER BY waktu_target DESC, menit_ke_depan ASC
            LIMIT 2500
            """
        ).fetchall()
        riwayat_prakiraan = [dict(r) for r in reversed(rows_hist)]

        payload = {
            "diperbarui": _fmt_ts(sekarang()),
            "status_loop": dict(st_row) if st_row else None,
            "prakiraan_terbaru": prakiraan_terbaru,
            "riwayat_prakiraan": riwayat_prakiraan,
            "aktif": baca_json(os.path.join(ARTIFACT_DIR, "aktif.json")),
            "rapor_terakhir": baca_json(os.path.join(ARTIFACT_DIR, "rapor_terakhir.json")),
            "status_training": baca_json(os.path.join(ARTIFACT_DIR, "status_training.json")),
            "riwayat_training": _baca_csv_dict(os.path.join(ARTIFACT_DIR, "riwayat_training.csv"), 100),
            "rapor_evaluasi": _baca_csv_dict(os.path.join(ARTIFACT_DIR, "rapor_evaluasi.csv"), 100),
        }
        db.reference(config.FIREBASE_PREDIKSI_PATH).set(payload)
    except Exception as e:
        log_prediksi(f"PERINGATAN: gagal sinkronisasi ringkasan prediksi ke Firebase: {type(e).__name__}: {e}")


def ekspor_prediksi_csv(conn: sqlite3.Connection, csv_path: str = config.PREDIKSI_CSV_PATH) -> int:
    """Simpan riwayat prakiraan 30 menit beserta aktual & galat terbaru ke berkas CSV lokal."""
    if not csv_path or not str(csv_path).strip():
        return 0
    try:
        rows = conn.execute(
            """
            SELECT waktu_dibuat, waktu_data_terakhir, waktu_target, menit_ke_depan,
                   prediksi, prediksi_mentah, naif, aktual, galat_model, galat_naif,
                   versi_model, mode, status
            FROM prakiraan
            WHERE menit_ke_depan = 30
            ORDER BY waktu_target ASC
            """
        ).fetchall()
        df_csv = pd.DataFrame([dict(r) for r in rows])
        if df_csv.empty:
            df_csv = pd.DataFrame(
                columns=[
                    "waktu_dibuat",
                    "waktu_data_terakhir",
                    "waktu_target",
                    "menit_ke_depan",
                    "prediksi",
                    "prediksi_mentah",
                    "naif",
                    "aktual",
                    "galat_model",
                    "galat_naif",
                    "versi_model",
                    "mode",
                    "status",
                ]
            )
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = csv_path + ".tmp"
        df_csv.to_csv(tmp_path, index=False)
        os.replace(tmp_path, csv_path)
        return len(df_csv)
    except OSError as e:
        log_prediksi(f"PERINGATAN: gagal menulis CSV lokal '{csv_path}' (mungkin sedang dibuka Excel): {e}")
        return 0
    except Exception as e:
        log_prediksi(f"PERINGATAN: gagal ekspor CSV lokal '{csv_path}': {type(e).__name__}: {e}")
        return 0


def jalankan_satu_siklus(db_path: str = DB_PATH) -> dict:
    """Jalankan satu siklus lengkap prediksi dan pembaruan SQLite."""
    conn = buka_db(db_path)
    inisialisasi_db(conn)
    try:
        df = ambil_mentah()
        hasil = prakiraan_aktif(df)
        n_aktual = upsert_aktual(conn, df)
        w_dibuat = _fmt_ts(sekarang())
        n_simpan = simpan_prakiraan(conn, hasil, w_dibuat)
        n_backfill = isi_aktual_dan_galat(conn, df)

        ref_ts = (
            pd.Timestamp(hasil["waktu_data_terakhir"])
            if hasil.get("waktu_data_terakhir") is not None
            else pd.Timestamp(df.index.max())
        )
        info_mae = evaluasi_mae_6jam_dan_picu(conn, ref_ts)

        st_prak = hasil.get("status", "unknown")
        w_data = _fmt_ts(hasil["waktu_data_terakhir"]) if hasil.get("waktu_data_terakhir") is not None else None
        pesan = hasil.get("pesan") or f"status={st_prak}, aktual={n_aktual}, baru={n_simpan}, matang={n_backfill}"
        catat_status_loop(
            conn,
            status_loop="hidup",
            status_prakiraan=st_prak,
            pesan=pesan,
            waktu_data_terakhir=w_data,
            sukses=True,
        )
        evaluasi_dan_kirim_telegram(conn, df, hasil)
        conn.commit()
        ekspor_prediksi_csv(conn, config.PREDIKSI_CSV_PATH)
        sinkron_ke_firebase(conn)

        ringkas_mae = ""
        if info_mae["mae_model"] is not None:
            ringkas_mae = (
                f" | MAE6j(n={info_mae['n']}): model={info_mae['mae_model']:.4f} vs naif={info_mae['mae_naif']:.4f}"
            )
        log_prediksi(
            f"Siklus OK | status={st_prak} mode={hasil.get('mode', '-')} "
            f"versi={hasil.get('versi', '-')} | simpan={n_simpan} matang={n_backfill}{ringkas_mae}"
        )
        return dict(ok=True, status=st_prak, n_simpan=n_simpan, n_backfill=n_backfill, mae=info_mae)
    except Exception as e:
        tb = traceback.format_exc()
        log_prediksi("ERROR saat siklus prediksi:\n" + tb)
        try:
            catat_status_loop(
                conn,
                status_loop="error",
                status_prakiraan="error",
                pesan=f"{type(e).__name__}: {e}",
                sukses=False,
            )
            conn.commit()
        except Exception:
            pass
        return dict(ok=False, error=str(e))
    finally:
        conn.close()


def hitung_detik_tidur_berikutnya(tunda_detik: int = config.TUNDA_SETELAH_KELIPATAN_DETIK) -> float:
    """Hitung detik menuju slot 5 menitan berikutnya + tunda_detik (mis. 00:05:45)."""
    kini = sekarang()
    dasar = kini.floor(f"{config.INTERVAL_MENIT}min")
    target = dasar + pd.Timedelta(seconds=tunda_detik)
    if kini >= target:
        target = dasar + pd.Timedelta(minutes=config.INTERVAL_MENIT, seconds=tunda_detik)
    return max(1.0, (target - kini).total_seconds())


def main() -> None:
    ap = argparse.ArgumentParser(description="Loop prediksi 5 menitan FEDformer ke SQLite")
    ap.add_argument("--sekali", action="store_true", help="jalankan satu siklus lalu keluar")
    ap.add_argument("--tanpa-tunggu-awal", action="store_true", help="langsung jalankan siklus pertama tanpa menunggu slot")
    ap.add_argument("--interval-detik", type=float, default=None, help="override jeda antar siklus (untuk uji/simulasi)")
    ap.add_argument("--uji-telegram", action="store_true", help="kirim pesan tes ke Bot Telegram lalu keluar")
    args = ap.parse_args()

    if args.uji_telegram:
        ok, ket = config.kirim_telegram(
            f"✅ <b>Tes Notifikasi Pemantau Amonia Kolam Nila</b>\n"
            f"Terhubung pada {_fmt_ts(sekarang())} WIB.\n"
            f"Ambang Waspada: &ge; {config.BATAS_WASPADA:.2f} mg/L | Bahaya: &ge; {config.BATAS_BAHAYA:.2f} mg/L"
        )
        print(("BERHASIL: " if ok else "GAGAL: ") + ket)
        return

    log_prediksi(
        f"predict_loop dimulai | db={DB_PATH} | tunda_slot=+{config.TUNDA_SETELAH_KELIPATAN_DETIK}s"
    )

    if args.sekali:
        jalankan_satu_siklus(DB_PATH)
        return

    pertama = True
    while True:
        try:
            if not (pertama and args.tanpa_tunggu_awal):
                tidur = args.interval_detik if args.interval_detik is not None else hitung_detik_tidur_berikutnya()
                time.sleep(tidur)
            pertama = False
            jalankan_satu_siklus(DB_PATH)
        except KeyboardInterrupt:
            log_prediksi("predict_loop dihentikan oleh pengguna.")
            break
        except Exception:
            log_prediksi("ERROR tak terduga di loop utama:\n" + traceback.format_exc())
            time.sleep(10)


if __name__ == "__main__":
    main()
