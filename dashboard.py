"""
dashboard.py - Dasbor Streamlit pemantau & prakiraan amonia (NH3) kolam mini ikan nila.

Aturan desain:
  - Tidak mengimpor torch dan tidak melatih model di dalam proses dashboard.
  - Mode lokal membaca dari SQLite (`riwayat.db`) dan folder `artifacts/`.
  - Mode online (Streamlit Cloud) membaca data aktual dari Firebase RTDB (`/sensor`)
    dan hasil prakiraan + status artefak dari Firebase RTDB (`/prediksi_live`) bila lokal tidak tersedia.
  - Auto-refresh setiap 1 menit, berbahasa Indonesia, dan nyaman dibuka di HP.
"""
import io
import json
import os
import shutil
import sqlite3
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None


st.set_page_config(
    page_title="Pemantau Amonia Kolam Nila",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def sekarang_lokal() -> pd.Timestamp:
    return pd.Timestamp.now(tz=config.ZONA_WAKTU).tz_localize(None)


def _baca_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _baca_csv_aman(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _baca_bytes_aman(path: str) -> Optional[bytes]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _render_png_uji_dari_seri(df_seri: pd.DataFrame, df_metrik: pd.DataFrame) -> Optional[bytes]:
    if df_seri.empty or "aktual_mgl" not in df_seri.columns:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        ts = pd.to_datetime(df_seri["waktu_target_30m"], errors="coerce")
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(11.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0]}
        )
        ax1.plot(ts, df_seri["aktual_mgl"], color="#0f172a", linewidth=2.1, label="Aktual (mg/L)")
        if "hybrid_mgl" in df_seri:
            ax1.plot(ts, df_seri["hybrid_mgl"], color="#0d9488", linewidth=2.0, label="Hybrid (FEDformer+DLinear+Naif)")
        if "FEDformer_mgl" in df_seri:
            ax1.plot(ts, df_seri["FEDformer_mgl"], color="#2563eb", linewidth=1.2, alpha=0.75, linestyle="--", label="FEDformer")
        if "DLinear_mgl" in df_seri:
            ax1.plot(ts, df_seri["DLinear_mgl"], color="#7c3aed", linewidth=1.2, alpha=0.75, linestyle="-.", label="DLinear")
        if "baseline_naif_mgl" in df_seri:
            ax1.plot(ts, df_seri["baseline_naif_mgl"], color="#d97706", linewidth=1.3, alpha=0.85, linestyle=":", label="Baseline Naif")
        subjudul = f"Hasil Prediksi pada Data Uji (Horizon +30 Menit, n={len(df_seri)} window)"
        if not df_metrik.empty and "Model" in df_metrik.columns:
            hyb = df_metrik[df_metrik["Model"] == "Hybrid"]
            naf = df_metrik[df_metrik["Model"] == "Baseline Naif"]
            if not hyb.empty and not naf.empty:
                r2v = hyb.iloc[0].get("R2 +30m")
                r2s = f"{float(r2v):.4f}" if pd.notna(r2v) else "-"
                subjudul += (
                    f"\nHybrid (+30m): MAE={float(hyb.iloc[0]['MAE +30m (mg/L)']):.4f} mg/L, "
                    f"RMSE={float(hyb.iloc[0]['RMSE +30m (mg/L)']):.4f} mg/L, R²={r2s} | "
                    f"Baseline Naif: MAE={float(naf.iloc[0]['MAE +30m (mg/L)']):.4f} mg/L"
                )
        ax1.set_title(subjudul, fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Kadar NH3 (mg/L)")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best", ncol=3, fontsize=8.5)

        if "galat_hybrid_mgl" in df_seri:
            ax2.plot(ts, df_seri["galat_hybrid_mgl"], color="#0d9488", linewidth=1.5, label="Galat |Hybrid - Aktual|")
        if "galat_naif_mgl" in df_seri:
            ax2.plot(ts, df_seri["galat_naif_mgl"], color="#d97706", linewidth=1.3, linestyle=":", label="Galat |Naif - Aktual|")
        ax2.set_ylabel("Galat Absolut (mg/L)")
        ax2.set_xlabel("Waktu Target (WIB)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="best", fontsize=8.5)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))
        fig.autofmt_xdate(rotation=25)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, facecolor="white")
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        return None


def _render_png_baseline_dari_df(df_metrik: pd.DataFrame, df_horizon: pd.DataFrame) -> Optional[bytes]:
    if df_metrik.empty or "Model" not in df_metrik.columns:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        has_h = not df_horizon.empty and "Horizon (menit)" in df_horizon.columns
        if has_h:
            fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
        else:
            fig, bx1 = plt.subplots(1, 1, figsize=(7.6, 4.6))
            bx2 = None

        labels_b = list(df_metrik["Model"])
        x_pos = np.arange(len(labels_b))
        has_rmse = "RMSE (mg/L)" in df_metrik.columns and df_metrik["RMSE (mg/L)"].notna().any()
        if has_rmse:
            lebar = 0.36
            b1 = bx1.bar(x_pos - lebar / 2, df_metrik["MAE (mg/L)"], width=lebar, color="#0d9488", label="MAE (mg/L)")
            b2 = bx1.bar(x_pos + lebar / 2, df_metrik["RMSE (mg/L)"].fillna(0), width=lebar, color="#2563eb", label="RMSE (mg/L)")
            bars_all = list(b1) + list(b2)
        else:
            b1 = bx1.bar(x_pos, df_metrik["MAE (mg/L)"], width=0.5, color="#0d9488", label="MAE (mg/L)")
            bars_all = list(b1)
        for b in bars_all:
            v = b.get_height()
            bx1.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)
        bx1.set_xticks(x_pos)
        bx1.set_xticklabels(labels_b, rotation=20, ha="right", fontsize=8.5)
        bx1.set_ylabel("Galat dalam Satuan Asli (mg/L)")
        bx1.set_title("Perbandingan Metrik dengan Baseline (Data Uji)", fontsize=10, fontweight="bold")
        bx1.grid(True, axis="y", linestyle=":", alpha=0.5)
        bx1.legend(fontsize=8.5)

        if bx2 is not None:
            for mdl in df_horizon["Model"].unique():
                sub_h = df_horizon[df_horizon["Model"] == mdl]
                bx2.plot(sub_h["Horizon (menit)"], sub_h["MAE (mg/L)"], marker="o", linewidth=1.8, markersize=4.5, label=mdl)
            bx2.set_xlabel("Horizon Prediksi (Menit ke Depan)")
            bx2.set_ylabel("MAE (mg/L)")
            bx2.set_title("MAE per Horizon (+5 s/d +30 Menit)", fontsize=10, fontweight="bold")
            bx2.grid(True, linestyle=":", alpha=0.5)
            bx2.legend(fontsize=8)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, facecolor="white")
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        return None


def _zona_nh3(nilai: Optional[float]) -> Tuple[str, str]:
    if nilai is None or pd.isna(nilai):
        return "Tidak Ada Data", "off"
    if nilai >= config.BATAS_BAHAYA:
        return "Bahaya", "inverse"
    if nilai >= config.BATAS_WASPADA:
        return "Waspada", "normal"
    return "Aman", "normal"


def _ada_secrets_firebase() -> bool:
    try:
        return "firebase" in st.secrets and "service_account" in st.secrets["firebase"]
    except Exception:
        return False


def _inisialisasi_firebase_cloud():
    import firebase_admin
    from firebase_admin import credentials

    if firebase_admin._apps:
        return
    fb_sec = st.secrets["firebase"]
    sa_dict = dict(fb_sec["service_account"])
    cred = credentials.Certificate(sa_dict)
    db_url = fb_sec.get("database_url", config.FIREBASE_URL)
    firebase_admin.initialize_app(cred, {"databaseURL": db_url})


def _ke_waktu_lokal(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().median() > 1e11 else "s"
        return pd.to_datetime(s, unit=unit, utc=True).dt.tz_convert(config.ZONA_WAKTU).dt.tz_localize(None)
    t = pd.to_datetime(s, errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(config.ZONA_WAKTU).dt.tz_localize(None)
    return t


def _ambil_fb_secrets_cfg() -> Dict[str, Any]:
    try:
        if "firebase" in st.secrets:
            return dict(st.secrets["firebase"])
    except Exception:
        pass
    return {}


def _ambil_kredensial_telegram() -> Tuple[str, str]:
    tok = config.TELEGRAM_BOT_TOKEN
    cid = config.TELEGRAM_CHAT_ID
    try:
        if "telegram" in st.secrets:
            tg_sec = dict(st.secrets["telegram"])
            tok = str(tg_sec.get("bot_token") or tok or "").strip()
            cid = str(tg_sec.get("chat_id") or cid or "").strip()
    except Exception:
        pass
    return tok, cid


def _ambil_rtdb_json(db_url: str, path: str) -> Any:
    if _ada_secrets_firebase():
        _inisialisasi_firebase_cloud()
        from firebase_admin import db

        return db.reference(path).get()
    url = f"{db_url.rstrip('/')}/{path.lstrip('/')}.json"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        teks = resp.read().decode("utf-8")
        return json.loads(teks) if teks else None


@st.cache_data(ttl=50, show_spinner=False)
def muat_data_cloud() -> Dict[str, Any]:
    """Ambil data aktual dari Firebase RTDB (/device/history) dan prakiraan (/prediksi_live)."""
    fb_sec = _ambil_fb_secrets_cfg()
    db_url = fb_sec.get("database_url", config.FIREBASE_URL)
    sensor_path = fb_sec.get("sensor_path", config.FIREBASE_PATH)
    pred_path = fb_sec.get("prediksi_path", config.FIREBASE_PREDIKSI_PATH)
    fields = dict(fb_sec.get("fields", config.FIREBASE_FIELD))

    raw_sensor = _ambil_rtdb_json(db_url, sensor_path) or {}
    if isinstance(raw_sensor, dict):
        baris_sensor = []
        baris_tabel = []
        for k, v in raw_sensor.items():
            if not isinstance(v, dict):
                continue
            baris_sensor.append(v)
            row_t = dict(v)
            row_t["id_data"] = str(k)
            baris_tabel.append(row_t)
    else:
        baris_sensor = [r for r in raw_sensor if isinstance(r, dict)]
        baris_tabel = [dict(r, id_data=str(idx)) for idx, r in enumerate(baris_sensor)]

    # Sertakan device/current bila tersedia agar pembacaan terbaru selalu masuk
    try:
        cur_node = _ambil_rtdb_json(db_url, "device/current")
        if isinstance(cur_node, dict) and cur_node.get("waktu"):
            waktu_sudah = {str(r.get("waktu")) for r in baris_sensor}
            if str(cur_node.get("waktu")) not in waktu_sudah:
                baris_sensor.append(cur_node)
                row_c = dict(cur_node)
                row_c["id_data"] = "current"
                baris_tabel.append(row_c)
    except Exception:
        pass

    df_riwayat_sensor = pd.DataFrame(baris_tabel)
    if not df_riwayat_sensor.empty:
        peta_judul = {
            "waktu": "Waktu (WIB)",
            "suhu_c": "Suhu (°C)",
            "suhu": "Suhu (°C)",
            "ph": "pH Air",
            "nh3_ppm": "Amonia NH3 (ppm)",
            "status": "Status",
            "id_data": "ID Data",
        }
        df_riwayat_sensor = df_riwayat_sensor.rename(columns=peta_judul)
        if "Waktu (WIB)" in df_riwayat_sensor.columns:
            df_riwayat_sensor["_ts_sort"] = pd.to_datetime(
                df_riwayat_sensor["Waktu (WIB)"], errors="coerce"
            )
            df_riwayat_sensor = (
                df_riwayat_sensor.sort_values("_ts_sort", ascending=False, na_position="last")
                .drop(columns=["_ts_sort"])
                .reset_index(drop=True)
            )
        urutan = [
            "Waktu (WIB)",
            "Suhu (°C)",
            "pH Air",
            "Amonia NH3 (ppm)",
            "Status",
            "ID Data",
            "nh3_mgl",
            "ph_sensor",
            "suhu_sensor",
            "tan",
        ]
        kol_tampil = [c for c in urutan if c in df_riwayat_sensor.columns] + [
            c for c in df_riwayat_sensor.columns if c not in urutan
        ]
        df_riwayat_sensor = df_riwayat_sensor[kol_tampil]

    df_aktual = pd.DataFrame(baris_sensor).rename(columns={v: k for k, v in fields.items()})
    if not df_aktual.empty and "waktu" in df_aktual.columns:
        df_aktual["waktu"] = _ke_waktu_lokal(df_aktual["waktu"])
        df_aktual = df_aktual.dropna(subset=["waktu"]).copy()
        df_aktual["waktu"] = df_aktual["waktu"].dt.round("5min")
        for col in ("nh3_mgl", "suhu", "ph"):
            if col in df_aktual.columns:
                df_aktual[col] = pd.to_numeric(df_aktual[col], errors="coerce")
        df_aktual = df_aktual.sort_values("waktu").drop_duplicates(subset=["waktu"], keep="first")
        batas_14h = df_aktual["waktu"].max() - pd.Timedelta(days=config.RETENSI_AKTUAL_HARI)
        df_aktual = df_aktual[df_aktual["waktu"] >= batas_14h].reset_index(drop=True)
    else:
        df_aktual = pd.DataFrame(columns=["waktu", "nh3_mgl", "suhu", "ph", "catatan"])

    pred_node = _ambil_rtdb_json(db_url, pred_path) or {}
    df_prak = pd.DataFrame(pred_node.get("riwayat_prakiraan") or [])
    if not df_prak.empty:
        for col in ("waktu_dibuat", "waktu_data_terakhir", "waktu_target"):
            if col in df_prak.columns:
                df_prak[col] = pd.to_datetime(df_prak[col], errors="coerce")
            else:
                df_prak[col] = pd.NaT
        for col in ("menit_ke_depan", "prediksi", "prediksi_mentah", "naif", "aktual", "galat_model", "galat_naif"):
            if col in df_prak.columns:
                df_prak[col] = pd.to_numeric(df_prak[col], errors="coerce")
            else:
                df_prak[col] = np.nan

    df_terbaru = pd.DataFrame(pred_node.get("prakiraan_terbaru") or [])
    if not df_terbaru.empty:
        for col in ("waktu_dibuat", "waktu_data_terakhir", "waktu_target"):
            if col in df_terbaru.columns:
                df_terbaru[col] = pd.to_datetime(df_terbaru[col], errors="coerce")
            else:
                df_terbaru[col] = pd.NaT
        for col in ("menit_ke_depan", "prediksi", "prediksi_mentah", "naif"):
            if col in df_terbaru.columns:
                df_terbaru[col] = pd.to_numeric(df_terbaru[col], errors="coerce")
            else:
                df_terbaru[col] = np.nan

    rapor_cloud = pred_node.get("rapor_terakhir") or {}
    return dict(
        sumber="cloud",
        aktual=df_aktual,
        riwayat_sensor=df_riwayat_sensor,
        prakiraan=df_prak,
        prakiraan_terbaru=df_terbaru,
        status_loop=pred_node.get("status_loop"),
        aktif=pred_node.get("aktif"),
        rapor=pred_node.get("rapor_terakhir"),
        status_training=pred_node.get("status_training"),
        riwayat_training=pd.DataFrame(pred_node.get("riwayat_training") or []),
        rapor_evaluasi=pd.DataFrame(pred_node.get("rapor_evaluasi") or []),
        tabel_metrik_uji=pd.DataFrame(rapor_cloud.get("tabel_metrik_uji") or []),
        tabel_horizon_uji=pd.DataFrame(rapor_cloud.get("metrik_per_horizon_uji") or []),
        hasil_uji_prediksi=pd.DataFrame(rapor_cloud.get("seri_uji_30m") or []),
        png_uji=None,
        png_baseline=None,
        png_loss=None,
        png_loss_fed=None,
        riwayat_loss=pd.DataFrame(),
        meta_aktif=None,
    )


def muat_data_lokal() -> Dict[str, Any]:
    """Baca hanya dari SQLite `riwayat.db` dan berkas di folder `artifacts/`."""
    db_path = config.DB_PATH
    art_dir = config.ARTIFACT_DIR

    df_aktual = pd.DataFrame(columns=["waktu", "nh3_mgl", "suhu", "ph", "catatan"])
    df_prak = pd.DataFrame()
    df_terbaru = pd.DataFrame()
    status_loop = None

    if os.path.exists(db_path):
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "aktual" in tables:
                df_aktual = pd.read_sql_query("SELECT * FROM aktual ORDER BY waktu ASC", conn)
                if not df_aktual.empty:
                    df_aktual["waktu"] = pd.to_datetime(df_aktual["waktu"], errors="coerce")
            if "prakiraan" in tables:
                df_prak = pd.read_sql_query(
                    "SELECT * FROM prakiraan ORDER BY waktu_target ASC, menit_ke_depan ASC", conn
                )
                if not df_prak.empty:
                    for col in ("waktu_dibuat", "waktu_data_terakhir", "waktu_target"):
                        df_prak[col] = pd.to_datetime(df_prak[col], errors="coerce")
                    terakhir = df_prak["waktu_data_terakhir"].max()
                    df_terbaru = df_prak[df_prak["waktu_data_terakhir"] == terakhir].sort_values(
                        "menit_ke_depan"
                    )
            if "status_loop" in tables:
                cur = conn.execute("SELECT * FROM status_loop WHERE id = 1")
                row = cur.fetchone()
                if row:
                    cols = [d[0] for d in cur.description]
                    status_loop = dict(zip(cols, row))
        finally:
            conn.close()

    aktif = _baca_json(os.path.join(art_dir, "aktif.json"))
    meta_aktif = None
    if aktif and aktif.get("dir"):
        meta_aktif = _baca_json(os.path.join(art_dir, aktif["dir"], "meta.json"))

    riwayat_lokal = df_aktual.copy()
    if not riwayat_lokal.empty:
        riwayat_lokal = riwayat_lokal.sort_values("waktu", ascending=False).rename(
            columns={
                "waktu": "Waktu (WIB)",
                "suhu": "Suhu (°C)",
                "ph": "pH Air",
                "catatan": "Status",
            }
        )

    rapor_lokal = _baca_json(os.path.join(art_dir, "rapor_terakhir.json"))
    tbl_uji_csv = _baca_csv_aman(os.path.join(art_dir, "tabel_metrik_uji.csv"))
    if tbl_uji_csv.empty and isinstance(rapor_lokal, dict) and rapor_lokal.get("tabel_metrik_uji"):
        tbl_uji_csv = pd.DataFrame(rapor_lokal["tabel_metrik_uji"])
    tbl_hor_csv = _baca_csv_aman(os.path.join(art_dir, "tabel_metrik_horizon_uji.csv"))
    if tbl_hor_csv.empty and isinstance(rapor_lokal, dict) and rapor_lokal.get("metrik_per_horizon_uji"):
        tbl_hor_csv = pd.DataFrame(rapor_lokal["metrik_per_horizon_uji"])
    seri_uji_csv = _baca_csv_aman(os.path.join(art_dir, "hasil_uji_prediksi.csv"))
    if seri_uji_csv.empty and isinstance(rapor_lokal, dict) and rapor_lokal.get("seri_uji_30m"):
        seri_uji_csv = pd.DataFrame(rapor_lokal["seri_uji_30m"])

    return dict(
        sumber="lokal",
        aktual=df_aktual,
        riwayat_sensor=riwayat_lokal,
        prakiraan=df_prak,
        prakiraan_terbaru=df_terbaru,
        status_loop=status_loop,
        aktif=aktif,
        meta_aktif=meta_aktif,
        rapor=rapor_lokal,
        status_training=_baca_json(os.path.join(art_dir, "status_training.json")),
        riwayat_training=_baca_csv_aman(os.path.join(art_dir, "riwayat_training.csv")),
        rapor_evaluasi=_baca_csv_aman(os.path.join(art_dir, "rapor_evaluasi.csv")),
        tabel_metrik_uji=tbl_uji_csv,
        tabel_horizon_uji=tbl_hor_csv,
        hasil_uji_prediksi=seri_uji_csv,
        png_uji=_baca_bytes_aman(os.path.join(art_dir, "hasil_uji_prediksi_vs_aktual.png")),
        png_baseline=_baca_bytes_aman(os.path.join(art_dir, "perbandingan_baseline_uji.png")),
        png_loss=_baca_bytes_aman(os.path.join(art_dir, "kurva_loss.png")),
        png_loss_fed=_baca_bytes_aman(os.path.join(art_dir, "kurva_loss_fedformer.png")),
        riwayat_loss=_baca_csv_aman(os.path.join(art_dir, "riwayat_loss.csv")),
    )


def tentukan_status_sistem(data: Dict[str, Any], umur_data_menit: Optional[float]) -> Tuple[str, str]:
    st_loop = data.get("status_loop")
    if not st_loop:
        if not data.get("aktif"):
            return "Menunggu model", "Loop prediksi belum berjalan atau belum ada data."
        return "Belum terhubung", "Tabel status_loop belum tersedia."

    if st_loop.get("status_loop") == "error":
        return "Error", st_loop.get("pesan") or "Terjadi error pada siklus prediksi terakhir."

    waktu_sukses = st_loop.get("waktu_sukses_terakhir")
    if not waktu_sukses:
        return "Menunggu data", st_loop.get("pesan") or "Belum ada siklus prediksi yang sukses."

    umur_loop = (sekarang_lokal() - pd.Timestamp(waktu_sukses)).total_seconds() / 60
    if umur_loop > config.MAKS_UMUR_LOOP_MENIT:
        return "Loop terhenti / basi", f"Detak jantung loop terakhir {umur_loop:.1f} menit lalu."

    st_prak = st_loop.get("status_prakiraan")
    if st_prak == "belum_ada_model":
        return "Loop hidup (belum ada model)", "Menunggu training pertama selesai."
    if st_prak == "menunggu_data":
        return "Loop hidup (menunggu data)", st_loop.get("pesan") or "Data valid belum mencukupi jendela input."
    if st_prak == "data_basi" or (umur_data_menit is not None and umur_data_menit > config.MAKS_UMUR_DATA_MENIT):
        return "Data basi", f"Umur data sensor terakhir {umur_data_menit:.1f} menit."
    return "Loop hidup", "Berjalan normal (memperbarui prakiraan 30 menit tiap data baru masuk)."


def filter_rentang(df: pd.DataFrame, col_waktu: str, rentang: str) -> pd.DataFrame:
    if df.empty or col_waktu not in df.columns:
        return df
    df_valid = df.dropna(subset=[col_waktu]).copy()
    if df_valid.empty or rentang == "Semua":
        return df_valid
    jam = 6 if rentang == "6 jam" else 24
    batas = df_valid[col_waktu].max() - pd.Timedelta(hours=jam)
    return df_valid[df_valid[col_waktu] >= batas]


def hitung_metrik_perbandingan(df_slice: pd.DataFrame) -> Dict[str, Any]:
    """Hitung MAE, MSE, RMSE, dan R² model untuk pasangan matang."""
    kosong: Dict[str, Any] = dict(
        mae_model=None,
        mse_model=None,
        rmse_model=None,
        r2_model=None,
        n=0,
    )
    if df_slice.empty or not {"aktual", "prediksi"}.issubset(df_slice.columns):
        return kosong
    valid = df_slice.dropna(subset=["aktual", "prediksi"])
    if valid.empty:
        return kosong

    akt = valid["aktual"].astype(float).to_numpy()
    pred = valid["prediksi"].astype(float).to_numpy()
    err_m = pred - akt

    mae_m = float(np.abs(err_m).mean())
    ss_res = float(np.sum(err_m ** 2))
    mse_m = ss_res / len(valid)
    rmse_m = float(np.sqrt(mse_m))

    r2_m: Optional[float] = None
    if len(valid) >= 2:
        ss_tot = float(np.sum((akt - np.mean(akt)) ** 2))
        if ss_tot > 1e-12:
            r2_m = float(1.0 - ss_res / ss_tot)

    return dict(
        mae_model=mae_m,
        mse_model=mse_m,
        rmse_model=rmse_m,
        r2_model=r2_m,
        n=len(valid),
    )


def buat_grafik_utama(
    df_aktual: pd.DataFrame,
    df_prak_30: pd.DataFrame,
    df_terbaru: pd.DataFrame,
    rentang: str,
) -> go.Figure:
    """Satu grafik Plotly berisi Aktual, Prediksi 30 Menit, dan proyeksi +30 menit."""
    akt_f = filter_rentang(df_aktual, "waktu", rentang)
    prak_f = filter_rentang(df_prak_30, "waktu_target", rentang)

    fig = go.Figure()

    if not akt_f.empty and "nh3_mgl" in akt_f.columns:
        fig.add_trace(
            go.Scatter(
                x=akt_f["waktu"],
                y=akt_f["nh3_mgl"],
                mode="lines",
                name="Aktual (T)",
                line=dict(color="#1d4ed8", width=2.4),
                connectgaps=False,
            )
        )

    if not prak_f.empty:
        fig.add_trace(
            go.Scatter(
                x=prak_f["waktu_target"],
                y=prak_f["prediksi"],
                mode="lines",
                name="Prediksi Hybrid (30 mnt sebelum T)",
                line=dict(color="#0d9488", width=2.2),
            )
        )

    # Ujung kanan: prakiraan +30 menit terbaru ke depan sebagai garis putus-putus
    if not df_terbaru.empty and not akt_f.empty:
        t_last = akt_f["waktu"].dropna().max()
        y_last_row = akt_f[akt_f["waktu"] == t_last]["nh3_mgl"].dropna()
        fut_30 = (
            df_terbaru[df_terbaru["menit_ke_depan"] == 30]
            if "menit_ke_depan" in df_terbaru.columns
            else df_terbaru.tail(1)
        )
        if fut_30.empty:
            fut_30 = df_terbaru.sort_values("menit_ke_depan").tail(1)
        xs_fut = list(fut_30["waktu_target"])
        ys_fut = list(fut_30["prediksi"])
        if not y_last_row.empty and xs_fut:
            xs_fut = [t_last] + xs_fut
            ys_fut = [float(y_last_row.iloc[-1])] + ys_fut
        fig.add_trace(
            go.Scatter(
                x=xs_fut,
                y=ys_fut,
                mode="lines+markers",
                name="Prakiraan +30 menit",
                line=dict(color="#0f766e", width=2.5, dash="dash"),
                marker=dict(size=7),
            )
        )

    fig.add_hline(
        y=config.BATAS_WASPADA,
        line_dash="dash",
        line_color="#d97706",
        line_width=1.2,
        annotation_text=f"Waspada ({config.BATAS_WASPADA} mg/L)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=config.BATAS_BAHAYA,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.2,
        annotation_text=f"Bahaya ({config.BATAS_BAHAYA} mg/L)",
        annotation_position="top left",
    )

    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Waktu (WIB)",
        yaxis_title="NH3 (mg/L)",
        hovermode="x unified",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def main() -> None:
    if st_autorefresh is not None:
        st_autorefresh(interval=60_000, key="auto_refresh_1_menit")

    st.title("Pemantau & Prakiraan Amonia (NH3) Kolam Nila")

    lokal_ada = os.path.exists(config.DB_PATH) or os.path.exists(config.ARTIFACT_DIR)
    cloud_ada = _ada_secrets_firebase() or bool(config.FIREBASE_URL)

    if not lokal_ada:
        mode_sumber = "cloud"
    elif cloud_ada:
        pilihan = st.sidebar.radio("Sumber Data Dashboard", ["Lokal (SQLite & artifacts)", "Online (Firebase RTDB)"])
        mode_sumber = "cloud" if pilihan.startswith("Online") else "lokal"
    else:
        mode_sumber = "lokal"

    try:
        data = muat_data_cloud() if mode_sumber == "cloud" else muat_data_lokal()
    except Exception as e:
        st.error(f"Gagal memuat data ({mode_sumber}): {type(e).__name__}: {e}")
        return

    df_aktual = data["aktual"]
    df_prak = data["prakiraan"]
    df_terbaru = data["prakiraan_terbaru"]
    aktif = data.get("aktif") or {}
    meta_aktif = data.get("meta_aktif") or {}
    rapor = data.get("rapor") or {}
    st_train = data.get("status_training") or {}

    # --- Hitung ringkasan terkini ---
    nh3_terakhir = None
    nh3_delta = None
    waktu_terakhir = None
    umur_menit = None
    if not df_aktual.empty and "nh3_mgl" in df_aktual.columns:
        valid_nh3 = df_aktual.dropna(subset=["nh3_mgl"]).sort_values("waktu")
        if not valid_nh3.empty:
            nh3_terakhir = float(valid_nh3["nh3_mgl"].iloc[-1])
            waktu_terakhir = pd.Timestamp(valid_nh3["waktu"].iloc[-1])
            umur_menit = (sekarang_lokal() - waktu_terakhir).total_seconds() / 60
            if len(valid_nh3) >= 2:
                nh3_delta = nh3_terakhir - float(valid_nh3["nh3_mgl"].iloc[-2])

    zona_label, zona_delta_color = _zona_nh3(nh3_terakhir)
    status_sys, ket_sys = tentukan_status_sistem(data, umur_menit)
    versi_aktif = aktif.get("versi") or rapor.get("versi_aktif") or "-"
    mode_aktif = aktif.get("mode") or rapor.get("mode") or "-"
    kapan_dilatih = meta_aktif.get("dibuat") or rapor.get("waktu") or aktif.get("diperbarui") or "-"
    if isinstance(kapan_dilatih, str) and len(kapan_dilatih) >= 16:
        kapan_dilatih_ringkas = kapan_dilatih[:16]
    else:
        kapan_dilatih_ringkas = str(kapan_dilatih)

    st.caption(
        f"Sumber: {'Firebase RTDB (Online)' if mode_sumber == 'cloud' else 'SQLite Lokal & artifacts/'} "
        f"| Auto-refresh tiap 1 menit | Pembaruan tampilan: {sekarang_lokal():%Y-%m-%d %H:%M:%S}"
    )

    # =================== 1. KARTU RINGKAS ===================
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "NH3 Terakhir",
        f"{nh3_terakhir:.3f} mg/L" if nh3_terakhir is not None else "-",
        delta=f"{nh3_delta:+.3f}" if nh3_delta is not None else None,
        delta_color="inverse",
    )
    c2.metric("Status Zona", zona_label, delta=f"Waspada >= {config.BATAS_WASPADA}", delta_color=zona_delta_color)
    c3.metric(
        "Waktu Data Terakhir",
        f"{waktu_terakhir:%d-%m %H:%M}" if waktu_terakhir is not None else "-",
        delta=f"Umur {umur_menit:.1f} mnt" if umur_menit is not None else None,
        delta_color="off",
    )
    c4.metric("Status Sistem", status_sys, delta=ket_sys[:38], delta_color="off")

    c5, c6, c7 = st.columns(3)
    c5.metric("Versi Model Aktif", str(versi_aktif))
    c6.metric("Mode Prediksi", "HYBRID" if mode_aktif == "model" else "CADANGAN")
    c7.metric("Terakhir Model Dilatih", kapan_dilatih_ringkas)

    # =================== 2. PANEL PERINGATAN DINI ===================
    st.subheader("Peringatan Dini (Prakiraan 30 Menit)")
    df_terbaru_30 = (
        df_terbaru[df_terbaru["menit_ke_depan"] == 30]
        if (not df_terbaru.empty and "menit_ke_depan" in df_terbaru.columns)
        else df_terbaru.tail(1)
    )
    if df_terbaru_30.empty and not df_terbaru.empty:
        df_terbaru_30 = df_terbaru.sort_values("menit_ke_depan").tail(1)
    if not df_terbaru_30.empty:
        puncak = float(df_terbaru_30["prediksi"].iloc[-1])
        waktu_puncak = df_terbaru_30["waktu_target"].iloc[-1]
        w_puncak_str = f"{pd.Timestamp(waktu_puncak):%H:%M}" if pd.notna(waktu_puncak) else "-"
        if puncak >= config.BATAS_BAHAYA:
            st.error(
                f"**PERINGATAN BAHAYA**: Prakiraan NH3 mencapai **{puncak:.3f} mg/L** pada pukul **{w_puncak_str}** "
                f"(melewati batas bahaya {config.BATAS_BAHAYA} mg/L). "
                "Rekomendasi: segera pertimbangkan ganti air sebagian, hentikan pemberian pakan sementara, "
                "tingkatkan aerasi kolam, dan periksa pembacaan sensor. *(Tidak ada kontrol aktuator otomatis)*."
            )
        elif puncak >= config.BATAS_WASPADA:
            st.warning(
                f"**PERINGATAN WASPADA**: Prakiraan NH3 mencapai **{puncak:.3f} mg/L** pada pukul **{w_puncak_str}** "
                f"(melewati batas waspada {config.BATAS_WASPADA} mg/L). "
                "Rekomendasi: pantau ketat kolam, kurangi pakan sementara, pastikan aerator optimal, "
                "dan siapkan penggantian air sebagian bila tren terus naik. *(Tidak ada kontrol aktuator otomatis)*."
            )
        else:
            st.success(
                f"Prakiraan 30 menit ke depan aman (puncak **{puncak:.3f} mg/L** < batas waspada {config.BATAS_WASPADA} mg/L)."
            )
    else:
        st.info("Belum ada titik prakiraan terbaru untuk dievaluasi oleh panel peringatan dini.")

    # =================== 3. GRAFIK UTAMA (AKTUAL VS PREDIKSI HYBRID 30 MENIT) ===================
    st.subheader("Grafik Utama: Pembanding Aktual vs Prediksi Hybrid 30 Menit")
    rentang = st.radio("Rentang Waktu", ["6 jam", "24 jam", "Semua"], index=1, horizontal=True)

    df_prak_30 = (
        df_prak[df_prak["menit_ke_depan"] == 30].copy()
        if (not df_prak.empty and "menit_ke_depan" in df_prak.columns)
        else pd.DataFrame()
    )

    if df_prak_30.empty:
        st.caption(
            "Garis **Prediksi Hybrid 30 Menit** pembanding akan muncul otomatis begitu model selesai dilatih dan `predict_loop.py` berjalan memperbarui prakiraan **30 menit ke depan** secara berkala."
        )

    fig_utama = buat_grafik_utama(df_aktual, df_prak_30, df_terbaru, rentang)
    st.plotly_chart(fig_utama, use_container_width=True)

    prak_rentang = filter_rentang(df_prak_30, "waktu_target", rentang)
    met_r = hitung_metrik_perbandingan(prak_rentang)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"MAE Model ({rentang})",
        f"{met_r['mae_model']:.4f} mg/L" if met_r["mae_model"] is not None else "-",
        delta=f"n={met_r['n']} pasang matang",
        delta_color="off",
    )
    m2.metric(
        f"MSE Model ({rentang})",
        f"{met_r['mse_model']:.6f}" if met_r["mse_model"] is not None else "-",
    )
    m3.metric(
        f"RMSE Model ({rentang})",
        f"{met_r['rmse_model']:.4f} mg/L" if met_r["rmse_model"] is not None else "-",
    )
    r2_val = met_r["r2_model"]
    r2_delta = None
    if r2_val is None and met_r["n"] > 0:
        r2_delta = "butuh n >= 2" if met_r["n"] < 2 else "aktual konstan"
    m4.metric(
        f"R² ({rentang})",
        f"{r2_val:.4f}" if r2_val is not None else "-",
        delta=r2_delta,
        delta_color="off",
    )

    # =================== TABEL AKTUAL VS HYBRID & AKURASI ===================
    st.subheader("Tabel Perbandingan (Tiap 30 Menit): Data Aktual vs Data Hybrid & Akurasi")
    sumber_hybrid = prak_rentang.copy() if not prak_rentang.empty else pd.DataFrame(
        columns=["waktu_target", "prediksi", "aktual"]
    )
    if (
        not df_terbaru_30.empty
        and {"waktu_target", "prediksi"}.issubset(df_terbaru_30.columns)
    ):
        terbaru_add = df_terbaru_30[["waktu_target", "prediksi"]].copy()
        terbaru_add["aktual"] = np.nan
        if sumber_hybrid.empty:
            sumber_hybrid = terbaru_add
        else:
            existing_wt = set(pd.to_datetime(sumber_hybrid["waktu_target"], errors="coerce").dropna())
            terbaru_add = terbaru_add[
                ~pd.to_datetime(terbaru_add["waktu_target"], errors="coerce").isin(existing_wt)
            ]
            if not terbaru_add.empty:
                sumber_hybrid = pd.concat([sumber_hybrid, terbaru_add], ignore_index=True)

    if not sumber_hybrid.empty and {"waktu_target", "prediksi"}.issubset(sumber_hybrid.columns):
        if "aktual" not in sumber_hybrid.columns:
            sumber_hybrid["aktual"] = np.nan

        peta_aktual_5m: Dict[pd.Timestamp, float] = {}
        if not df_aktual.empty and {"waktu", "nh3_mgl"}.issubset(df_aktual.columns):
            df_akt_valid = df_aktual.dropna(subset=["waktu", "nh3_mgl"]).copy()
            if not df_akt_valid.empty:
                df_akt_valid["_w5"] = pd.to_datetime(df_akt_valid["waktu"], errors="coerce").dt.round("5min")
                df_akt_valid = df_akt_valid.dropna(subset=["_w5"])
                peta_aktual_5m = dict(zip(df_akt_valid["_w5"], df_akt_valid["nh3_mgl"].astype(float)))

        sumber_hybrid = sumber_hybrid.dropna(subset=["waktu_target"]).copy()
        sumber_hybrid["_wt5"] = pd.to_datetime(sumber_hybrid["waktu_target"], errors="coerce").dt.round("5min")
        sumber_hybrid = (
            sumber_hybrid[sumber_hybrid["_wt5"].notna() & (sumber_hybrid["_wt5"].dt.minute % 30 == 0)]
            .drop_duplicates(subset=["_wt5"], keep="first")
            .sort_values("_wt5", ascending=False)
        )

        baris_banding = []
        idx_waktu = []
        daftar_akurasi = []
        for _, r in sumber_hybrid.iterrows():
            wt = pd.Timestamp(r["_wt5"])
            hyb = pd.to_numeric(r.get("prediksi"), errors="coerce")
            akt = pd.to_numeric(r.get("aktual"), errors="coerce")
            if pd.isna(akt) and peta_aktual_5m:
                akt = peta_aktual_5m.get(wt, np.nan)

            acc_val: Optional[float] = None
            if pd.notna(akt) and pd.notna(hyb):
                akt_f = float(akt)
                hyb_f = float(hyb)
                if akt_f > 0:
                    acc_val = max(0.0, (1.0 - abs(hyb_f - akt_f) / akt_f) * 100.0)
                elif abs(hyb_f - akt_f) < 1e-6:
                    acc_val = 100.0

            if acc_val is not None:
                daftar_akurasi.append(acc_val)
                acc_str = f"{acc_val:.2f}%"
            elif pd.notna(akt):
                acc_str = "-"
            else:
                acc_str = "Menunggu"

            idx_waktu.append(f"{wt:%Y-%m-%d %H:%M}")
            baris_banding.append(
                {
                    "Data Aktual (mg/L)": f"{float(akt):.4f}" if pd.notna(akt) else "Menunggu",
                    "Data Hybrid (mg/L)": f"{float(hyb):.4f}" if pd.notna(hyb) else "-",
                    "Akurasi (%)": acc_str,
                }
            )

        if baris_banding:
            df_banding = pd.DataFrame(baris_banding, index=pd.Index(idx_waktu, name="Waktu Target (WIB)"))
            if daftar_akurasi:
                st.caption(
                    f"Interval tiap 30 menit (:00 & :30 WIB) · Rata-rata akurasi Hybrid ({len(daftar_akurasi)} titik matang pada rentang {rentang}): "
                    f"**{float(np.mean(daftar_akurasi)):.2f}%** · Rumus: `max(0, 1 - |Hybrid - Aktual| / Aktual) × 100%`"
                )
            else:
                st.caption(
                    "Interval tiap 30 menit (:00 & :30 WIB) · Menunggu data aktual untuk menghitung persentase akurasi. "
                    "Rumus: `max(0, 1 - |Hybrid - Aktual| / Aktual) × 100%`"
                )
            st.dataframe(df_banding, use_container_width=True, height=340)
            st.download_button(
                label="Unduh Tabel Akurasi (CSV)",
                data=df_banding.to_csv(index=True).encode("utf-8"),
                file_name=f"aktual_vs_hybrid_akurasi_30m_{sekarang_lokal():%Y%m%d_%H%M}.csv",
                mime="text/csv",
            )
        else:
            st.info("Menunggu titik prediksi pada kelipatan 30 menit (:00 / :30 WIB).")
    else:
        st.info("Belum ada data prediksi 30 menit dari model Hybrid untuk ditampilkan pada tabel perbandingan.")

    # =================== TABEL DATA RIWAYAT SENSOR ===================
    st.subheader("Tabel Data Riwayat — Seluruh data riwayat")
    df_riw_sensor = data.get("riwayat_sensor")
    if df_riw_sensor is not None and not df_riw_sensor.empty:
        st.dataframe(df_riw_sensor, use_container_width=True, height=380)
        st.download_button(
            label="Unduh Data Ini (CSV)",
            data=df_riw_sensor.to_csv(index=False).encode("utf-8"),
            file_name=f"data_riwayat_sensor_{sekarang_lokal():%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )
    else:
        st.info("Belum ada data riwayat sensor.")

    # =================== 4. PANEL PERFORMA LIVE ===================
    st.subheader("Performa Live (Evaluasi Jujur 30 Menit: MAE, MSE, RMSE, R²)")
    met6 = hitung_metrik_perbandingan(filter_rentang(df_prak_30, "waktu_target", "6 jam"))
    met24 = hitung_metrik_perbandingan(filter_rentang(df_prak_30, "waktu_target", "24 jam"))
    met_all = hitung_metrik_perbandingan(df_prak_30)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "MAE 6 Jam",
        f"{met6['mae_model']:.4f}" if met6["mae_model"] is not None else "-",
        delta=f"n={met6['n']}",
        delta_color="off",
    )
    p2.metric(
        "MSE 6 Jam",
        f"{met6['mse_model']:.6f}" if met6["mse_model"] is not None else "-",
    )
    p3.metric(
        "RMSE 6 Jam",
        f"{met6['rmse_model']:.4f}" if met6["rmse_model"] is not None else "-",
    )
    p4.metric(
        "R² 6 Jam",
        f"{met6['r2_model']:.4f}" if met6["r2_model"] is not None else "-",
    )

    q1, q2, q3, q4 = st.columns(4)
    q1.metric(
        "MAE 24 Jam",
        f"{met24['mae_model']:.4f}" if met24["mae_model"] is not None else "-",
        delta=f"n={met24['n']}",
        delta_color="off",
    )
    q2.metric(
        "MSE 24 Jam",
        f"{met24['mse_model']:.6f}" if met24["mse_model"] is not None else "-",
    )
    q3.metric(
        "RMSE 24 Jam",
        f"{met24['rmse_model']:.4f}" if met24["rmse_model"] is not None else "-",
    )
    q4.metric(
        "R² 24 Jam",
        f"{met24['r2_model']:.4f}" if met24["r2_model"] is not None else "-",
    )

    ringkasan_metrik = []
    for label_jendela, m_item in [("6 Jam Terakhir", met6), ("24 Jam Terakhir", met24), ("Seluruh Riwayat", met_all)]:
        ringkasan_metrik.append(
            {
                "Jendela Waktu": label_jendela,
                "Pasangan (n)": m_item["n"],
                "MAE Model (mg/L)": f"{m_item['mae_model']:.4f}" if m_item["mae_model"] is not None else "-",
                "MSE Model": f"{m_item['mse_model']:.6f}" if m_item["mse_model"] is not None else "-",
                "RMSE Model (mg/L)": f"{m_item['rmse_model']:.4f}" if m_item["rmse_model"] is not None else "-",
                "R²": f"{m_item['r2_model']:.4f}" if m_item["r2_model"] is not None else "-",
            }
        )
    st.dataframe(pd.DataFrame(ringkasan_metrik), use_container_width=True, hide_index=True)

    if not df_prak_30.empty and {"galat_model", "waktu_target"}.issubset(df_prak_30.columns):
        galat_df = filter_rentang(df_prak_30.dropna(subset=["galat_model"]), "waktu_target", rentang)
    else:
        galat_df = pd.DataFrame()
    if not galat_df.empty:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Scatter(
                x=galat_df["waktu_target"],
                y=galat_df["galat_model"],
                mode="lines",
                name="Galat Model |Prediksi - Aktual|",
                line=dict(color="#0d9488", width=2),
            )
        )
        fig_err.update_layout(
            height=300,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis_title="Waktu Target (WIB)",
            yaxis_title="Galat Absolut (mg/L)",
            hovermode="x unified",
            template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_err, use_container_width=True)
    else:
        st.info("Belum ada pasangan prakiraan yang matang untuk grafik galat pada rentang ini.")

    # =================== 5. PANEL MODEL ===================
    st.subheader("Informasi & Evaluasi Model")

    if st_train:
        state_tr = st_train.get("state", "-")
        if state_tr == "melatih":
            ep = int(st_train.get("epoch") or 0)
            ep_tot = max(1, int(st_train.get("epoch_total") or 1))
            st.info(
                f"Training sedang berjalan — Tahap: **{st_train.get('tahap', '-')}** | "
                f"Epoch: **{ep}/{ep_tot}** | Alasan: {st_train.get('alasan', '-')}"
            )
            st.progress(min(1.0, ep / ep_tot))
        else:
            pesan_tr = str(st_train.get("pesan", "-") or "-").replace("dari Naif dan ", "").replace("Naif", "batas dasar").replace("naif", "batas dasar")
            st.caption(
                f"Status training terakhir: **{state_tr}** | Pesan: {pesan_tr} | "
                f"Diperbarui: {st_train.get('diperbarui', '-')}"
            )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Model Aktif (`aktif.json`)**")
        if aktif:
            aktif_bersih = dict(aktif)
            if aktif_bersih.get("mode") == "naif":
                aktif_bersih["mode"] = "cadangan"
            elif aktif_bersih.get("mode") == "model":
                aktif_bersih["mode"] = "hybrid"
            st.json(aktif_bersih)
        else:
            st.info("Belum ada `aktif.json`.")

    with col_m2:
        st.markdown("**Rapor Uji Terakhir (`rapor_terakhir.json`)**")
        if rapor:
            r1, r2 = st.columns(2)
            r1.metric("Model Mentah (Uji)", f"{(rapor.get('mae_model_mentah') or 0):.4f}")
            label_hybrid = "Hybrid (Uji)" if "bobot_rata" in rapor or "model_names" in rapor else "Model + Alpha"
            r2.metric(label_hybrid, f"{(rapor.get('mae_model_alpha') or 0):.4f}")
            if rapor.get("model_names"):
                st.write(f"**Model:** `{' + '.join(rapor.get('model_names', []))}`")
            if isinstance(rapor.get("bobot_rata"), dict):
                bobot_str = ", ".join(f"{k}: {v:.2f}" for k, v in rapor["bobot_rata"].items())
                st.write(f"**Bobot Rata-Rata:** {bobot_str}")
            mode_rapor = "hybrid" if rapor.get("mode") == "model" else ("cadangan" if rapor.get("mode") == "naif" else rapor.get("mode", "-"))
            alasan_rapor = str(rapor.get("alasan_keputusan", "-") or "-")
            alasan_rapor = alasan_rapor.replace("dari Naif dan ", "").replace("Naif", "batas dasar").replace("naif", "batas dasar")
            st.write(f"**Keputusan:** `{rapor.get('keputusan', '-')}` (mode: `{mode_rapor}`)")
            st.write(f"**Alasan:** {alasan_rapor}")
            rapor_bersih = {
                k: v for k, v in rapor.items()
                if k not in ("mae_naif", "perbaikan_vs_naif_persen")
            }
            if isinstance(rapor_bersih.get("alasan_keputusan"), str):
                rapor_bersih["alasan_keputusan"] = alasan_rapor
            if rapor_bersih.get("mode") == "naif":
                rapor_bersih["mode"] = "cadangan"
            with st.expander("Lihat JSON Rapor Lengkap"):
                st.json(rapor_bersih)
        else:
            st.info("Belum ada `rapor_terakhir.json`.")

    riw_tr = data.get("riwayat_training")
    if riw_tr is not None and not riw_tr.empty:
        st.markdown("**Riwayat Training (`riwayat_training.csv`)**")
        riw_tampil = riw_tr.iloc[::-1].reset_index(drop=True).drop(
            columns=["mae_naif", "perbaikan_vs_naif_persen"], errors="ignore"
        )
        if "alasan_keputusan" in riw_tampil.columns:
            riw_tampil["alasan_keputusan"] = (
                riw_tampil["alasan_keputusan"]
                .astype(str)
                .str.replace("dari Naif dan ", "", regex=False)
                .str.replace("Naif", "batas dasar", regex=False)
                .str.replace("naif", "batas dasar", regex=False)
            )
        st.dataframe(riw_tampil, use_container_width=True)

    rap_eval = data.get("rapor_evaluasi")
    if rap_eval is not None and not rap_eval.empty:
        st.markdown("**Rapor Evaluasi Bergulir (`rapor_evaluasi.csv`)**")
        rap_tampil = (
            rap_eval[~rap_eval["model"].astype(str).str.contains("naif", case=False, na=False)]
            if "model" in rap_eval.columns
            else rap_eval
        )
        st.dataframe(rap_tampil, use_container_width=True)

    # =================== 5B. HASIL PREDIKSI PADA DATA UJI (UNTUK SKRIPSI & UNDUH) ===================
    st.subheader("Hasil Prediksi pada Data Uji (30 Menit ke Depan & Perbandingan Baseline)")
    df_metrik_uji = data.get("tabel_metrik_uji") if isinstance(data.get("tabel_metrik_uji"), pd.DataFrame) else pd.DataFrame()
    df_hor_uji = data.get("tabel_horizon_uji") if isinstance(data.get("tabel_horizon_uji"), pd.DataFrame) else pd.DataFrame()
    df_seri_uji = data.get("hasil_uji_prediksi") if isinstance(data.get("hasil_uji_prediksi"), pd.DataFrame) else pd.DataFrame()

    # Fallback bila rapor_terakhir berasal dari versi training lama (hanya punya mae_naif, mae_mentah_per_model, mae_model_alpha)
    if df_metrik_uji.empty and isinstance(rapor, dict) and rapor.get("mae_naif") is not None:
        mae_n_fb = float(rapor["mae_naif"])
        baris_fb = [{"Model": "Baseline Naif", "MAE (mg/L)": round(mae_n_fb, 6), "Perbaikan vs Naif (%)": 0.0}]
        if isinstance(rapor.get("mae_mentah_per_model"), dict):
            for k_m, v_m in rapor["mae_mentah_per_model"].items():
                v_f = float(v_m)
                baris_fb.append({
                    "Model": k_m,
                    "MAE (mg/L)": round(v_f, 6),
                    "Perbaikan vs Naif (%)": round((1.0 - v_f / mae_n_fb) * 100.0, 2) if mae_n_fb > 0 else None,
                })
        if rapor.get("mae_model_mentah") is not None:
            v_rm = float(rapor["mae_model_mentah"])
            baris_fb.append({
                "Model": "Rata-rata Mentah",
                "MAE (mg/L)": round(v_rm, 6),
                "Perbaikan vs Naif (%)": round((1.0 - v_rm / mae_n_fb) * 100.0, 2) if mae_n_fb > 0 else None,
            })
        if rapor.get("mae_model_alpha") is not None:
            v_hy = float(rapor["mae_model_alpha"])
            baris_fb.append({
                "Model": "Hybrid",
                "MAE (mg/L)": round(v_hy, 6),
                "Perbaikan vs Naif (%)": round((1.0 - v_hy / mae_n_fb) * 100.0, 2) if mae_n_fb > 0 else None,
            })
        df_metrik_uji = pd.DataFrame(baris_fb)

    if not df_seri_uji.empty and {"waktu_target_30m", "aktual_mgl"}.issubset(df_seri_uji.columns):
        df_seri_plot = df_seri_uji.copy()
        df_seri_plot["_ts"] = pd.to_datetime(df_seri_plot["waktu_target_30m"], errors="coerce")
        fig_uji = go.Figure()
        fig_uji.add_trace(go.Scatter(x=df_seri_plot["_ts"], y=df_seri_plot["aktual_mgl"], mode="lines", name="Aktual (mg/L)", line=dict(color="#60a5fa", width=2.4)))
        if "hybrid_mgl" in df_seri_plot:
            fig_uji.add_trace(go.Scatter(x=df_seri_plot["_ts"], y=df_seri_plot["hybrid_mgl"], mode="lines", name="Hybrid", line=dict(color="#14b8a6", width=2.2)))
        if "FEDformer_mgl" in df_seri_plot:
            fig_uji.add_trace(go.Scatter(x=df_seri_plot["_ts"], y=df_seri_plot["FEDformer_mgl"], mode="lines", name="FEDformer", line=dict(color="#3b82f6", width=1.4, dash="dash")))
        if "DLinear_mgl" in df_seri_plot:
            fig_uji.add_trace(go.Scatter(x=df_seri_plot["_ts"], y=df_seri_plot["DLinear_mgl"], mode="lines", name="DLinear", line=dict(color="#a855f7", width=1.4, dash="dashdot")))
        if "baseline_naif_mgl" in df_seri_plot:
            fig_uji.add_trace(go.Scatter(x=df_seri_plot["_ts"], y=df_seri_plot["baseline_naif_mgl"], mode="lines", name="Baseline Naif", line=dict(color="#f59e0b", width=1.5, dash="dot")))
        fig_uji.update_layout(
            height=400,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis_title="Waktu Target +30 Menit (WIB)",
            yaxis_title="Kadar NH3 (mg/L)",
            hovermode="x unified",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_uji, use_container_width=True)

        png_uji_bytes = data.get("png_uji") or _render_png_uji_dari_seri(df_seri_uji, df_metrik_uji)
        dl_u1, dl_u2 = st.columns(2)
        if png_uji_bytes:
            dl_u1.download_button(
                label="Unduh Grafik Prediksi vs Aktual Data Uji (PNG)",
                data=png_uji_bytes,
                file_name=f"hasil_uji_prediksi_vs_aktual_{sekarang_lokal():%Y%m%d_%H%M}.png",
                mime="image/png",
                use_container_width=True,
            )
        dl_u2.download_button(
            label="Unduh Data Prediksi Uji +30m (CSV)",
            data=df_seri_uji.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_uji_prediksi_{sekarang_lokal():%Y%m%d_%H%M}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info(
            "Grafik deret waktu Data Uji akan tampil di sini setelah Anda menjalankan `latih_terus.py` terbaru "
            "(menghasilkan `artifacts/hasil_uji_prediksi_vs_aktual.png` dan menyinkronkannya ke `rapor_terakhir.json`)."
        )

    if not df_metrik_uji.empty:
        st.markdown("**Tabel Metrik & Perbandingan Baseline pada Data Uji (Satuan Asli mg/L)**")
        st.dataframe(df_metrik_uji, use_container_width=True, hide_index=True)

        fig_base = go.Figure()
        fig_base.add_trace(go.Bar(name="MAE (mg/L)", x=df_metrik_uji["Model"], y=df_metrik_uji["MAE (mg/L)"], marker_color="#14b8a6"))
        if "RMSE (mg/L)" in df_metrik_uji.columns and df_metrik_uji["RMSE (mg/L)"].notna().any():
            fig_base.add_trace(go.Bar(name="RMSE (mg/L)", x=df_metrik_uji["Model"], y=df_metrik_uji["RMSE (mg/L)"], marker_color="#3b82f6"))
        fig_base.update_layout(
            barmode="group",
            height=340,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            yaxis_title="Galat dalam Satuan Asli (mg/L)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_base, use_container_width=True)

        png_base_bytes = data.get("png_baseline") or _render_png_baseline_dari_df(df_metrik_uji, df_hor_uji)
        dl_b1, dl_b2 = st.columns(2)
        if png_base_bytes:
            dl_b1.download_button(
                label="Unduh Grafik Perbandingan Baseline (PNG)",
                data=png_base_bytes,
                file_name=f"perbandingan_baseline_uji_{sekarang_lokal():%Y%m%d_%H%M}.png",
                mime="image/png",
                use_container_width=True,
            )
        dl_b2.download_button(
            label="Unduh Tabel Metrik Uji (CSV)",
            data=df_metrik_uji.to_csv(index=False).encode("utf-8"),
            file_name=f"tabel_metrik_uji_{sekarang_lokal():%Y%m%d_%H%M}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if data.get("png_loss") or data.get("png_loss_fed"):
        st.markdown("**Kurva Loss Latih & Validasi**")
        kl1, kl2 = st.columns(2)
        if data.get("png_loss"):
            kl1.image(data["png_loss"], caption="Kurva Loss Gabungan (FEDformer & DLinear)", use_container_width=True)
            kl1.download_button(
                label="Unduh Kurva Loss Gabungan (PNG)",
                data=data["png_loss"],
                file_name="kurva_loss.png",
                mime="image/png",
                use_container_width=True,
            )
        if data.get("png_loss_fed"):
            kl2.image(data["png_loss_fed"], caption="Kurva Loss FEDformer", use_container_width=True)
            kl2.download_button(
                label="Unduh Kurva Loss FEDformer (PNG)",
                data=data["png_loss_fed"],
                file_name="kurva_loss_fedformer.png",
                mime="image/png",
                use_container_width=True,
            )

    # =================== 6. KONTROL & UNDUH RIWAYAT ===================
    st.subheader("Kontrol Sistem & Data")

    tg_tok, tg_cid = _ambil_kredensial_telegram()
    with st.expander("Notifikasi Bot Telegram", expanded=False):
        if tg_tok and tg_cid and config.TELEGRAM_AKTIF:
            st.success(
                f"Bot Telegram **terhubung** (pengiriman otomatis berjalan di `predict_loop.py` saat NH3 aktual atau "
                f"prakiraan +30 menit melewati batas Waspada/Bahaya dengan jeda {config.TELEGRAM_JEDA_MENIT:.0f} menit)."
            )
            tg1, tg2 = st.columns(2)
            if tg1.button("Kirim Tes Notifikasi Telegram", use_container_width=True):
                ok_tg, ket_tg = config.kirim_telegram(
                    f"✅ <b>Tes Notifikasi Dashboard Pemantau Amonia</b>\n"
                    f"Dikirim pada {sekarang_lokal():%Y-%m-%d %H:%M:%S} WIB.",
                    bot_token=tg_tok,
                    chat_id=tg_cid,
                )
                if ok_tg:
                    st.success(ket_tg)
                else:
                    st.error(ket_tg)
            if tg2.button("Kirim Status Kolam Saat Ini ke Telegram", use_container_width=True):
                nh3_str = f"{nh3_terakhir:.4f} mg/L" if nh3_terakhir is not None else "-"
                w_str = f"{waktu_terakhir:%Y-%m-%d %H:%M} WIB" if waktu_terakhir is not None else "-"
                p30_str = "-"
                if not df_terbaru_30.empty:
                    p30_val = float(df_terbaru_30["prediksi"].iloc[-1])
                    p30_str = f"{p30_val:.4f} mg/L"
                ok_tg, ket_tg = config.kirim_telegram(
                    f"🐟 <b>Laporan Status Kolam Nila ({zona_label})</b>\n"
                    f"Waktu data: {w_str}\n"
                    f"• NH3 Aktual: <b>{nh3_str}</b>\n"
                    f"• Prakiraan +30 mnt: <b>{p30_str}</b>\n"
                    f"• Status Sistem: {status_sys}",
                    bot_token=tg_tok,
                    chat_id=tg_cid,
                )
                if ok_tg:
                    st.success(ket_tg)
                else:
                    st.error(ket_tg)
        else:
            st.info(
                "Bot Telegram belum dikonfigurasi. Isi `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID` di `.env` "
                "(atau bagian `[telegram]` di Secrets Streamlit Cloud) untuk mengaktifkan peringatan otomatis ke Telegram."
            )

    if mode_sumber == "cloud":
        st.info(
            "Anda sedang membuka dasbor versi **Online (Streamlit Cloud)**. Kontrol penulisan berkas "
            "(`data_amonia.csv`, `picu_latih.flag`, `ganti_air.txt`) hanya aktif saat dasbor dijalankan "
            "secara lokal di komputer Windows."
        )
    else:
        ctrl_a, ctrl_b = st.columns(2)
        with ctrl_a:
            st.markdown("**Pemicu Training**")
            if st.button("Latih ulang sekarang", use_container_width=True):
                os.makedirs(config.ARTIFACT_DIR, exist_ok=True)
                with open(os.path.join(config.ARTIFACT_DIR, "picu_latih.flag"), "w", encoding="utf-8") as f:
                    f.write("")
                st.success("Flag `picu_latih.flag` kosong ditulis. Proses training akan memproses pada siklus cek berikutnya.")

            if st.button("Latih paksa", type="secondary", use_container_width=True):
                os.makedirs(config.ARTIFACT_DIR, exist_ok=True)
                with open(os.path.join(config.ARTIFACT_DIR, "picu_latih.flag"), "w", encoding="utf-8") as f:
                    f.write("paksa")
                st.warning("Flag `picu_latih.flag` berisi `paksa` ditulis.")
            st.caption("Tombol Latih paksa dipakai setelah ganti air atau kalibrasi sensor agar model lama diabaikan.")

            st.markdown("**Catat Ganti Air (`ganti_air.txt`)**")
            ga_file = os.path.join(config.ARTIFACT_DIR, "ganti_air.txt")
            daftar_ga = []
            if os.path.exists(ga_file):
                with open(ga_file, encoding="utf-8") as f:
                    daftar_ga = [b.strip() for b in f if b.strip() and not b.startswith("#")]

            waktu_ga_input = st.text_input(
                "Catat ganti air pada waktu X (YYYY-MM-DD HH:MM)",
                value=sekarang_lokal().strftime("%Y-%m-%d %H:%M"),
            )
            if st.button("Simpan Waktu Ganti Air"):
                try:
                    ts_ga = pd.Timestamp(waktu_ga_input.strip())
                    baris_ga = ts_ga.strftime("%Y-%m-%d %H:%M")
                    os.makedirs(config.ARTIFACT_DIR, exist_ok=True)
                    with open(ga_file, "a", encoding="utf-8") as f:
                        f.write(baris_ga + "\n")
                    st.success(f"Tercatat: {baris_ga} ke `ganti_air.txt`.")
                    daftar_ga.append(baris_ga)
                except (ValueError, TypeError):
                    st.error("Format waktu tidak valid. Gunakan format seperti `2026-12-03 08:00`.")

            st.caption(
                f"Fitur jam sejak ganti air baru dipakai model setelah ada minimal {config.MIN_EVENT_GANTI_AIR} kejadian "
                f"(saat ini tercatat: {len(daftar_ga)} kejadian)."
            )

        with ctrl_b:
            st.markdown("**Unggah CSV Dataset (`data_amonia.csv`)**")
            berkas_csv = st.file_uploader("Pilih berkas CSV", type=["csv"])
            if berkas_csv is not None:
                try:
                    df_up = pd.read_csv(berkas_csv).rename(
                        columns={"Waktu": "waktu", "NH3 (mg/L)": "nh3_mgl", "Suhu (°C)": "suhu", "pH": "ph", "Catatan": "catatan"}
                    )
                    kol_wajib = {"waktu", "nh3_mgl"}
                    if not kol_wajib.issubset(df_up.columns):
                        st.error(f"CSV tidak valid. Wajib memiliki kolom `waktu` (atau `Waktu`) dan `nh3_mgl` (atau `NH3 (mg/L)`). Kolom ada: {list(df_up.columns)}")
                    else:
                        st.success(f"CSV valid: {len(df_up)} baris, kolom: {', '.join(df_up.columns)}")
                        st.dataframe(df_up.head(5), use_container_width=True)
                        konfirmasi = st.checkbox(
                            f"Konfirmasi timpa `{config.CSV_PATH}` (file lama akan dicadangkan terlebih dahulu)",
                            key="konfirmasi_timpa_csv",
                        )
                        if st.button("Simpan Dataset CSV", disabled=not konfirmasi):
                            if os.path.exists(config.CSV_PATH):
                                os.makedirs(config.BACKUP_DIR, exist_ok=True)
                                cap_waktu = datetime.now().strftime("%Y%m%d_%H%M%S")
                                bak_path = os.path.join(config.BACKUP_DIR, f"data_amonia_{cap_waktu}.csv")
                                shutil.copy2(config.CSV_PATH, bak_path)
                                st.info(f"Cadangan file lama disimpan di `{bak_path}`.")
                            parent_csv = os.path.dirname(config.CSV_PATH)
                            if parent_csv:
                                os.makedirs(parent_csv, exist_ok=True)
                            df_up.to_csv(config.CSV_PATH, index=False)
                            st.success(f"Berhasil menyimpan `{config.CSV_PATH}` ({len(df_up)} baris).")
                except Exception as e:
                    st.error(f"Gagal membaca CSV: {e}")

    st.subheader("Riwayat Prakiraan (30 Menit)")
    if not df_prak_30.empty:
        tampil_prak = (
            df_prak_30.drop(columns=["naif", "galat_naif"], errors="ignore")
            .sort_values("waktu_target", ascending=False)
            .reset_index(drop=True)
        )
        if "mode" in tampil_prak.columns:
            tampil_prak["mode"] = tampil_prak["mode"].replace({"model": "hybrid", "naif": "cadangan"})
        st.dataframe(tampil_prak.head(300), use_container_width=True)
        csv_bytes = tampil_prak.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Unduh Riwayat Prakiraan (CSV)",
            data=csv_bytes,
            file_name=f"riwayat_prakiraan_{sekarang_lokal():%Y%m%d_%H%M}.csv",
            mime="text/csv",
        )
    else:
        st.info("Belum ada riwayat prakiraan di basis data.")


if __name__ == "__main__":
    main()
