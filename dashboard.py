"""
dashboard.py - Dasbor Streamlit pemantau & prakiraan amonia (NH3) kolam mini ikan nila.

Aturan desain:
  - Tidak mengimpor torch dan tidak melatih model di dalam proses dashboard.
  - Mode lokal membaca dari SQLite (`riwayat.db`) dan folder `artifacts/`.
  - Mode online (Streamlit Cloud) membaca data aktual dari Firebase RTDB (`/sensor`)
    dan hasil prakiraan + status artefak dari Firebase RTDB (`/prediksi_live`) bila lokal tidak tersedia.
  - Auto-refresh setiap 1 menit, berbahasa Indonesia, dan nyaman dibuka di HP.
"""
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

    return dict(
        sumber="lokal",
        aktual=df_aktual,
        riwayat_sensor=riwayat_lokal,
        prakiraan=df_prak,
        prakiraan_terbaru=df_terbaru,
        status_loop=status_loop,
        aktif=aktif,
        meta_aktif=meta_aktif,
        rapor=_baca_json(os.path.join(art_dir, "rapor_terakhir.json")),
        status_training=_baca_json(os.path.join(art_dir, "status_training.json")),
        riwayat_training=_baca_csv_aman(os.path.join(art_dir, "riwayat_training.csv")),
        rapor_evaluasi=_baca_csv_aman(os.path.join(art_dir, "rapor_evaluasi.csv")),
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
    """Hitung MAE, MSE, RMSE (model & Naif) serta % perbaikan untuk pasangan matang."""
    kosong: Dict[str, Any] = dict(
        mae_model=None,
        mse_model=None,
        rmse_model=None,
        mae_naif=None,
        mse_naif=None,
        rmse_naif=None,
        perbaikan_mae=None,
        perbaikan_rmse=None,
        n=0,
    )
    if df_slice.empty or not {"aktual", "prediksi", "naif"}.issubset(df_slice.columns):
        return kosong
    valid = df_slice.dropna(subset=["aktual", "prediksi", "naif"])
    if valid.empty:
        return kosong

    err_m = (valid["prediksi"] - valid["aktual"]).astype(float)
    err_n = (valid["naif"] - valid["aktual"]).astype(float)

    mae_m = float(np.abs(err_m).mean())
    mse_m = float(np.mean(err_m ** 2))
    rmse_m = float(np.sqrt(mse_m))

    mae_n = float(np.abs(err_n).mean())
    mse_n = float(np.mean(err_n ** 2))
    rmse_n = float(np.sqrt(mse_n))

    perbaikan_mae = ((1.0 - mae_m / mae_n) * 100.0) if mae_n > 0 else 0.0
    perbaikan_rmse = ((1.0 - rmse_m / rmse_n) * 100.0) if rmse_n > 0 else 0.0
    return dict(
        mae_model=mae_m,
        mse_model=mse_m,
        rmse_model=rmse_m,
        mae_naif=mae_n,
        mse_naif=mse_n,
        rmse_naif=rmse_n,
        perbaikan_mae=perbaikan_mae,
        perbaikan_rmse=perbaikan_rmse,
        n=len(valid),
    )


def hitung_mae_perbandingan(df_slice: pd.DataFrame) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """Hitung MAE model, MAE Naif, dan % perbaikan untuk pasangan matang."""
    m = hitung_metrik_perbandingan(df_slice)
    return m["mae_model"], m["mae_naif"], m["perbaikan_mae"], int(m["n"])


def buat_grafik_utama(
    df_aktual: pd.DataFrame,
    df_prak_30: pd.DataFrame,
    df_terbaru: pd.DataFrame,
    rentang: str,
) -> go.Figure:
    """Satu grafik Plotly berisi 3 garis (Aktual, Prediksi 30 mnt, Naif) + proyeksi +30 menit."""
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
                name="Prediksi (dibuat 30 mnt sebelum T)",
                line=dict(color="#0d9488", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=prak_f["waktu_target"],
                y=prak_f["naif"],
                mode="lines",
                name="Naif (aktual 30 mnt sebelum T)",
                line=dict(color="#64748b", width=1.8, dash="dot"),
            )
        )
    elif not akt_f.empty and "nh3_mgl" in akt_f.columns:
        # Fallback visualisasi Naif bila tabel prakiraan belum terisi (30 menit = 6 langkah)
        naif_s = akt_f["nh3_mgl"].shift(6)
        fig.add_trace(
            go.Scatter(
                x=akt_f["waktu"],
                y=naif_s,
                mode="lines",
                name="Naif (aktual 30 mnt sebelum T)",
                line=dict(color="#64748b", width=1.8, dash="dot"),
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
    c6.metric("Mode Prediksi", str(mode_aktif).upper())
    c7.metric("Terakhir Model Dilatih", kapan_dilatih_ringkas)

    if mode_aktif == "naif":
        st.info(
            "Mode saat ini adalah **NAIF**: model FEDformer belum mengalahkan metode Naif pada data uji, "
            "sehingga prakiraan saat ini sama dengan nilai pengukuran terakhir."
        )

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

    # =================== 3. GRAFIK UTAMA (AKTUAL VS PREDIKSI 30 MENIT VS NAIF) ===================
    st.subheader("Grafik Utama: Pembanding Aktual vs Prediksi 30 Menit vs Naif")
    rentang = st.radio("Rentang Waktu", ["6 jam", "24 jam", "Semua"], index=1, horizontal=True)

    df_prak_30 = (
        df_prak[df_prak["menit_ke_depan"] == 30].copy()
        if (not df_prak.empty and "menit_ke_depan" in df_prak.columns)
        else pd.DataFrame()
    )

    if df_prak_30.empty:
        st.caption(
            "Garis **Prediksi 30 Menit** pembanding akan muncul otomatis begitu model selesai dilatih dan `predict_loop.py` berjalan memperbarui prakiraan **30 menit ke depan** secara berkala."
        )

    fig_utama = buat_grafik_utama(df_aktual, df_prak_30, df_terbaru, rentang)
    st.plotly_chart(fig_utama, use_container_width=True)

    prak_rentang = filter_rentang(df_prak_30, "waktu_target", rentang)
    met_r = hitung_metrik_perbandingan(prak_rentang)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"MAE Model ({rentang})",
        f"{met_r['mae_model']:.4f} mg/L" if met_r["mae_model"] is not None else "-",
        delta=f"Naif: {met_r['mae_naif']:.4f} | n={met_r['n']}" if met_r["mae_naif"] is not None else f"n={met_r['n']}",
        delta_color="off",
    )
    m2.metric(
        f"MSE Model ({rentang})",
        f"{met_r['mse_model']:.6f}" if met_r["mse_model"] is not None else "-",
        delta=f"Naif: {met_r['mse_naif']:.6f}" if met_r["mse_naif"] is not None else None,
        delta_color="off",
    )
    m3.metric(
        f"RMSE Model ({rentang})",
        f"{met_r['rmse_model']:.4f} mg/L" if met_r["rmse_model"] is not None else "-",
        delta=f"Naif: {met_r['rmse_naif']:.4f}" if met_r["rmse_naif"] is not None else None,
        delta_color="off",
    )
    m4.metric(
        "Perbaikan vs Naif",
        f"{met_r['perbaikan_mae']:+.1f}% MAE" if met_r["perbaikan_mae"] is not None else "-",
        delta=(
            f"{met_r['perbaikan_rmse']:+.1f}% RMSE"
            if met_r["perbaikan_rmse"] is not None
            else None
        ),
        delta_color=(
            "normal"
            if (met_r["perbaikan_mae"] is not None and met_r["perbaikan_mae"] > 0)
            else ("inverse" if met_r["perbaikan_mae"] is not None else "off")
        ),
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
    st.subheader("Performa Live (Evaluasi Jujur 30 Menit: MAE, MSE, RMSE)")
    met6 = hitung_metrik_perbandingan(filter_rentang(df_prak_30, "waktu_target", "6 jam"))
    met24 = hitung_metrik_perbandingan(filter_rentang(df_prak_30, "waktu_target", "24 jam"))
    met_all = hitung_metrik_perbandingan(df_prak_30)

    p1, p2, p3, p4, p5, p6 = st.columns(6)
    p1.metric(
        "MAE 6 Jam",
        f"{met6['mae_model']:.4f}" if met6["mae_model"] is not None else "-",
        delta=f"Naif: {met6['mae_naif']:.4f}" if met6["mae_naif"] is not None else f"n={met6['n']}",
        delta_color="off",
    )
    p2.metric(
        "MSE 6 Jam",
        f"{met6['mse_model']:.6f}" if met6["mse_model"] is not None else "-",
        delta=f"Naif: {met6['mse_naif']:.6f}" if met6["mse_naif"] is not None else None,
        delta_color="off",
    )
    p3.metric(
        "RMSE 6 Jam",
        f"{met6['rmse_model']:.4f}" if met6["rmse_model"] is not None else "-",
        delta=f"Naif: {met6['rmse_naif']:.4f}" if met6["rmse_naif"] is not None else None,
        delta_color="off",
    )
    p4.metric(
        "MAE 24 Jam",
        f"{met24['mae_model']:.4f}" if met24["mae_model"] is not None else "-",
        delta=f"Naif: {met24['mae_naif']:.4f}" if met24["mae_naif"] is not None else f"n={met24['n']}",
        delta_color="off",
    )
    p5.metric(
        "MSE 24 Jam",
        f"{met24['mse_model']:.6f}" if met24["mse_model"] is not None else "-",
        delta=f"Naif: {met24['mse_naif']:.6f}" if met24["mse_naif"] is not None else None,
        delta_color="off",
    )
    p6.metric(
        "RMSE 24 Jam",
        f"{met24['rmse_model']:.4f}" if met24["rmse_model"] is not None else "-",
        delta=f"Naif: {met24['rmse_naif']:.4f}" if met24["rmse_naif"] is not None else None,
        delta_color="off",
    )

    ringkasan_metrik = []
    for label_jendela, m_item in [("6 Jam Terakhir", met6), ("24 Jam Terakhir", met24), ("Seluruh Riwayat", met_all)]:
        ringkasan_metrik.append(
            {
                "Jendela Waktu": label_jendela,
                "Pasangan (n)": m_item["n"],
                "MAE Model (mg/L)": f"{m_item['mae_model']:.4f}" if m_item["mae_model"] is not None else "-",
                "MAE Naif (mg/L)": f"{m_item['mae_naif']:.4f}" if m_item["mae_naif"] is not None else "-",
                "MSE Model": f"{m_item['mse_model']:.6f}" if m_item["mse_model"] is not None else "-",
                "MSE Naif": f"{m_item['mse_naif']:.6f}" if m_item["mse_naif"] is not None else "-",
                "RMSE Model (mg/L)": f"{m_item['rmse_model']:.4f}" if m_item["rmse_model"] is not None else "-",
                "RMSE Naif (mg/L)": f"{m_item['rmse_naif']:.4f}" if m_item["rmse_naif"] is not None else "-",
            }
        )
    st.dataframe(pd.DataFrame(ringkasan_metrik), use_container_width=True, hide_index=True)

    mae6_m, mae6_n = met6["mae_model"], met6["mae_naif"]
    mae24_m, mae24_n = met24["mae_model"], met24["mae_naif"]
    if mae6_m is not None and mae6_n is not None and mae6_m > mae6_n:
        st.warning(
            f"Perhatian: Pada 6 jam terakhir (horizon 30 menit), MAE Model ({mae6_m:.4f} mg/L) "
            f"lebih buruk dari Naif ({mae6_n:.4f} mg/L). Loop prediksi dapat memicu training ulang otomatis."
        )
    if mae24_m is not None and mae24_n is not None and mae24_m > mae24_n:
        st.warning(
            f"Pada 24 jam terakhir (horizon 30 menit), MAE Model ({mae24_m:.4f} mg/L) "
            f"juga masih di bawah performa Naif ({mae24_n:.4f} mg/L)."
        )

    if not df_prak_30.empty and {"galat_model", "galat_naif", "waktu_target"}.issubset(df_prak_30.columns):
        galat_df = filter_rentang(df_prak_30.dropna(subset=["galat_model", "galat_naif"]), "waktu_target", rentang)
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
        fig_err.add_trace(
            go.Scatter(
                x=galat_df["waktu_target"],
                y=galat_df["galat_naif"],
                mode="lines",
                name="Galat Naif |Naif - Aktual|",
                line=dict(color="#64748b", width=1.6, dash="dot"),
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
            st.caption(
                f"Status training terakhir: **{state_tr}** | Pesan: {st_train.get('pesan', '-')} | "
                f"Diperbarui: {st_train.get('diperbarui', '-')}"
            )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("**Model Aktif (`aktif.json`)**")
        if aktif:
            st.json(aktif)
        else:
            st.info("Belum ada `aktif.json`.")

    with col_m2:
        st.markdown("**Rapor Uji Terakhir (`rapor_terakhir.json`)**")
        if rapor:
            r1, r2, r3 = st.columns(3)
            r1.metric("Naif (Uji)", f"{(rapor.get('mae_naif') or 0):.4f}")
            r2.metric("Model Mentah", f"{(rapor.get('mae_model_mentah') or 0):.4f}")
            label_hybrid = "Hybrid" if "bobot_rata" in rapor or "model_names" in rapor else "Model + Alpha"
            r3.metric(label_hybrid, f"{(rapor.get('mae_model_alpha') or 0):.4f}")
            if rapor.get("model_names"):
                st.write(f"**Model:** `{' + '.join(rapor.get('model_names', []))}`")
            if isinstance(rapor.get("bobot_rata"), dict):
                bobot_str = ", ".join(f"{k}: {v:.2f}" for k, v in rapor["bobot_rata"].items())
                st.write(f"**Bobot Rata-Rata:** {bobot_str}")
            st.write(f"**Keputusan:** `{rapor.get('keputusan', '-')}` (mode: `{rapor.get('mode', '-')}`)")
            st.write(f"**Alasan:** {rapor.get('alasan_keputusan', '-')}")
            with st.expander("Lihat JSON Rapor Lengkap"):
                st.json(rapor)
        else:
            st.info("Belum ada `rapor_terakhir.json`.")

    riw_tr = data.get("riwayat_training")
    if riw_tr is not None and not riw_tr.empty:
        st.markdown("**Riwayat Training (`riwayat_training.csv`)**")
        st.dataframe(riw_tr.iloc[::-1].reset_index(drop=True), use_container_width=True)

    rap_eval = data.get("rapor_evaluasi")
    if rap_eval is not None and not rap_eval.empty:
        st.markdown("**Rapor Evaluasi Bergulir (`rapor_evaluasi.csv`)**")
        st.dataframe(rap_eval, use_container_width=True)

    # =================== 6. KONTROL & UNDUH RIWAYAT ===================
    st.subheader("Kontrol Sistem & Data")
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
        tampil_prak = df_prak_30.sort_values("waktu_target", ascending=False).reset_index(drop=True)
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
