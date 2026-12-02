"""
simulasi.py - Pengujian & demo dipercepat di folder `sim/` terpisah.

Menyiapkan folder `sim/` yang terisolasi berisi salinan dataset awal, `sim/artifacts/`, dan `sim/riwayat.db`,
lalu menambahkan 1 baris data setiap beberapa detik seolah-olah data masuk tiap 5 menit.

Contoh pakai dari folder Time-Series-Library:
  python simulasi.py --siapkan
  python simulasi.py --detik 2 --sisa-replay 80
  python simulasi.py --terpadu --detik 3 --sisa-replay 80
Atau dari dalam folder sim/:
  python ../simulasi.py --terpadu
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import pandas as pd


def tentukan_path(sumber_csv_arg: str = None):
    cwd = os.path.abspath(os.getcwd())
    if os.path.basename(cwd).lower() == "sim":
        sim_dir = cwd
        root_dir = os.path.abspath(os.path.join(cwd, ".."))
    else:
        root_dir = cwd
        sim_dir = os.path.join(root_dir, "sim")

    if sumber_csv_arg:
        sumber_csv = os.path.abspath(sumber_csv_arg)
    elif os.path.exists(os.path.join(root_dir, "data_amonia.csv")):
        sumber_csv = os.path.join(root_dir, "data_amonia.csv")
    elif os.path.exists(os.path.join(root_dir, "data_valid_semua.csv")):
        sumber_csv = os.path.join(root_dir, "data_valid_semua.csv")
    else:
        sumber_csv = os.path.join(root_dir, "data_amonia.csv")
    return root_dir, sim_dir, sumber_csv


def buat_env_sim(root_dir: str, sim_dir: str) -> dict:
    env = os.environ.copy()
    env["TSLIB_PATH"] = root_dir
    env["CSV_PATH"] = os.path.join(sim_dir, "data_amonia.csv")
    env["ARTIFACT_DIR"] = os.path.join(sim_dir, "artifacts")
    env["DB_PATH"] = os.path.join(sim_dir, "riwayat.db")
    env["PREDIKSI_CSV_PATH"] = os.path.join(sim_dir, "prediksi_30menit.csv")
    env["BACKUP_DIR"] = os.path.join(sim_dir, "backups")
    env["SUMBER"] = "csv"
    env["SYNC_PREDIKSI_KE_FIREBASE"] = "0"
    env["PYTHONPATH"] = root_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def siapkan_simulasi(
    root_dir: str,
    sim_dir: str,
    sumber_csv: str,
    sisa_replay: int = 80,
    geser_waktu: bool = False,
    reset: bool = True,
) -> pd.DataFrame:
    if not os.path.exists(sumber_csv):
        raise SystemExit(
            f"Dataset sumber tidak ditemukan di: {sumber_csv}\n"
            "Letakkan data_amonia.csv di folder Time-Series-Library atau tentukan --sumber-csv."
        )

    df = pd.read_csv(sumber_csv).rename(
        columns={"Waktu": "waktu", "NH3 (mg/L)": "nh3_mgl", "Suhu (°C)": "suhu", "pH": "ph", "Catatan": "catatan"}
    )
    if "waktu" not in df.columns or "nh3_mgl" not in df.columns:
        raise SystemExit("Dataset CSV wajib memiliki kolom 'waktu' dan 'nh3_mgl'.")

    df["waktu"] = pd.to_datetime(df["waktu"], errors="coerce")
    df = df.dropna(subset=["waktu"]).sort_values("waktu").reset_index(drop=True)

    if len(df) <= sisa_replay + 400:
        sisa_replay = max(20, min(sisa_replay, len(df) // 5))

    if geser_waktu:
        # Geser sehingga titik awal replay berada sekitar saat ini agar umur data dianggap 'ok'
        idx_pisah = len(df) - sisa_replay
        t_pisah = pd.Timestamp(df.loc[idx_pisah - 1, "waktu"])
        t_target_kini = pd.Timestamp.now(tz="Asia/Jakarta").tz_localize(None).floor("5min")
        delta = t_target_kini - t_pisah
        df["waktu"] = (df["waktu"] + delta).dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        df["waktu"] = df["waktu"].dt.strftime("%Y-%m-%d %H:%M:%S")

    if reset and os.path.exists(sim_dir):
        for sub in ("artifacts", "backups"):
            p = os.path.join(sim_dir, sub)
            if os.path.exists(p):
                shutil.rmtree(p, ignore_errors=True)
        for fn in ("riwayat.db", "riwayat.db-wal", "riwayat.db-shm", "data_amonia.csv", "prediksi_30menit.csv"):
            p = os.path.join(sim_dir, fn)
            if os.path.exists(p):
                os.remove(p)

    os.makedirs(sim_dir, exist_ok=True)
    os.makedirs(os.path.join(sim_dir, "artifacts"), exist_ok=True)

    n_awal = len(df) - sisa_replay
    df_awal = df.iloc[:n_awal]
    df_replay = df.iloc[n_awal:].reset_index(drop=True)

    csv_sim = os.path.join(sim_dir, "data_amonia.csv")
    df_awal.to_csv(csv_sim, index=False)
    df_replay.to_csv(os.path.join(sim_dir, "replay_antrean.csv"), index=False)

    print(
        f"[SIM] Siap di {sim_dir} | data awal: {len(df_awal)} baris | antrean replay: {len(df_replay)} baris"
    )
    return df_replay


def stream_baris(sim_dir: str, df_replay: pd.DataFrame, detik: float) -> None:
    csv_sim = os.path.join(sim_dir, "data_amonia.csv")
    total = len(df_replay)
    if total == 0:
        print("[SIM] Tidak ada baris di antrean replay.")
        return

    print(f"[SIM] Mulai mengirim {total} baris ke {csv_sim} (1 baris tiap {detik} detik)...")
    for i, row in df_replay.iterrows():
        pd.DataFrame([row]).to_csv(csv_sim, mode="a", header=False, index=False)
        print(
            f"[SIM {i + 1}/{total}] +baris waktu={row['waktu']} nh3_mgl={row['nh3_mgl']}",
            flush=True,
        )
        time.sleep(detik)
    print("[SIM] Semua baris replay selesai ditambahkan.")


def jalankan_terpadu(root_dir: str, sim_dir: str, df_replay: pd.DataFrame, detik: float, buka_dashboard: bool) -> None:
    env = buat_env_sim(root_dir, sim_dir)
    py = sys.executable

    latih_py = os.path.join(root_dir, "latih_terus.py")
    pred_py = os.path.join(root_dir, "predict_loop.py")
    dash_py = os.path.join(root_dir, "dashboard.py")

    print("[SIM] Menjalankan latih_terus.py --sekali untuk model awal...")
    subprocess.run([py, latih_py, "--sekali"], cwd=root_dir, env=env, check=False)

    procs = []
    try:
        p_train = subprocess.Popen(
            [py, latih_py, "--terus", "--cek-menit", "0.5"],
            cwd=root_dir,
            env=env,
        )
        procs.append(("latih_terus", p_train))

        p_pred = subprocess.Popen(
            [py, pred_py, "--tanpa-tunggu-awal", "--interval-detik", str(max(1.5, detik))],
            cwd=root_dir,
            env=env,
        )
        procs.append(("predict_loop", p_pred))

        if buka_dashboard:
            p_dash = subprocess.Popen(
                [py, "-m", "streamlit", "run", dash_py, "--server.headless", "true"],
                cwd=root_dir,
                env=env,
            )
            procs.append(("dashboard", p_dash))
            print("[SIM] Dashboard Streamlit berjalan di http://localhost:8501")

        stream_baris(sim_dir, df_replay, detik)
        print("[SIM] Menunggu 5 detik agar loop prediksi memproses baris terakhir...")
        time.sleep(5)
    except KeyboardInterrupt:
        print("\n[SIM] Dihentikan oleh pengguna.")
    finally:
        for nama, p in procs:
            if p.poll() is None:
                print(f"[SIM] Menghentikan {nama}...")
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulasi dipercepat sistem pemantau amonia di folder sim/")
    ap.add_argument("--sumber-csv", default=None, help="path ke data_amonia.csv sumber")
    ap.add_argument("--sisa-replay", type=int, default=80, help="jumlah baris terakhir yang di-stream bertahap")
    ap.add_argument("--detik", type=float, default=3.0, help="jeda antar baris baru (detik)")
    ap.add_argument("--geser-waktu", action="store_true", help="geser timestamp agar ujung data dekat waktu sekarang")
    ap.add_argument("--siapkan", action="store_true", help="hanya siapkan folder sim/ tanpa menjalankan stream")
    ap.add_argument("--terpadu", action="store_true", help="latih awal lalu jalankan latih_terus, predict_loop, dan stream bersama")
    ap.add_argument("--tanpa-dashboard", action="store_true", help="pada mode --terpadu, tidak membuka Streamlit")
    args = ap.parse_args()

    root_dir, sim_dir, sumber_csv = tentukan_path(args.sumber_csv)
    df_replay = siapkan_simulasi(
        root_dir=root_dir,
        sim_dir=sim_dir,
        sumber_csv=sumber_csv,
        sisa_replay=args.sisa_replay,
        geser_waktu=args.geser_waktu,
        reset=True,
    )

    if args.siapkan:
        print("\nUntuk menjalankan manual di terminal terpisah dengan folder sim/:")
        print(f"  set TSLIB_PATH={root_dir}")
        print(f"  set CSV_PATH={os.path.join(sim_dir, 'data_amonia.csv')}")
        print(f"  set ARTIFACT_DIR={os.path.join(sim_dir, 'artifacts')}")
        print(f"  set DB_PATH={os.path.join(sim_dir, 'riwayat.db')}")
        print("  set SUMBER=csv")
        return

    if args.terpadu:
        jalankan_terpadu(root_dir, sim_dir, df_replay, args.detik, not args.tanpa_dashboard)
    else:
        stream_baris(sim_dir, df_replay, args.detik)


if __name__ == "__main__":
    main()
