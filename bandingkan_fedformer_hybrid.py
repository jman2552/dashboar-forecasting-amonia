"""
bandingkan_fedformer_hybrid.py - Skrip TERPISAH (di luar latih_terus.py) untuk membuat
perbandingan FEDformer (tunggal) vs Hybrid (FEDformer + DLinear + Naif) dalam satu kali jalan.

Aman dijalankan kapan saja tanpa mengubah folder artifacts/, aktif.json, atau mengganggu predict_loop.py.
Semua hasil (grafik PNG & tabel CSV) disimpan di folder terpisah: hasil_perbandingan/

Cara pakai (di folder Time-Series-Library, conda env fedformer):
  python bandingkan_fedformer_hybrid.py
  python bandingkan_fedformer_hybrid.py --cepat        # 1 seed saja agar lebih cepat selesai
  python bandingkan_fedformer_hybrid.py --out-dir out  # ubah folder output
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(
        description="Bandingkan FEDformer tunggal vs Hybrid (FEDformer + DLinear) dan buat grafiknya."
    )
    parser.add_argument(
        "--out-dir",
        default="hasil_perbandingan",
        help="Folder output khusus grafik dan tabel perbandingan (bawaan: hasil_perbandingan)",
    )
    parser.add_argument(
        "--cepat",
        action="store_true",
        help="Pakai 1 seed dan LR bawaan agar proses uji coba jauh lebih cepat",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Opsional: pakai path CSV tertentu (jika kosong, memakai sumber bawaan config/latih_terus)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Arahkan ARTIFACT_DIR ke folder terpisah SEBELUM mengimpor latih_terus
    # agar file produksi di artifacts/ dan predict_loop.py tidak tersentuh sama sekali.
    os.environ["ARTIFACT_DIR"] = out_dir
    os.environ["MODEL_AKTIF"] = "FEDformer,DLinear"
    if args.csv:
        os.environ["CSV_PATH"] = args.csv
        os.environ["SUMBER"] = "csv"

    import latih_terus as lt

    # Matikan penulisan status_training.json & log_training.txt supaya murni di konsol
    lt.status = lambda **kw: None
    lt.log = lambda msg: print(f"[PERBANDINGAN] {msg}", flush=True)

    lt.log(f"Memulai perbandingan FEDformer vs Hybrid (FEDformer + DLinear) | output -> {out_dir}/")

    df = lt.ambil_mentah()
    pakai_ga = len(lt.daftar_ganti_air()) >= lt.MIN_EVENT_GANTI_AIR
    data = lt.siapkan(df, lt.FITUR, pakai_ga)
    X0, kol, v, Xraw, mark = data
    semua = lt.semua_window(v)
    nw = len(semua)
    lt.log(f"Data siap: {len(X0)} titik grid, valid={int(v.sum())} ({v.mean():.1%}), total window={nw}")

    cfg = lt.cfg_untuk(nw)
    n_te = max(int(nw * lt.RASIO_UJI), lt.MIN_UJI)
    n_va = max(int(nw * lt.RASIO_VAL), 10)
    if nw < lt.MIN_WINDOW_TOTAL or nw - n_te - n_va < lt.MIN_TRAIN:
        raise SystemExit(f"Data belum cukup untuk training & uji (window={nw}, minimal={lt.MIN_WINDOW_TOTAL}).")

    panjang = lt.SEQ_LEN + lt.PRED_LEN
    te0 = int(semua[nw - n_te] + lt.SEQ_LEN)
    va0 = int(semua[nw - n_te - n_va] + lt.SEQ_LEN)
    tr = [int(s) for s in semua if s + panjang <= va0][:: lt.STRIDE]
    va = [int(s) for s in semua if s + lt.SEQ_LEN >= va0 and s + panjang <= te0]
    te = [int(s) for s in semua if s + lt.SEQ_LEN >= te0]

    ref = Xraw[:va0][v[:va0]]
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    X = np.nan_to_num((Xraw - mu) / sd).astype(np.float32)

    t_va = np.stack([X[s + lt.SEQ_LEN : s + lt.SEQ_LEN + lt.PRED_LEN, 0] for s in va])
    b_va = X[np.array(va) + lt.SEQ_LEN - 1, 0][:, None]
    t_te = np.stack([X[s + lt.SEQ_LEN : s + lt.SEQ_LEN + lt.PRED_LEN, 0] for s in te])
    b_te = X[np.array(te) + lt.SEQ_LEN - 1, 0][:, None]

    dl_tr = DataLoader(lt.Jendela(X, mark, tr), batch_size=lt.BATCH, shuffle=True, drop_last=True)
    dl_va = DataLoader(lt.Jendela(X, mark, va), batch_size=lt.BATCH)
    dl_te = DataLoader(lt.Jendela(X, mark, te), batch_size=lt.BATCH)

    names = ["FEDformer", "DLinear"]
    kelas = lt.impor_model(names)
    seeds = [lt.SEEDS[0]] if args.cepat else list(lt.SEEDS)
    pilih_lr = False if args.cepat else lt.PILIH_LR
    n_fitur = len(kol)

    lt.log(f"Split window latih/val/uji = {len(tr)}/{len(va)}/{len(te)} | seeds={seeds} | tier={cfg['tier']}")

    models = {n: [] for n in names}
    lr_pakai = {}
    for nama in names:
        Model = kelas[nama]
        pilihan = lt.LR_PILIHAN.get(nama, [lt.LR_BAWAAN[nama]]) if pilih_lr else [lt.LR_BAWAAN[nama]]
        if len(pilihan) > 1:
            percobaan = []
            for lr in pilihan:
                m, lv, _ = lt.latih(Model, nama, seeds[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr, tag=f"{nama} lr={lr:g}")
                percobaan.append((lv, lr, m))
            _, lr0, m0 = min(percobaan, key=lambda z: z[0])
            del percobaan
        else:
            lr0 = pilihan[0]
            m0, _, _ = lt.latih(Model, nama, seeds[0], dl_tr, dl_va, t_va, n_fitur, cfg, lr0, tag=f"{nama} seed{seeds[0]}")
        lr_pakai[nama] = lr0
        models[nama].append(m0)
        for seed in seeds[1:]:
            m, _, _ = lt.latih(Model, nama, seed, dl_tr, dl_va, t_va, n_fitur, cfg, lr0, tag=f"{nama} seed{seed}")
            models[nama].append(m)

    pred_fed_seeds = []
    pred_dlin_seeds = []
    pred_hyb_seeds = []
    bobot_list = []

    for si in range(len(seeds)):
        p_va_fed = lt.prediksi(models["FEDformer"][si], dl_va)
        p_va_dlin = lt.prediksi(models["DLinear"][si], dl_va)
        w = lt.pilih_bobot([p_va_fed, p_va_dlin], t_va, b_va, mu[0], sd[0])
        bobot_list.append(w)

        p_te_fed = lt.prediksi(models["FEDformer"][si], dl_te)
        p_te_dlin = lt.prediksi(models["DLinear"][si], dl_te)
        p_te_hyb = b_te + w[0] * (p_te_fed - b_te) + w[1] * (p_te_dlin - b_te)

        pred_fed_seeds.append(lt.ke_mgl(p_te_fed, mu[0], sd[0]))
        pred_dlin_seeds.append(lt.ke_mgl(p_te_dlin, mu[0], sd[0]))
        pred_hyb_seeds.append(lt.ke_mgl(p_te_hyb, mu[0], sd[0]))

    p_fed = np.mean(pred_fed_seeds, axis=0)
    p_dlin = np.mean(pred_dlin_seeds, axis=0)
    p_hyb = np.mean(pred_hyb_seeds, axis=0)
    t_mgl = np.expm1(t_te * sd[0] + mu[0])

    w_rata = np.mean(bobot_list, axis=0)
    lt.log(f"Bobot Hybrid rata-rata: FEDformer={w_rata[0]:.2f}, DLinear={w_rata[1]:.2f}, Naif={max(0.0, 1.0 - w_rata.sum()):.2f}")

    # Hitung metrik lengkap dalam satuan asli mg/L
    baris_metrik = []
    for label, arr in [
        ("FEDformer", p_fed),
        ("DLinear", p_dlin),
        ("Hybrid (FEDformer + DLinear)", p_hyb),
    ]:
        m_all = lt._hitung_metrik_lengkap(arr, t_mgl)
        m_30 = lt._hitung_metrik_lengkap(arr[:, -1], t_mgl[:, -1])
        baris_metrik.append({
            "Model": label,
            "MAE (mg/L)": round(m_all["mae"], 6),
            "MSE": round(m_all["mse"], 8),
            "RMSE (mg/L)": round(m_all["rmse"], 6),
            "MAPE (%)": round(m_all["mape"], 2) if m_all["mape"] is not None else None,
            "R2": round(m_all["r2"], 4) if m_all["r2"] is not None else None,
            "MAE +30m (mg/L)": round(m_30["mae"], 6),
            "RMSE +30m (mg/L)": round(m_30["rmse"], 6),
            "R2 +30m": round(m_30["r2"], 4) if m_30["r2"] is not None else None,
        })
    df_metrik = pd.DataFrame(baris_metrik)
    path_metrik = os.path.join(out_dir, "tabel_perbandingan_metrik.csv")
    df_metrik.to_csv(path_metrik, index=False)

    print("\n" + "=" * 76)
    print("HASIL PERBANDINGAN PADA DATA UJI (SATUAN ASLI mg/L)")
    print("=" * 76)
    print(df_metrik.to_string(index=False))

    # Simpan data seri waktu +30 menit ke CSV
    ix = data.X0.index
    w_target = [str(ix[s + lt.SEQ_LEN + lt.PRED_LEN - 1]) for s in te]
    df_seri = pd.DataFrame({
        "waktu_target_30m": w_target,
        "aktual_mgl": np.round(t_mgl[:, -1], 6),
        "fedformer_mgl": np.round(p_fed[:, -1], 6),
        "dlinear_mgl": np.round(p_dlin[:, -1], 6),
        "hybrid_mgl": np.round(p_hyb[:, -1], 6),
        "galat_fedformer_mgl": np.round(np.abs(p_fed[:, -1] - t_mgl[:, -1]), 6),
        "galat_hybrid_mgl": np.round(np.abs(p_hyb[:, -1] - t_mgl[:, -1]), 6),
    })
    path_seri = os.path.join(out_dir, "data_prediksi_uji_30m.csv")
    df_seri.to_csv(path_seri, index=False)

    # Hitung MAE per horizon (+5 s/d +30 menit)
    horizon_menit = [5 * (i + 1) for i in range(lt.PRED_LEN)]
    mae_h_fed = [float(np.mean(np.abs(p_fed[:, i] - t_mgl[:, i]))) for i in range(lt.PRED_LEN)]
    mae_h_hyb = [float(np.mean(np.abs(p_hyb[:, i] - t_mgl[:, i]))) for i in range(lt.PRED_LEN)]

    # Buat grafik perbandingan lengkap FEDformer vs Hybrid (FEDformer + DLinear)
    ts_target = pd.to_datetime(df_seri["waktu_target_30m"])
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], hspace=0.35, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(ts_target, df_seri["aktual_mgl"], color="#0f172a", linewidth=2.2, label="Aktual (mg/L)")
    ax1.plot(
        ts_target,
        df_seri["fedformer_mgl"],
        color="#2563eb",
        linewidth=1.8,
        linestyle="--",
        label=f"FEDformer (MAE +30m = {baris_metrik[0]['MAE +30m (mg/L)']:.4f} mg/L)",
    )
    ax1.plot(
        ts_target,
        df_seri["hybrid_mgl"],
        color="#0d9488",
        linewidth=2.1,
        label=f"Hybrid FEDformer + DLinear (MAE +30m = {baris_metrik[2]['MAE +30m (mg/L)']:.4f} mg/L)",
    )
    ax1.set_title(
        f"Perbandingan Prediksi +30 Menit: FEDformer vs Hybrid FEDformer + DLinear (n={len(te)} window uji)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Kadar NH3 (mg/L)")
    ax1.set_xlabel("Waktu Target (WIB)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=9)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m %H:%M"))

    ax2 = fig.add_subplot(gs[1, 0])
    lbl_bar = ["FEDformer", "Hybrid\n(FEDformer + DLinear)"]
    mae_bar = [baris_metrik[0]["MAE (mg/L)"], baris_metrik[2]["MAE (mg/L)"]]
    rmse_bar = [baris_metrik[0]["RMSE (mg/L)"], baris_metrik[2]["RMSE (mg/L)"]]
    x_pos = np.arange(len(lbl_bar))
    lebar = 0.30
    b1 = ax2.bar(x_pos - lebar / 2, mae_bar, width=lebar, color="#0d9488", label="MAE (mg/L)")
    b2 = ax2.bar(x_pos + lebar / 2, rmse_bar, width=lebar, color="#2563eb", label="RMSE (mg/L)")
    for b in list(b1) + list(b2):
        val = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, val, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(lbl_bar, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Galat (mg/L)")
    ax2.set_title("Perbandingan MAE & RMSE Data Uji", fontsize=10, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(horizon_menit, mae_h_fed, marker="^", linestyle="--", linewidth=1.8, color="#2563eb", label="FEDformer")
    ax3.plot(horizon_menit, mae_h_hyb, marker="D", linestyle="-", linewidth=2.0, color="#0d9488", label="Hybrid (FEDformer + DLinear)")
    ax3.set_xticks(horizon_menit)
    ax3.set_xlabel("Horizon Prediksi (Menit ke Depan)")
    ax3.set_ylabel("MAE (mg/L)")
    ax3.set_title("MAE per Horizon (+5 s/d +30 Menit)", fontsize=10, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5)
    ax3.legend(fontsize=8.5)

    path_png = os.path.join(out_dir, "grafik_fedformer_vs_hybrid.png")
    fig.savefig(path_png, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSelesai! File tersimpan di folder '{out_dir}':")
    print(f"  - Grafik perbandingan : {path_png}")
    print(f"  - Tabel metrik (CSV)  : {path_metrik}")
    print(f"  - Data seri uji (CSV) : {path_seri}")


if __name__ == "__main__":
    main()
