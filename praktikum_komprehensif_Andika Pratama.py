#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Praktikum 8 — Data Mining Komprehensif (USM)
Alur:
  Tahap 1: Advanced Data Cleaning (eksplorasi -> missing -> drop kolom kosong
           -> duplikat -> label -> tipe data -> outlier -> imputasi -> validasi)
  Tahap 2: K-Means Clustering (Metode Elbow + Silhouette + PCA 2D)
  Tahap 3: Association Rule Mining (Apriori & FP-Growth + perbandingan)
  Tahap 4: Prediksi IPK & Lama Studi (RandomForestRegressor + evaluasi + importance)
  Bonus  : Simulasi prediksi skenario perilaku mahasiswa
  Tahap 5: Kesimpulan & penulisan laporan_kesimpulan.txt
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib

# Backend non-interaktif wajib agar skrip berjalan tanpa GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# Pengaturan umum agar hasil dapat direproduksi dan tampilan konsisten
warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="deep")

HASIL = "hasil"
os.makedirs(HASIL, exist_ok=True)


def simpan(fig, nama):
    """Simpan figure matplotlib ke folder hasil/ lalu tutup untuk hemat memori."""
    path = os.path.join(HASIL, nama)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SIMPAN] {path}")


# ============= TAHAP 1: ADVANCED DATA CLEANING =============
def cleaning(df):
    """
    Membersihkan data kotor secara bertahap dan berurutan:
    1) Eksplorasi awal, 2) Analisis & drop kolom missing >90%,
    3) Hapus duplikat, 4) Standardisasi label kategorikal,
    5) Koreksi tipe data, 6) Deteksi & koreksi outlier absurd,
    7) Imputasi median/modus, 8) Validasi akhir & heatmap korelasi.
    """
    print("\n" + "=" * 65)
    print("TAHAP 1: ADVANCED DATA CLEANING")
    print("=" * 65)
    df = df.copy()

    # 4.1 Eksplorasi awal — memahami struktur dan anomali data mentah
    print("\n[4.1] Eksplorasi Awal")
    print(f"  Shape awal : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"  Kolom      : {list(df.columns)}")
    print("  Tipe data  :")
    for col, dt in df.dtypes.items():
        print(f"    - {col:24s}: {dt}")
    print("\n  Contoh 10 baris pertama:")
    print(df.head(10).to_string())

    # Plot histogram beberapa kolom numerik pada kondisi data masih kotor
    kolom_eksplorasi = [
        "jam_belajar_per_hari",
        "jam_sosmed_per_hari",
        "jam_tidur_mlm",
        "pct_kehadiran",
        "ipk",
        "lama_studi_tahun",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, col in zip(axes.ravel(), kolom_eksplorasi):
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        ax.hist(vals, bins=40, color="#2E6F9E", edgecolor="white", alpha=0.85)
        ax.set_title(f"{col}\n(min={vals.min():.1f}, max={vals.max():.1f})")
        ax.set_xlabel("Nilai")
        ax.set_ylabel("Frekuensi")
    fig.suptitle("T01 - Histogram Eksplorasi Awal (Data Masih Kotor)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    simpan(fig, "T01_eksplorasi.png")

    # 4.2 Analisis missing — hitung persentase NaN & buang kolom >90% kosong
    print("\n[4.2] Analisis Missing Values")
    missing_cnt = df.isna().sum()
    missing_pct = (missing_cnt / len(df)) * 100
    missing_df = pd.DataFrame({"jumlah_nan": missing_cnt, "persen_nan": missing_pct})
    missing_df = missing_df.sort_values("persen_nan", ascending=False)
    print(missing_df.to_string())

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#C0392B" if p > 90 else "#2E6F9E" if p > 0 else "#BDC3C7" for p in missing_df["persen_nan"]]
    ax.barh(missing_df.index[::-1], missing_df["persen_nan"][::-1], color=colors[::-1])
    ax.axvline(90, color="#C0392B", linestyle="--", linewidth=1.5, label="Batas Drop (90%)")
    ax.set_xlabel("Persentase Missing (%)")
    ax.set_title("T02 - Persentase Nilai Kosong (Missing) per Kolom", fontsize=13, fontweight="bold")
    ax.legend()
    for i, (col, pct) in enumerate(zip(missing_df.index[::-1], missing_df["persen_nan"][::-1])):
        if pct > 0:
            ax.text(pct + 0.8, i, f"{pct:.2f}%", va="center", fontsize=8)
    fig.tight_layout()
    simpan(fig, "T02_missing.png")

    kolom_drop = missing_df[missing_df["persen_nan"] > 90].index.tolist()
    if kolom_drop:
        df = df.drop(columns=kolom_drop)
        print(f"  Kolom di-DROP (>90% kosong): {kolom_drop}")
    else:
        print("  Tidak ada kolom dengan missing >90%.")

    # 4.3 Duplikat — mencegah bias akibat baris identik tercatat ganda
    print("\n[4.3] Penanganan Duplikat")
    jml_sebelum = len(df)
    jml_duplikat = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    jml_sesudah = len(df)
    print(f"  Duplikat ditemukan : {jml_duplikat}")
    print(f"  Baris sebelum      : {jml_sebelum}")
    print(f"  Baris sesudah      : {jml_sesudah}")

    # 4.4 Standardisasi label kategorikal — menyatukan variasi ejaan dan spasi
    print("\n[4.4] Standardisasi Label Kategorikal")
    # Rapikan spasi di semua kolom string
    for col in ["gender", "prodi", "status"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    map_gender = {
        "Pria": "Laki-laki",
        "pria": "Laki-laki",
        "L": "Laki-laki",
        "Wanita": "Perempuan",
        "wanita": "Perempuan",
        "P": "Perempuan",
    }
    df["gender"] = df["gender"].replace(map_gender)

    map_prodi = {
        "Teknik Info": "Teknik Informatika",
        "TI": "Teknik Informatika",
        "SI": "Sistem Informasi",
        "manajemen": "Manajemen",
        "MANAJEMEN": "Manajemen",
        "AKUNTANSI": "Akuntansi",
        "akuntansi": "Akuntansi",
        "teknik sipil": "Teknik Sipil",
        "teknik elektro": "Teknik Elektro",
    }
    df["prodi"] = df["prodi"].replace(map_prodi)

    print("  Distribusi gender sesudah standardisasi:")
    print(df["gender"].value_counts(dropna=False).to_string())
    print("  Distribusi prodi sesudah standardisasi:")
    prodi_counts = df["prodi"].value_counts(dropna=False)
    print(prodi_counts.to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=prodi_counts.index, y=prodi_counts.values, palette="viridis", ax=ax, hue=prodi_counts.index, legend=False)
    ax.set_title("T03 - Distribusi Program Studi Setelah Standardisasi", fontsize=13, fontweight="bold")
    ax.set_xlabel("Program Studi")
    ax.set_ylabel("Jumlah Mahasiswa")
    ax.tick_params(axis="x", rotation=20)
    for i, val in enumerate(prodi_counts.values):
        ax.text(i, val + 120, f"{val:,}", ha="center", fontsize=9)
    fig.tight_layout()
    simpan(fig, "T03_prodi.png")

    # 4.5 Koreksi tipe data — ubah placeholder string (mis. "?") menjadi NaN numerik
    print("\n[4.5] Koreksi Tipe Data")
    kolom_numerik = [
        "semester",
        "umur",
        "jam_belajar_per_hari",
        "jam_sosmed_per_hari",
        "jam_tidur_mlm",
        "jam_olahraga_minggu",
        "pct_kehadiran",
        "jml_tugas_smt",
        "jml_praktikum_smt",
        "kegiatan_organisasi",
        "akses_lms_minggu",
        "stress_level",
        "ipk_smt_lalu",
        "ipk",
        "lama_studi_tahun",
    ]
    for col in kolom_numerik:
        if col in df.columns:
            dtype_awal = df[col].dtype
            sebelum_na = int(df[col].isna().sum())
            df[col] = pd.to_numeric(df[col], errors="coerce")
            sesudah_na = int(df[col].isna().sum())
            if dtype_awal != df[col].dtype or sesudah_na > sebelum_na:
                print(
                    f"  - {col:22s}: {str(dtype_awal):8s} -> {str(df[col].dtype):8s} "
                    f"(+{sesudah_na - sebelum_na} nilai invalid menjadi NaN)"
                )

    # 4.6 Deteksi & koreksi outlier — hitung IQR dan ubah nilai absurd menjadi NaN
    print("\n[4.6] Analisis & Koreksi Outlier")
    # Visualisasi boxplot sebelum penanganan outlier pada kolom yang berpotensi ekstrem
    kolom_box = [
        "jam_belajar_per_hari",
        "jam_sosmed_per_hari",
        "jam_tidur_mlm",
        "pct_kehadiran",
        "ipk",
        "lama_studi_tahun",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), kolom_box):
        sns.boxplot(x=df[col], ax=ax, color="#E67E22")
        ax.set_title(f"{col} (Sebelum Koreksi)")
    fig.suptitle("T04 - Boxplot Sebelum Penanganan Outlier Absurd", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    simpan(fig, "T04_boxplot.png")

    # Hitung batas IQR (Q1 - 1.5*IQR s.d. Q3 + 1.5*IQR) untuk pelaporan statistik
    print("  Ringkasan batas IQR per kolom numerik:")
    for col in kolom_numerik:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low_iqr = q1 - 1.5 * iqr
        high_iqr = q3 + 1.5 * iqr
        n_iqr_out = int(((df[col] < low_iqr) | (df[col] > high_iqr)).sum())
        print(f"    - {col:22s}: Q1={q1:6.2f}, Q3={q3:6.2f}, batas=[{low_iqr:6.2f}, {high_iqr:7.2f}], di_luar_IQR={n_iqr_out}")

    # Batas domain realistis untuk menandai nilai yang secara logis mustahil/absurd
    batas_absurd = {
        "semester": (1, 14),
        "umur": (15, 45),
        "jam_belajar_per_hari": (0, 16),
        "jam_sosmed_per_hari": (0, 18),
        "jam_tidur_mlm": (2, 16),
        "jam_olahraga_minggu": (0, 25),
        "pct_kehadiran": (0, 100),
        "jml_tugas_smt": (0, 40),
        "jml_praktikum_smt": (0, 25),
        "kegiatan_organisasi": (0, 10),
        "akses_lms_minggu": (0, 100),
        "stress_level": (1, 10),
        "ipk_smt_lalu": (0.0, 4.0),
        "ipk": (0.0, 4.0),
        "lama_studi_tahun": (2.5, 8.0),
    }
    print("\n  Koreksi nilai absurd menjadi NaN (bukan membuang baris):")
    total_absurd = 0
    for col, (lo, hi) in batas_absurd.items():
        mask_absurd = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        n_abs = int(mask_absurd.sum())
        if n_abs > 0:
            contoh = df.loc[mask_absurd, col].unique()[:5]
            df.loc[mask_absurd, col] = np.nan
            total_absurd += n_abs
            print(f"    - {col:22s}: {n_abs:4d} nilai diubah ke NaN (rentang valid [{lo}, {hi}], contoh={contoh})")
    print(f"  Total nilai absurd dikoreksi: {total_absurd}")

    # 4.7 Imputasi — median untuk numerik (tahan outlier), modus untuk kategorikal
    print("\n[4.7] Imputasi Missing Values")
    for col in kolom_numerik:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            med = df[col].median()
            df[col] = df[col].fillna(med)
            print(f"  - {col:22s}: {n_miss:5d} NaN diisi median ({med:.2f})")

    kolom_kat = [c for c in ["gender", "prodi", "status"] if c in df.columns]
    for col in kolom_kat:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            modus = df[col].mode()[0]
            df[col] = df[col].fillna(modus)
            print(f"  - {col:22s}: {n_miss:5d} NaN diisi modus ({modus})")

    # Pastikan tipe string rapi tanpa pandas StringDtype yang aneh saat disimpan
    for col in ["id_mahasiswa"] + kolom_kat:
        df[col] = df[col].astype(str)

    sisa_missing = int(df.isna().sum().sum())
    print(f"  Total missing tersisa: {sisa_missing}")

    # 4.8 Validasi akhir, heatmap korelasi, dan simpan dataset bersih
    print("\n[4.8] Validasi Akhir & Korelasi")
    dup_pasca = int(df.duplicated().sum())
    if dup_pasca > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  Duplikat pasca-imputasi dihapus: {dup_pasca}")
    sisa_duplikat = int(df.duplicated().sum())
    print(f"  Shape data bersih    : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"  Jumlah missing       : {sisa_missing}")
    print(f"  Jumlah duplikat      : {sisa_duplikat}")

    corr = df[kolom_numerik].corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("T05 - Heatmap Korelasi Variabel Numerik (Data Bersih)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    simpan(fig, "T05_korelasi.png")

    path_bersih = os.path.join(HASIL, "T06_data_bersih.csv")
    df.to_csv(path_bersih, index=False)
    print(f"  [SIMPAN] {path_bersih}")

    return df


# ============= TAHAP 2: K-MEANS + ELBOW =============
def clustering(df):
    """
    Mengelompokkan mahasiswa berdasarkan fitur perilaku (tanpa target ipk,
    lama_studi_tahun, maupun status). Memilih k optimal dengan metode Elbow
    (WCSS) dan Silhouette Score, lalu memvisualisasikan dengan PCA 2D.
    """
    print("\n" + "=" * 65)
    print("TAHAP 2: K-MEANS CLUSTERING (METODE ELBOW)")
    print("=" * 65)

    fitur_perilaku = [
        "semester",
        "umur",
        "jam_belajar_per_hari",
        "jam_sosmed_per_hari",
        "jam_tidur_mlm",
        "jam_olahraga_minggu",
        "pct_kehadiran",
        "jml_tugas_smt",
        "jml_praktikum_smt",
        "kegiatan_organisasi",
        "akses_lms_minggu",
        "stress_level",
        "ipk_smt_lalu",
    ]

    # Standardisasi wajib agar perbedaan skala fitur tidak membiaskan jarak Euclidean
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[fitur_perilaku])

    k_range = list(range(2, 11))
    wcss = []
    sil_scores = []

    print("\n  Evaluasi jumlah klaster k = 2 .. 10:")
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertia = km.inertia_
        # Sampel 10.000 baris agar perhitungan silhouette cepat & tetap representatif
        sil = silhouette_score(X_scaled, labels, sample_size=10000, random_state=RANDOM_STATE)
        wcss.append(inertia)
        sil_scores.append(sil)
        print(f"    k={k:2d} | WCSS={inertia:12.1f} | Silhouette={sil:.4f}")

    # Plot dua panel: kurva WCSS vs k (Elbow) dan Silhouette vs k
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(k_range, wcss, marker="o", linewidth=2, color="#2E6F9E")
    ax1.set_title("Metode Elbow (WCSS vs k)", fontweight="bold")
    ax1.set_xlabel("Jumlah Klaster (k)")
    ax1.set_ylabel("WCSS (Inertia)")
    ax1.set_xticks(k_range)

    ax2.plot(k_range, sil_scores, marker="s", linewidth=2, color="#27AE60")
    ax2.set_title("Silhouette Score vs k", fontweight="bold")
    ax2.set_xlabel("Jumlah Klaster (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(k_range)

    # Deteksi titik siku (elbow) menggunakan jarak maksimum ke garis ujung
    pts = np.column_stack([k_range, wcss])
    p1, p2 = pts[0], pts[-1]
    line_vec = p2 - p1
    line_vec = line_vec / np.linalg.norm(line_vec)
    vecs = pts - p1
    proj = np.outer(np.dot(vecs, line_vec), line_vec)
    dists = np.linalg.norm(vecs - proj, axis=1)
    k_elbow = k_range[int(np.argmax(dists))]
    k_sil_best = k_range[int(np.argmax(sil_scores))]

    # Pilih k dengan silhouette terbaik (umumnya k=2 atau k=3) dan beri alasan jelas
    k_opt = k_sil_best
    ax1.axvline(k_opt, color="#C0392B", linestyle="--", label=f"k dipilih = {k_opt}")
    ax1.legend()
    ax2.axvline(k_opt, color="#C0392B", linestyle="--", label=f"k terbaik = {k_opt} ({max(sil_scores):.4f})")
    ax2.legend()

    fig.suptitle("T07 - Pemilihan Jumlah Klaster Optimal (Elbow & Silhouette)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    simpan(fig, "T07_elbow.png")

    print(f"\n  Titik siku matematis (elbow) : k = {k_elbow}")
    print(f"  Silhouette score tertinggi   : k = {k_sil_best} (score = {max(sil_scores):.4f})")
    print(f"  k optimal yang dipilih       : k = {k_opt}")

    # Fit ulang K-Means dengan k optimal
    km_final = KMeans(n_clusters=k_opt, n_init=10, random_state=RANDOM_STATE)
    df = df.copy()
    df["klaster"] = km_final.fit_predict(X_scaled)
    print("\n  Jumlah anggota per klaster:")
    print(df["klaster"].value_counts().sort_index().to_string())

    # Reduksi dimensi PCA 2D untuk visualisasi sebaran klaster
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100

    # Gunakan sampel visualisasi agar scatter plot tetap bersih dan ringan dibaca
    rng = np.random.default_rng(RANDOM_STATE)
    idx_plot = rng.choice(len(df), size=min(8000, len(df)), replace=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        coords[idx_plot, 0],
        coords[idx_plot, 1],
        c=df["klaster"].iloc[idx_plot],
        cmap="tab10",
        alpha=0.45,
        s=14,
        edgecolors="none",
    )
    centers_2d = pca.transform(km_final.cluster_centers_)
    ax.scatter(
        centers_2d[:, 0],
        centers_2d[:, 1],
        c="black",
        marker="X",
        s=220,
        label="Centroid",
        zorder=5,
    )
    ax.set_xlabel(f"PC1 ({var_exp[0]:.2f}% varians)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.2f}% varians)")
    ax.set_title(f"T08 - Sebaran Klaster K-Means (k={k_opt}) dengan PCA 2D", fontsize=13, fontweight="bold")
    legend1 = ax.legend(*scatter.legend_elements(), title="Klaster", loc="upper right")
    ax.add_artist(legend1)
    ax.legend(loc="lower right")
    fig.tight_layout()
    simpan(fig, "T08_klaster.png")

    # Ringkasan profil rata-rata tiap klaster termasuk IPK & lama studi
    kolom_profil = fitur_perilaku + ["ipk", "lama_studi_tahun"]
    profil = df.groupby("klaster")[kolom_profil].mean().round(3)
    profil.insert(0, "jumlah_mhs", df.groupby("klaster").size())
    path_profil = os.path.join(HASIL, "T09_profil_klaster.csv")
    profil.to_csv(path_profil)
    print(f"\n  [SIMPAN] {path_profil}")
    print("\n  Ringkasan rata-rata fitur utama per klaster:")
    print(profil[["jumlah_mhs", "jam_belajar_per_hari", "jam_sosmed_per_hari", "pct_kehadiran", "stress_level", "ipk", "lama_studi_tahun"]].to_string())

    # Boxplot IPK dan lama studi per klaster
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(x="klaster", y="ipk", data=df, palette="Set2", ax=ax1, hue="klaster", legend=False)
    ax1.set_title("Distribusi IPK per Klaster", fontweight="bold")
    ax1.set_xlabel("Klaster")
    ax1.set_ylabel("IPK")

    sns.boxplot(x="klaster", y="lama_studi_tahun", data=df, palette="Set2", ax=ax2, hue="klaster", legend=False)
    ax2.set_title("Distribusi Lama Studi per Klaster", fontweight="bold")
    ax2.set_xlabel("Klaster")
    ax2.set_ylabel("Lama Studi (tahun)")

    fig.suptitle("T10 - Perbandingan IPK & Lama Studi Antar Klaster", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    simpan(fig, "T10_klaster_ipk.png")

    info_clustering = {
        "k_opt": k_opt,
        "k_elbow": k_elbow,
        "silhouette_terbaik": float(max(sil_scores)),
        "profil": profil,
        "ukuran_klaster": df["klaster"].value_counts().sort_index().to_dict(),
    }
    return df, info_clustering


# ============= TAHAP 3: APRIORI & FP-GROWTH =============
def asosiasi(df):
    """
    Diskritisasi fitur numerik menjadi item kategori (prefix=Rendah/Sedang/Tinggi),
    lalu menggali pola asosiasi menggunakan Apriori dan FP-Growth dengan ambang
    yang sama untuk membandingkan hasilnya.
    """
    print("\n" + "=" * 65)
    print("TAHAP 3: ASSOCIATION RULE MINING (APRIORI & FP-GROWTH)")
    print("=" * 65)

    # Diskritisasi berbasis kuantil (tertil) agar distribusi item seimbang
    diskrit = pd.DataFrame()
    diskrit["belajar="] = pd.qcut(df["jam_belajar_per_hari"], q=3, labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
    diskrit["sosmed="] = pd.qcut(df["jam_sosmed_per_hari"], q=3, labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
    diskrit["tidur="] = pd.qcut(df["jam_tidur_mlm"], q=3, labels=["Kurang", "Cukup", "Panjang"]).astype(str)
    diskrit["hadir="] = pd.qcut(df["pct_kehadiran"], q=3, labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
    diskrit["stress="] = pd.qcut(df["stress_level"], q=3, labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
    diskrit["ipk="] = pd.qcut(df["ipk"], q=3, labels=["Rendah", "Sedang", "Tinggi"]).astype(str)
    diskrit["studi="] = df["status"].astype(str).map({"Tepat Waktu": "TepatWaktu", "Terlambat": "Terlambat"})
    diskrit["status="] = diskrit.pop("studi=")

    # Bangun matriks transaksi one-hot Boolean
    transaksi = pd.get_dummies(diskrit, prefix=diskrit.columns.tolist(), prefix_sep="", dtype=bool)
    print(f"  Dimensi transaksi one-hot: {transaksi.shape[0]} baris x {transaksi.shape[1]} item")

    min_sup = 0.10
    min_lift = 1.0
    min_conf = 0.55

    # 1) Apriori
    itemset_ap = apriori(transaksi, min_support=min_sup, use_colnames=True)
    rules_ap = association_rules(itemset_ap, metric="lift", min_threshold=min_lift)
    rules_ap = rules_ap[rules_ap["confidence"] >= min_conf].sort_values("lift", ascending=False).reset_index(drop=True)

    # 2) FP-Growth
    itemset_fp = fpgrowth(transaksi, min_support=min_sup, use_colnames=True)
    rules_fp = association_rules(itemset_fp, metric="lift", min_threshold=min_lift)
    rules_fp = rules_fp[rules_fp["confidence"] >= min_conf].sort_values("lift", ascending=False).reset_index(drop=True)

    sama_itemset = len(itemset_ap) == len(itemset_fp)
    sama_rules = len(rules_ap) == len(rules_fp)

    print(f"\n  Parameter: min_support={min_sup}, min_lift={min_lift}, min_confidence={min_conf}")
    print(f"  Apriori   -> itemset={len(itemset_ap):4d}, aturan={len(rules_ap):4d}")
    print(f"  FP-Growth -> itemset={len(itemset_fp):4d}, aturan={len(rules_fp):4d}")
    print(f"  Kesimpulan: Jumlah itemset {'SAMA' if sama_itemset else 'BERBEDA'}, jumlah aturan {'SAMA' if sama_rules else 'BERBEDA'}.")

    # Format frozenset menjadi string yang mudah dibaca
    def format_rules(r_df):
        out = r_df.copy()
        out["antecedents_str"] = out["antecedents"].apply(lambda s: ", ".join(sorted(s)))
        out["consequents_str"] = out["consequents"].apply(lambda s: ", ".join(sorted(s)))
        cols = ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
        return out[cols].rename(columns={"antecedents_str": "antecedents", "consequents_str": "consequents"})

    rules_ap_fmt = format_rules(rules_ap)
    rules_fp_fmt = format_rules(rules_fp)

    # Simpan 30 aturan terbaik (urut lift menurun)
    top_n = 30
    path_ap = os.path.join(HASIL, "T11_rules_apriori.csv")
    path_fp = os.path.join(HASIL, "T11_rules_fpgrowth.csv")
    rules_ap_fmt.head(top_n).to_csv(path_ap, index=False)
    rules_fp_fmt.head(top_n).to_csv(path_fp, index=False)
    print(f"  [SIMPAN] {path_ap}")
    print(f"  [SIMPAN] {path_fp}")

    print("\n  Top-5 aturan asosiasi berdasarkan Lift:")
    for i, row in rules_ap_fmt.head(5).iterrows():
        print(
            f"    {i+1}. {row['antecedents']} -> {row['consequents']} "
            f"(sup={row['support']:.3f}, conf={row['confidence']:.3f}, lift={row['lift']:.3f})"
        )

    # Grafik bar top-15 aturan berdasarkan Lift
    top15 = rules_ap_fmt.head(15).copy()
    top15["label"] = top15["antecedents"] + "  ->  " + top15["consequents"]
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(top15["label"][::-1], top15["lift"][::-1], color="#8E44AD", alpha=0.88)
    ax.set_xlabel("Lift")
    ax.set_title("T12 - Top 15 Aturan Asosiasi Berdasarkan Nilai Lift", fontsize=13, fontweight="bold")
    for i, val in enumerate(top15["lift"][::-1]):
        ax.text(val + 0.015, i, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, top15["lift"].max() * 1.12)
    fig.tight_layout()
    simpan(fig, "T12_top_rules.png")

    # Scatter support-confidence-lift perbandingan Apriori vs FP-Growth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    sc1 = ax1.scatter(
        rules_ap_fmt["support"],
        rules_ap_fmt["confidence"],
        c=rules_ap_fmt["lift"],
        cmap="viridis",
        alpha=0.75,
        s=45,
        edgecolors="k",
        linewidth=0.3,
    )
    ax1.set_title(f"Apriori ({len(rules_ap_fmt)} aturan)", fontweight="bold")
    ax1.set_xlabel("Support")
    ax1.set_ylabel("Confidence")
    plt.colorbar(sc1, ax=ax1, label="Lift")

    sc2 = ax2.scatter(
        rules_fp_fmt["support"],
        rules_fp_fmt["confidence"],
        c=rules_fp_fmt["lift"],
        cmap="plasma",
        alpha=0.75,
        s=45,
        edgecolors="k",
        linewidth=0.3,
    )
    ax2.set_title(f"FP-Growth ({len(rules_fp_fmt)} aturan)", fontweight="bold")
    ax2.set_xlabel("Support")
    plt.colorbar(sc2, ax=ax2, label="Lift")

    fig.suptitle("T13 - Perbandingan Support, Confidence & Lift: Apriori vs FP-Growth", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    simpan(fig, "T13_support_conf.png")

    return {
        "min_support": min_sup,
        "min_confidence": min_conf,
        "min_lift": min_lift,
        "n_itemset_ap": len(itemset_ap),
        "n_itemset_fp": len(itemset_fp),
        "n_rules_ap": len(rules_ap_fmt),
        "n_rules_fp": len(rules_fp_fmt),
        "sama": sama_itemset and sama_rules,
        "top_rules": rules_ap_fmt.head(5),
    }


# ============= TAHAP 4: PREDIKSI IPK & LAMA STUDI =============
def prediksi(df):
    """
    Melatih dua model RandomForestRegressor terpisah untuk memprediksi:
      (a) IPK akhir (ipk)
      (b) Lama studi (lama_studi_tahun)
    Menggunakan pembagian train/test 70/30, lalu menghitung MAE, RMSE, R^2,
    membuat scatter aktual vs prediksi, feature importance, dan bonus skenario.
    """
    print("\n" + "=" * 65)
    print("TAHAP 4: PREDIKSI IPK & LAMA STUDI (RANDOM FOREST)")
    print("=" * 65)

    fitur_x = [
        "semester",
        "umur",
        "jam_belajar_per_hari",
        "jam_sosmed_per_hari",
        "jam_tidur_mlm",
        "jam_olahraga_minggu",
        "pct_kehadiran",
        "jml_tugas_smt",
        "jml_praktikum_smt",
        "kegiatan_organisasi",
        "akses_lms_minggu",
        "stress_level",
        "ipk_smt_lalu",
    ]
    X = df[fitur_x]

    hasil_model = {}
    importance_dict = {}
    models = {}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    targets = [
        ("ipk", "IPK Akhir", "#2E6F9E", axes[0]),
        ("lama_studi_tahun", "Lama Studi (tahun)", "#D35400", axes[1]),
    ]

    for col_y, label_y, warna, ax in targets:
        y = df[col_y]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=RANDOM_STATE
        )
        rf = RandomForestRegressor(
            n_estimators=150,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)

        hasil_model[col_y] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        importance_dict[col_y] = pd.Series(rf.feature_importances_, index=fitur_x).sort_values(ascending=False)
        models[col_y] = rf

        print(f"\n  Model Target: {label_y}")
        print(f"    MAE  = {mae:.4f}")
        print(f"    RMSE = {rmse:.4f}")
        print(f"    R^2  = {r2:.4f}")

        # Sampel titik untuk scatter agar visual rapi
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(y_test), size=min(4000, len(y_test)), replace=False)
        yt = y_test.iloc[idx]
        yp = y_pred[idx]

        ax.scatter(yt, yp, alpha=0.30, s=14, color=warna, edgecolors="none")
        batas_min = min(yt.min(), yp.min())
        batas_max = max(yt.max(), yp.max())
        ax.plot([batas_min, batas_max], [batas_min, batas_max], "k--", linewidth=1.5, label="Ideal (y = x)")
        ax.set_title(f"{label_y}\nMAE={mae:.3f} | RMSE={rmse:.3f} | R²={r2:.3f}", fontweight="bold")
        ax.set_xlabel("Nilai Aktual")
        ax.set_ylabel("Nilai Prediksi")
        ax.legend()

    fig.suptitle("T14 - Aktual vs Prediksi Random Forest Regressor", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    simpan(fig, "T14_prediksi.png")

    # Simpan feature importance ke CSV & plot perbandingan
    imp_df = pd.DataFrame({
        "fitur": fitur_x,
        "importance_ipk": [importance_dict["ipk"][f] for f in fitur_x],
        "importance_lama_studi": [importance_dict["lama_studi_tahun"][f] for f in fitur_x],
    })
    imp_df["rata_rata"] = (imp_df["importance_ipk"] + imp_df["importance_lama_studi"]) / 2
    imp_df = imp_df.sort_values("rata_rata", ascending=False).reset_index(drop=True)
    path_imp = os.path.join(HASIL, "T16_importance.csv")
    imp_df.to_csv(path_imp, index=False)
    print(f"\n  [SIMPAN] {path_imp}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    s_ipk = importance_dict["ipk"].sort_values(ascending=True)
    ax1.barh(s_ipk.index, s_ipk.values, color="#2E6F9E")
    ax1.set_title("Feature Importance — Prediksi IPK", fontweight="bold")
    ax1.set_xlabel("Importance")

    s_studi = importance_dict["lama_studi_tahun"].sort_values(ascending=True)
    ax2.barh(s_studi.index, s_studi.values, color="#D35400")
    ax2.set_title("Feature Importance — Prediksi Lama Studi", fontweight="bold")
    ax2.set_xlabel("Importance")

    fig.suptitle("T15 - Tingkat Kepentingan Fitur (Random Forest)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    simpan(fig, "T15_feature_importance.png")

    # BONUS: Simulasi prediksi skenario perilaku mahasiswa
    print("\n" + "-" * 65)
    print("BONUS: PREDIKSI SKENARIO PERILAKU MAHASISWA")
    print("-" * 65)
    dasar = X.mean().to_dict()

    skenario_list = [
        {
            "profil": "Disiplin",
            **dasar,
            "jam_belajar_per_hari": 8.0,
            "jam_sosmed_per_hari": 1.0,
            "jam_tidur_mlm": 7.0,
            "pct_kehadiran": 98.0,
            "stress_level": 4.0,
        },
        {
            "profil": "Candu Sosmed",
            **dasar,
            "jam_belajar_per_hari": 2.0,
            "jam_sosmed_per_hari": 9.0,
            "jam_tidur_mlm": 5.0,
            "pct_kehadiran": 62.0,
            "stress_level": 8.0,
        },
        {
            "profil": "Umum (Rata-rata)",
            **dasar,
        },
    ]

    baris_skenario = []
    for sk in skenario_list:
        df_sk = pd.DataFrame([{k: sk[k] for k in fitur_x}])
        pred_ipk = float(models["ipk"].predict(df_sk)[0])
        pred_studi = float(models["lama_studi_tahun"].predict(df_sk)[0])
        baris_skenario.append({
            "profil": sk["profil"],
            "jam_belajar": round(sk["jam_belajar_per_hari"], 2),
            "jam_sosmed": round(sk["jam_sosmed_per_hari"], 2),
            "jam_tidur": round(sk["jam_tidur_mlm"], 2),
            "pct_kehadiran": round(sk["pct_kehadiran"], 2),
            "stress_level": round(sk["stress_level"], 2),
            "prediksi_ipk": round(pred_ipk, 3),
            "prediksi_lama_studi_thn": round(pred_studi, 3),
        })
        print(
            f"  {sk['profil']:18s} | belajar={sk['jam_belajar_per_hari']:.1f}j, "
            f"sosmed={sk['jam_sosmed_per_hari']:.1f}j, tidur={sk['jam_tidur_mlm']:.1f}j, "
            f"hadir={sk['pct_kehadiran']:.1f}%, stress={sk['stress_level']:.1f} "
            f"-> IPK={pred_ipk:.2f}, Lama Studi={pred_studi:.2f} thn"
        )

    skenario_df = pd.DataFrame(baris_skenario)
    path_sken = os.path.join(HASIL, "T17_skenario_prediksi.csv")
    skenario_df.to_csv(path_sken, index=False)
    print(f"  [SIMPAN] {path_sken}")

    return {
        "metrik": hasil_model,
        "importance": imp_df,
        "skenario": skenario_df,
    }


# ============= TAHAP 5: KESIMPULAN & LAPORAN =============
def buat_laporan(df_bersih, info_cluster, info_asosiasi, info_prediksi):
    """Menyusun laporan_kesimpulan.txt lengkap sesuai 7 poin wajib + bonus."""
    print("\n" + "=" * 65)
    print("TAHAP 5: PENULISAN LAPORAN KESIMPULAN")
    print("=" * 65)

    top3 = info_asosiasi["top_rules"].head(3)
    m_ipk = info_prediksi["metrik"]["ipk"]
    m_studi = info_prediksi["metrik"]["lama_studi_tahun"]
    imp_df = info_prediksi["importance"]
    sken_df = info_prediksi["skenario"]

    lines = [
        "=================================================================",
        "LAPORAN KESIMPULAN — PRAKTIKUM 8 DATA MINING KOMPREHENSIF (USM)",
        "=================================================================",
        "",
        "1. DATA BERSIH (TAHAP 1 - ADVANCED DATA CLEANING)",
        f"   - Jumlah baris data bersih : {df_bersih.shape[0]:,} baris",
        f"   - Jumlah kolom data bersih : {df_bersih.shape[1]} kolom",
        f"   - Jumlah missing tersisa   : {int(df_bersih.isna().sum().sum())}",
        f"   - Jumlah duplikat tersisa  : {int(df_bersih.duplicated().sum())}",
        "   - Kolom 'catatan_pribadi' dihapus karena >90% kosong.",
        "   - Label 'gender' dan 'prodi' distandardisasi, placeholder '?' pada",
        "     'semester' diubah menjadi NaN lalu diimputasi median.",
        "   - Nilai absurd (mis. belajar negatif, sosmed 99.9 jam, tidur 200 jam,",
        "     kehadiran 999%, IPK 9.0, lama studi -1 tahun) dikoreksi menjadi NaN",
        "     dan diimputasi dengan median (numerik) / modus (kategorikal).",
        "",
        "2. K-MEANS CLUSTERING (TAHAP 2 - METODE ELBOW & SILHOUETTE)",
        f"   - Jumlah klaster terpilih  : k = {info_cluster['k_opt']}",
        f"   - Titik siku elbow         : k = {info_cluster['k_elbow']}",
        f"   - Silhouette score terbaik : {info_cluster['silhouette_terbaik']:.4f}",
        "   - Jumlah anggota per klaster:",
    ]

    for k, jml in info_cluster["ukuran_klaster"].items():
        row = info_cluster["profil"].loc[k]
        lines.append(
            f"     * Klaster {k}: {jml:,} mhs | rata-rata belajar={row['jam_belajar_per_hari']:.2f} j/hari, "
            f"sosmed={row['jam_sosmed_per_hari']:.2f} j/hari, hadir={row['pct_kehadiran']:.1f}%, "
            f"stress={row['stress_level']:.2f}, IPK={row['ipk']:.2f}, studi={row['lama_studi_tahun']:.2f} thn"
        )

    lines += [
        "",
        "3. PERBANDINGAN APRIORI VS FP-GROWTH (TAHAP 3)",
        f"   - Ambang parameter: min_support={info_asosiasi['min_support']}, "
        f"min_confidence={info_asosiasi['min_confidence']}, min_lift={info_asosiasi['min_lift']}",
        f"   - Apriori   : {info_asosiasi['n_itemset_ap']} frequent itemsets, {info_asosiasi['n_rules_ap']} aturan",
        f"   - FP-Growth : {info_asosiasi['n_itemset_fp']} frequent itemsets, {info_asosiasi['n_rules_fp']} aturan",
        f"   - Apakah hasilnya sama? {'YA, IDENTIK' if info_asosiasi['sama'] else 'TIDAK'}.",
        "     Kedua algoritma menambang himpunan itemset dan aturan asosiasi yang",
        "     sama karena menggunakan dataset dan ambang yang sama; perbedaannya",
        "     hanya pada efisiensi struktur data (FP-tree vs pembangkitan kandidat).",
        "",
        "4. TIGA ATURAN ASOSIASI TERKUAT (BERDASARKAN LIFT)",
    ]

    for idx, (_, row) in enumerate(top3.iterrows(), start=1):
        lines.append(
            f"   {idx}. {row['antecedents']} -> {row['consequents']} "
            f"| support={row['support']:.3f}, confidence={row['confidence']:.3f}, lift={row['lift']:.3f}"
        )

    lines += [
        "",
        "5. AKURASI MODEL PREDIKSI (TAHAP 4 - RANDOM FOREST REGRESSOR)",
        f"   - Model Prediksi IPK Akhir :",
        f"       MAE = {m_ipk['MAE']:.4f} | RMSE = {m_ipk['RMSE']:.4f} | R^2 = {m_ipk['R2']:.4f}",
        f"   - Model Prediksi Lama Studi (tahun) :",
        f"       MAE = {m_studi['MAE']:.4f} | RMSE = {m_studi['RMSE']:.4f} | R^2 = {m_studi['R2']:.4f}",
        "",
        "6. FITUR PALING BERPENGARUH & INTERPRETASI",
    ]

    for idx, row in imp_df.head(5).iterrows():
        lines.append(
            f"   {idx+1}. {row['fitur']:22s} "
            f"(IPK={row['importance_ipk']:.4f}, Lama Studi={row['importance_lama_studi']:.4f})"
        )

    lines += [
        "   Interpretasi: Fitur perilaku harian seperti durasi media sosial,",
        "   jam belajar, tingkat stres, persentase kehadiran, dan kualitas tidur",
        "   memberikan kontribusi terbesar dalam membedakan capaian IPK dan",
        "   ketepatan waktu kelulusan mahasiswa.",
        "",
        "7. KESIMPULAN PERILAKU YANG MENDUKUNG IPK TINGGI & LULUS CEPAT",
        "   - Menjaga jam belajar per hari tetap tinggi secara konsisten.",
        "   - Membatasi penggunaan media sosial harian agar waktu fokus terjaga.",
        "   - Mempertahankan tingkat kehadiran kuliah yang tinggi.",
        "   - Mengelola tingkat stres pada level rendah-sedang serta tidur cukup.",
        "   - Dengan kombinasi kebiasaan tersebut, mahasiswa cenderung berada pada",
        "     klaster berperforma tinggi, memiliki IPK lebih tinggi, dan lulus",
        "     tepat waktu.",
        "",
        "BONUS — HASIL PREDIKSI SKENARIO PERILAKU MAHASISWA",
    ]

    for _, row in sken_df.iterrows():
        lines.append(
            f"   - {row['profil']:18s}: prediksi IPK = {row['prediksi_ipk']:.3f}, "
            f"prediksi lama studi = {row['prediksi_lama_studi_thn']:.3f} tahun"
        )

    teks = "\n".join(lines) + "\n"
    path_laporan = "laporan_kesimpulan.txt"
    with open(path_laporan, "w", encoding="utf-8") as f:
        f.write(teks)
    print(f"  [SIMPAN] {path_laporan}")


# ============= MAIN =============
if __name__ == "__main__":
    print("Memulai pipeline Praktikum 8 — Data Mining Komprehensif...")
    df_raw = pd.read_csv("perilaku_mahasiswa.csv")
    df_clean = cleaning(df_raw)
    df_clustered, info_cluster = clustering(df_clean)
    info_asosiasi = asosiasi(df_clustered)
    info_prediksi = prediksi(df_clustered)
    buat_laporan(df_clustered, info_cluster, info_asosiasi, info_prediksi)
    print("\nSelesai! Seluruh output tersimpan di folder 'hasil/' dan 'laporan_kesimpulan.txt'.")
