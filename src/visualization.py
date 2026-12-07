"""Fungsi visualisasi standar bergaya Swiss Editorial untuk notebook dan laporan."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.config import CLUSTER_PALETTE, COLUMN_LABELS, COLUMN_UNITS, FEATURE_COLUMNS, NOISE_COLOR

# Konfigurasi gaya global yang bersih dan konsisten
SWISS_COLORS = {1: "#D97706", 2: "#1E40AF", 3: "#0F766E", 4: "#7C3AED", 5: "#BE123C", 6: "#0369A1", -1: "#64748B"}


def apply_editorial_style() -> None:
    """Terapkan gaya matplotlib bersih tanpa clutter."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
        }
    )


def plot_eda_distributions(df_clean: pd.DataFrame) -> plt.Figure:
    """Plot histogram + garis median untuk 6 fitur jarak clustering."""
    apply_editorial_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        vals = df_clean[col]
        ax.hist(vals, bins=26, color="#1E40AF", alpha=0.82, edgecolor="#FFFFFF", linewidth=0.6)
        med = float(vals.median())
        mean = float(vals.mean())
        ax.axvline(med, color="#D97706", linestyle="--", linewidth=1.6, label=f"Median: {med:,.2f}")
        ax.axvline(mean, color="#0F766E", linestyle=":", linewidth=1.6, label=f"Mean: {mean:,.2f}")
        ax.set_title(f"{COLUMN_LABELS[col]}")
        ax.set_xlabel(f"{COLUMN_UNITS[col]}")
        ax.set_ylabel("Jumlah Kab/Kota")
        ax.legend(fontsize=8, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    fig.suptitle("Distribusi 6 Fitur Jarak (514 Kabupaten/Kota, Tahun 2025)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_correlation_audit(df_clean: pd.DataFrame) -> plt.Figure:
    """Heatmap korelasi Pearson pada 6 fitur + p1 & ipm untuk membuktikan justifikasi seleksi fitur."""
    apply_editorial_style()
    cols = FEATURE_COLUMNS + ["p1_kedalaman_miskin", "ipm"]
    short_names = ["P0 (%)", "GK", "RLS", "HLS", "TPT (%)", "TPAK-P (%)", "P1 (Konteks)", "IPM (Konteks)"]
    corr = df_clean[cols].corr(method="pearson")
    corr.index = short_names
    corr.columns = short_names

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.6,
        linecolor="#F1F5F9",
        cbar_kws={"label": "Korelasi Pearson (r)"},
        ax=ax,
    )
    ax.set_title("Audit Korelasi: 6 Fitur Jarak vs Variabel Redundan (P1 & IPM)", pad=12)
    fig.tight_layout()
    return fig


def plot_k_sweep(df_sweep_k: pd.DataFrame) -> plt.Figure:
    """Plot evaluasi K=2..6 (Elbow Inertia K-Means serta Silhouette & DBI untuk K-Means vs Ward)."""
    apply_editorial_style()
    km = df_sweep_k[df_sweep_k["Metode"] == "K-Means"]
    ward = df_sweep_k[df_sweep_k["Metode"] == "Agglomerative (Ward)"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    axes[0].plot(km["K"], km["Inertia"], marker="o", color="#1E40AF", linewidth=2)
    axes[0].axvline(3, color="#D97706", linestyle="--", linewidth=1.2, label="K terpilih = 3")
    axes[0].set_title("Elbow Method (Inertia K-Means)")
    axes[0].set_xlabel("Jumlah Cluster (K)")
    axes[0].set_ylabel("Total Within-Cluster SSE")
    axes[0].set_xticks(km["K"])
    axes[0].legend(fontsize=8.5)

    axes[1].plot(km["K"], km["silhouette"], marker="o", color="#1E40AF", linewidth=2, label="K-Means")
    axes[1].plot(ward["K"], ward["silhouette"], marker="s", color="#0F766E", linewidth=2, label="Ward")
    axes[1].axvline(3, color="#D97706", linestyle="--", linewidth=1.2)
    axes[1].set_title("Silhouette Score (Lebih Tinggi Lebih Baik)")
    axes[1].set_xlabel("Jumlah Cluster (K)")
    axes[1].set_ylabel("Silhouette")
    axes[1].set_ylim(0, 0.40)
    axes[1].set_xticks(km["K"])
    axes[1].legend(fontsize=8.5)

    axes[2].plot(km["K"], km["davies_bouldin"], marker="o", color="#1E40AF", linewidth=2, label="K-Means")
    axes[2].plot(ward["K"], ward["davies_bouldin"], marker="s", color="#0F766E", linewidth=2, label="Ward")
    axes[2].axvline(3, color="#D97706", linestyle="--", linewidth=1.2)
    axes[2].set_title("Davies-Bouldin Index (Lebih Rendah Lebih Baik)")
    axes[2].set_xlabel("Jumlah Cluster (K)")
    axes[2].set_ylabel("DB Index")
    axes[2].set_ylim(0, 1.8)
    axes[2].set_xticks(km["K"])
    axes[2].legend(fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_dendrogram_ward(linkage_ward: np.ndarray) -> plt.Figure:
    """Plot dendrogram Agglomerative Ward terpotong pada 30 cabang terakhir agar terbaca jelas."""
    apply_editorial_style()
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    dendrogram(
        linkage_ward,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=8.5,
        show_contracted=True,
        color_threshold=0,
        above_threshold_color="#1E40AF",
        ax=ax,
    )
    ax.set_title("Dendrogram Agglomerative Clustering (Ward Linkage, 30 Cabang Teratas)")
    ax.set_xlabel("Gugus / Jumlah Wilayah dalam Cabang")
    ax.set_ylabel("Jarak Ward")
    fig.tight_layout()
    return fig


def plot_density_diagnostics(
    k_dist: np.ndarray,
    reachability: np.ndarray,
    df_sweep_db: pd.DataFrame,
    eps_chosen: float = 1.3,
) -> plt.Figure:
    """Plot k-distance, sensitivitas epsilon DBSCAN, dan reachability OPTICS."""
    apply_editorial_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    axes[0].plot(np.arange(len(k_dist)), k_dist, color="#1E40AF", linewidth=1.8)
    axes[0].axhline(eps_chosen, color="#D97706", linestyle="--", linewidth=1.4, label=f"eps = {eps_chosen}")
    axes[0].set_title("k-Distance Plot (min_samples = 5)")
    axes[0].set_xlabel("Observasi Terurut (Kab/Kota)")
    axes[0].set_ylabel("Jarak Tetangga ke-5 (Z-score)")
    axes[0].legend(fontsize=8.5)

    ax2 = axes[1].twinx()
    axes[1].plot(df_sweep_db["eps"], df_sweep_db["noise_pct"], marker="o", color="#D97706", linewidth=2, label="Noise (%)")
    ax2.plot(df_sweep_db["eps"], df_sweep_db["silhouette"], marker="s", color="#0F766E", linewidth=2, label="Silhouette")
    axes[1].axvline(eps_chosen, color="#64748B", linestyle=":", linewidth=1.3)
    axes[1].set_title("Sensitivitas Epsilon DBSCAN")
    axes[1].set_xlabel("Epsilon (eps)")
    axes[1].set_ylabel("Proporsi Noise (%)", color="#D97706")
    ax2.set_ylabel("Silhouette (Non-Noise)", color="#0F766E")
    axes[1].set_ylim(0, 30)
    ax2.set_ylim(0, 0.35)

    finite_reach = np.where(np.isfinite(reachability), reachability, np.nan)
    axes[2].plot(np.arange(len(finite_reach)), finite_reach, color="#1E40AF", linewidth=1.2)
    axes[2].set_title("OPTICS Reachability Plot (minPts = 5)")
    axes[2].set_xlabel("Urutan OPTICS")
    axes[2].set_ylabel("Reachability Distance")

    fig.tight_layout()
    return fig


def plot_fuzzy_diagnostics(
    df_sweep_w: pd.DataFrame,
    fcm_obj: np.ndarray,
    pcm_obj: np.ndarray,
    fpcm_obj: np.ndarray,
) -> plt.Figure:
    """Plot sensitivitas fuzzifier w dan kurva konvergensi fungsi objektif FCM/PCM/FPCM."""
    apply_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))

    axes[0].plot(df_sweep_w["w"], df_sweep_w["MPC"], marker="o", color="#1E40AF", linewidth=2, label="MPC (makin tinggi makin tegas)")
    axes[0].plot(df_sweep_w["w"], df_sweep_w["PCI"], marker="s", color="#0F766E", linewidth=2, label="PCI")
    axes[0].plot(df_sweep_w["w"], df_sweep_w["PEI"], marker="^", color="#D97706", linewidth=2, label="PEI (makin rendah makin tegas)")
    axes[0].axvline(1.2, color="#64748B", linestyle="--", linewidth=1.2, label="w terpilih = 1,2")
    axes[0].set_title("Sensitivitas Fuzzifier w pada FCM (K = 3)")
    axes[0].set_xlabel("Parameter Fuzzifier (w)")
    axes[0].set_ylabel("Nilai Indeks Validasi Fuzzy")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)

    axes[1].plot(np.arange(1, len(fcm_obj) + 1), fcm_obj, color="#1E40AF", linewidth=2, label=f"FCM ({len(fcm_obj)} iter)")
    axes[1].plot(np.arange(1, len(fpcm_obj) + 1), fpcm_obj, color="#0F766E", linestyle="--", linewidth=2, label=f"FPCM ({len(fpcm_obj)} iter)")
    axes[1].plot(np.arange(1, len(pcm_obj) + 1), pcm_obj, color="#D97706", linewidth=1.8, label=f"PCM ({len(pcm_obj)} iter)")
    axes[1].set_title("Kurva Konvergensi Fungsi Objektif (K = 3, w = 1,2)")
    axes[1].set_xlabel("Iterasi")
    axes[1].set_ylabel("Nilai Fungsi Objektif")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_pca_comparison(df_clustered: pd.DataFrame, pca_var_ratio: np.ndarray) -> plt.Figure:
    """Plot proyeksi PCA 2D membandingkan DBSCAN (eps=1,3) dan FCM (K=3, w=1,2) + titik transisional."""
    apply_editorial_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True, sharey=True)
    pc1_pct = pca_var_ratio[0] * 100
    pc2_pct = pca_var_ratio[1] * 100
    tot_pct = pca_var_ratio.sum() * 100

    # Panel kiri: DBSCAN (eps=1.3)
    for cl in sorted(df_clustered["cluster_dbscan_13"].unique()):
        sub = df_clustered[df_clustered["cluster_dbscan_13"] == cl]
        label = f"Noise (-1): {len(sub)}" if cl == -1 else f"Core Cluster {cl}: {len(sub)}"
        col = SWISS_COLORS.get(int(cl), "#64748B")
        axes[0].scatter(sub["pca_1"], sub["pca_2"], s=24, c=col, alpha=0.8, edgecolors="#FFFFFF", linewidths=0.4, label=label)
    axes[0].set_title("DBSCAN (eps=1,3, minPts=5): Deteksi Wilayah Ekstrem")
    axes[0].set_xlabel(f"PC1 ({pc1_pct:.2f}% variasi)")
    axes[0].set_ylabel(f"PC2 ({pc2_pct:.2f}% variasi)")
    axes[0].legend(fontsize=8.5, frameon=True)

    # Panel kanan: FCM (K=3, w=1.2) + border hitam untuk transisional (<0.65)
    for cl in sorted(df_clustered["cluster_fcm"].unique()):
        sub = df_clustered[df_clustered["cluster_fcm"] == cl]
        col = SWISS_COLORS.get(int(cl), CLUSTER_PALETTE[0])
        axes[1].scatter(sub["pca_1"], sub["pca_2"], s=24, c=col, alpha=0.82, edgecolors="#FFFFFF", linewidths=0.4, label=f"Cluster {cl}: {len(sub)}")
    trans = df_clustered[df_clustered["fcm_max_u"] < 0.65]
    axes[1].scatter(trans["pca_1"], trans["pca_2"], s=52, facecolors="none", edgecolors="#0F172A", linewidths=1.3, label=f"Transisional (U < 0,65): {len(trans)}")
    axes[1].set_title("FCM (K=3, w=1,2) & Wilayah Transisional")
    axes[1].set_xlabel(f"PC1 ({pc1_pct:.2f}% variasi)")
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.suptitle(f"Proyeksi PCA 2D (Menjelaskan {tot_pct:.2f}% Variasi Total — Khusus Visualisasi)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


def plot_cluster_profiles_z(df_clustered: pd.DataFrame, df_scaled: pd.DataFrame) -> plt.Figure:
    """Plot profil rata-rata Z-score tiap cluster FCM (6 fitur jarak + IPM konteks terstandardisasi)."""
    apply_editorial_style()
    df_z = df_scaled[[f"z_{c}" for c in FEATURE_COLUMNS]].copy()
    df_z.columns = ["P0 (%)", "Garis Kemiskinan", "RLS (th)", "HLS (th)", "TPT (%)", "TPAK Perempuan"]
    ipm_z = (df_clustered["ipm"] - df_clustered["ipm"].mean()) / df_clustered["ipm"].std(ddof=0)
    df_z["IPM (Konteks)"] = ipm_z
    df_z["Cluster"] = df_clustered["cluster_fcm"].values

    means = df_z.groupby("Cluster").mean().T
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    y_pos = np.arange(len(means.index))
    bar_h = 0.25

    for i, cl in enumerate(sorted(means.columns)):
        offset = (i - 1) * bar_h
        col = SWISS_COLORS[int(cl)]
        n_cl = int((df_clustered["cluster_fcm"] == cl).sum())
        ax.barh(y_pos + offset, means[cl].values, height=bar_h, color=col, alpha=0.88, label=f"Cluster {cl} (n={n_cl})")

    ax.axvline(0, color="#0F172A", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(means.index)
    ax.invert_yaxis()
    ax.set_xlabel("Rata-rata Z-Score Relatif terhadap Rata-rata 514 Kab/Kota (0 = Rata-rata Nasional)")
    ax.set_title("Profil Karakteristik 3 Cluster FCM pada Skala Terstandardisasi")
    ax.legend(frameon=True)
    fig.tight_layout()
    return fig
