"""Evaluasi metrik clustering (Hard, Density-Based, Fuzzy), identifikasi wilayah transisional, dan profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

from src.config import ALL_NUMERIC_COLUMNS, FEATURE_COLUMNS


def bss_tss_ratio(Xz: np.ndarray, labels: np.ndarray) -> float:
    """Hitung rasio variasi antar-cluster terhadap variasi total (Between/Total Sum of Squares)."""
    X = np.asarray(Xz, dtype=float)
    lab = np.asarray(labels)
    grand_mean = np.mean(X, axis=0)
    tss = float(np.sum((X - grand_mean) ** 2))
    if tss <= 0:
        return float("nan")

    bss = 0.0
    for cluster in np.unique(lab):
        xc = X[lab == cluster]
        centroid = np.mean(xc, axis=0)
        bss += len(xc) * float(np.sum((centroid - grand_mean) ** 2))
    return bss / tss


def compute_hard_metrics(Xz: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Hitung metrik validasi internal dengan mengeluarkan noise (-1) bila ada (Bab 5)."""
    lab = np.asarray(labels)
    mask_valid = lab != -1
    X_valid = Xz[mask_valid]
    lab_valid = lab[mask_valid]

    n_clusters = int(len(np.unique(lab_valid)))
    noise_pct = float(100.0 * np.mean(lab == -1))

    if n_clusters >= 2 and len(X_valid) > n_clusters:
        sil = float(silhouette_score(X_valid, lab_valid))
        dbi = float(davies_bouldin_score(X_valid, lab_valid))
        ratio = float(bss_tss_ratio(X_valid, lab_valid))
    else:
        sil = float("nan")
        dbi = float("nan")
        ratio = float("nan")

    return {
        "n_clusters": n_clusters,
        "noise_pct": noise_pct,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "bss_tss_ratio": ratio,
    }


def compute_fuzzy_indices(membership: np.ndarray) -> dict[str, float]:
    """Hitung Partition Entropy Index (PEI), Partition Coefficient (PCI), dan MPC (Bab 6)."""
    U = np.asarray(membership, dtype=float)
    n, k = U.shape
    u_safe = np.clip(U, 1e-12, 1.0)
    pei = float(-np.sum(u_safe * np.log(u_safe)) / n)
    pci = float(np.sum(U ** 2) / n)
    mpc = float(1.0 - (k / (k - 1)) * (1.0 - pci)) if k > 1 else float("nan")
    return {"PEI": pei, "PCI": pci, "MPC": mpc}


def align_cluster_labels(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    sort_by: str = "ipm",
    ascending: bool = True,
) -> np.ndarray:
    """Urutkan nomor label cluster (1..K) secara konsisten berdasar rata-rata indikator acuan."""
    lab = np.asarray(labels).copy()
    valid_ids = sorted(c for c in np.unique(lab) if c != -1)
    if not valid_ids:
        return lab

    means = {
        c: float(df_clean.loc[lab == c, sort_by].mean())
        for c in valid_ids
    }
    ordered = sorted(valid_ids, key=lambda c: means[c], reverse=not ascending)
    mapping = {old_c: new_c for new_c, old_c in enumerate(ordered, start=1)}
    return np.array([mapping[c] if c in mapping else -1 for c in lab], dtype=int)


def align_fuzzy_matrix_columns(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    matrix: np.ndarray | None,
    sort_by: str = "ipm",
    ascending: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Selaraskan urutan kolom matriks membership/typicality agar Cluster 1..K bermakna konsisten."""
    lab = np.asarray(labels).copy()
    valid_ids = sorted(c for c in np.unique(lab) if c != -1)
    if not valid_ids or matrix is None:
        return align_cluster_labels(df_clean, lab, sort_by=sort_by, ascending=ascending), matrix

    k_total = matrix.shape[1]
    means = {c: float(df_clean.loc[lab == c, sort_by].mean()) for c in valid_ids}
    ordered = sorted(valid_ids, key=lambda c: means[c], reverse=not ascending)
    unused = [c for c in range(1, k_total + 1) if c not in ordered]
    col_order = [c - 1 for c in ordered + unused]
    aligned_mat = matrix[:, col_order]
    aligned_lab = np.argmax(aligned_mat, axis=1) + 1
    return aligned_lab, aligned_mat


def build_cluster_profile(
    df_clean: pd.DataFrame,
    labels: np.ndarray,
    columns: list[str] = ALL_NUMERIC_COLUMNS,
) -> pd.DataFrame:
    """Buat tabel profil rata-rata variabel asli per cluster (memisahkan noise -1 bila ada)."""
    tmp = df_clean.copy()
    tmp["cluster"] = labels
    profile = tmp.groupby("cluster")[columns].mean()
    profile.insert(0, "n_wilayah", tmp.groupby("cluster").size())
    profile.insert(1, "persen_wilayah", (profile["n_wilayah"] / len(tmp) * 100).round(2))
    return profile.round(3)


def summarize_transitional_regions(
    df_clean: pd.DataFrame,
    mu_fcm: np.ndarray,
    t_pcm: np.ndarray,
    labels_fcm: np.ndarray,
    labels_dbscan: np.ndarray,
    top_n: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identifikasi wilayah paling transisional (ambiguitas FCM tinggi) dan paling atipikal (PCM rendah)."""
    sorted_u = np.sort(mu_fcm, axis=1)
    max_u = sorted_u[:, -1]
    margin_u = sorted_u[:, -1] - sorted_u[:, -2] if mu_fcm.shape[1] >= 2 else max_u
    max_t = np.max(t_pcm, axis=1)

    summary = df_clean[["kab_kota", "provinsi"] + FEATURE_COLUMNS + ["ipm", "jumlah_penduduk_miskin"]].copy()
    summary["cluster_fcm"] = labels_fcm
    summary["max_membership_fcm"] = np.round(max_u, 4)
    summary["margin_top2_fcm"] = np.round(margin_u, 4)
    summary["max_typicality_pcm"] = np.round(max_t, 4)
    summary["cluster_dbscan"] = labels_dbscan

    for j in range(mu_fcm.shape[1]):
        summary[f"U_C{j + 1}"] = np.round(mu_fcm[:, j], 4)

    transitional = summary.sort_values("margin_top2_fcm", ascending=True).head(top_n).reset_index(drop=True)
    atypical = summary.sort_values("max_typicality_pcm", ascending=True).head(top_n).reset_index(drop=True)
    return transitional, atypical
