"""Orkestrator Fase 3: komparasi lintas paradigma clustering, uji sensitivitas, dan profiling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ALL_NUMERIC_COLUMNS, FEATURE_COLUMNS, PROCESSED_DATA_DIR, RANDOM_STATE
from src.evaluation import (
    align_cluster_labels,
    align_fuzzy_matrix_columns,
    build_cluster_profile,
    compute_fuzzy_indices,
    compute_hard_metrics,
    summarize_transitional_regions,
)
from src.modeling import (
    compute_k_distances,
    compute_pca_2d,
    run_dbscan,
    run_fcm,
    run_fpcm,
    run_hierarchical,
    run_kmeans,
    run_multistage_dbscan_kmeans,
    run_optics,
    run_pcm,
)

DEFAULT_K = 3
DEFAULT_W = 1.2
DEFAULT_TA = 1.8
DEFAULT_KA = 1.2
DEFAULT_EPS = 1.3
DEFAULT_MIN_SAMPLES = 5


def run_k_sweep(Xz: np.ndarray, k_values: range = range(2, 7)) -> pd.DataFrame:
    """Evaluasi sensitivitas jumlah cluster K untuk K-Means dan Agglomerative Ward."""
    rows: list[dict[str, object]] = []
    for k in k_values:
        lkm, inertia, _ = run_kmeans(Xz, n_clusters=k, random_state=RANDOM_STATE)
        mkm = compute_hard_metrics(Xz, lkm)
        rows.append({"Metode": "K-Means", "K": k, "Inertia": inertia, **mkm})

        lhc, _, _ = run_hierarchical(Xz, n_clusters=k, linkage_method="ward")
        mhc = compute_hard_metrics(Xz, lhc)
        rows.append({"Metode": "Agglomerative (Ward)", "K": k, "Inertia": np.nan, **mhc})
    return pd.DataFrame(rows)


def run_dbscan_sweep(
    Xz: np.ndarray,
    eps_values: list[float] | None = None,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> pd.DataFrame:
    """Evaluasi sensitivitas parameter epsilon pada DBSCAN."""
    if eps_values is None:
        eps_values = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    rows: list[dict[str, object]] = []
    for eps in eps_values:
        labels, _ = run_dbscan(Xz, eps=eps, min_samples=min_samples)
        metrics = compute_hard_metrics(Xz, labels)
        rows.append({"eps": eps, "min_samples": min_samples, **metrics})
    return pd.DataFrame(rows)


def run_fcm_w_sweep(
    Xz: np.ndarray,
    n_clusters: int = DEFAULT_K,
    w_values: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluasi sensitivitas fuzzifier w pada Fuzzy C-Means."""
    if w_values is None:
        w_values = [1.2, 1.4, 1.5, 1.6, 1.8, 2.0]
    rows: list[dict[str, object]] = []
    for w in w_values:
        res = run_fcm(Xz, n_clusters=n_clusters, w=w, random_state=RANDOM_STATE)
        assert res.membership is not None
        fi = compute_fuzzy_indices(res.membership)
        hm = compute_hard_metrics(Xz, res.labels)
        rows.append(
            {
                "K": n_clusters,
                "w": w,
                "n_iter": res.n_iter,
                "objective": float(res.objective_history[-1]),
                **fi,
                "silhouette_argmax": hm["silhouette"],
                "davies_bouldin_argmax": hm["davies_bouldin"],
            }
        )
    return pd.DataFrame(rows)


def run_full_modeling_pipeline(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, object]:
    """Jalankan seluruh model pembanding & utama, lalu simpan hasil terstruktur ke data/processed."""
    df_clean = pd.read_csv(processed_dir / "kabkot_2025_clean.csv")
    df_scaled = pd.read_csv(processed_dir / "kabkot_2025_scaled.csv")
    Xz = df_scaled[[f"z_{c}" for c in FEATURE_COLUMNS]].to_numpy(dtype=float)

    # 1. PCA 2D untuk visualisasi & k-distance untuk DBSCAN
    Xp, pca_var_ratio = compute_pca_2d(Xz)
    k_dist = compute_k_distances(Xz, min_samples=DEFAULT_MIN_SAMPLES)

    # 2. Parameter sweeps
    df_sweep_k = run_k_sweep(Xz)
    df_sweep_db = run_dbscan_sweep(Xz)
    df_sweep_w = run_fcm_w_sweep(Xz, n_clusters=DEFAULT_K)

    # 3. Model utama & pembanding pada konfigurasi terpilih (K=3, w=1.2, eps=1.3)
    labels_km, inertia_km, time_km = run_kmeans(Xz, n_clusters=DEFAULT_K)
    labels_km = align_cluster_labels(df_clean, labels_km, sort_by="ipm", ascending=True)

    labels_hc, Z_ward, time_hc = run_hierarchical(Xz, n_clusters=DEFAULT_K, linkage_method="ward")
    labels_hc = align_cluster_labels(df_clean, labels_hc, sort_by="ipm", ascending=True)

    labels_db10, time_db10 = run_dbscan(Xz, eps=1.0, min_samples=DEFAULT_MIN_SAMPLES)
    labels_db13, time_db13 = run_dbscan(Xz, eps=DEFAULT_EPS, min_samples=DEFAULT_MIN_SAMPLES)
    labels_opt, reachability, ordering, time_opt = run_optics(
        Xz, min_samples=DEFAULT_MIN_SAMPLES, xi=0.05, min_cluster_size=0.05
    )
    labels_ms = run_multistage_dbscan_kmeans(Xz, labels_db13, noise_k=2)

    # Fuzzy / Possibilistic (FCM -> PCM -> FPCM)
    res_fcm = run_fcm(Xz, n_clusters=DEFAULT_K, w=DEFAULT_W)
    labels_fcm, mu_fcm = align_fuzzy_matrix_columns(
        df_clean, res_fcm.labels, res_fcm.membership, sort_by="ipm", ascending=True
    )

    res_pcm = run_pcm(
        Xz,
        u_init=res_fcm.membership,
        v_init=res_fcm.centroids,
        w=DEFAULT_W,
        ka=DEFAULT_KA,
    )
    labels_pcm, t_pcm = align_fuzzy_matrix_columns(
        df_clean, res_pcm.labels, res_pcm.typicality, sort_by="ipm", ascending=True
    )

    res_fpcm = run_fpcm(Xz, n_clusters=DEFAULT_K, w=DEFAULT_W, ta=DEFAULT_TA)
    labels_fpcm, mu_fpcm = align_fuzzy_matrix_columns(
        df_clean, res_fpcm.labels, res_fpcm.membership, sort_by="ipm", ascending=True
    )

    # 4. Tabel evaluasi terpisah sesuai jenis paradigma
    hard_models = [
        ("K-Means (K=3)", labels_km, time_km),
        ("Agglomerative Ward (K=3)", labels_hc, time_hc),
        ("DBSCAN (eps=1.0, minPts=5)", labels_db10, time_db10),
        ("DBSCAN (eps=1.3, minPts=5)", labels_db13, time_db13),
        ("OPTICS (minPts=5, mcs=5%)", labels_opt, time_opt),
        ("Multistage (DB1.3 -> KM)", labels_ms, time_db13),
        ("FCM (argmax, K=3, w=1.2)", labels_fcm, res_fcm.elapsed_sec),
        ("FPCM (argmax, K=3, w=1.2)", labels_fpcm, res_fpcm.elapsed_sec),
    ]
    comp_hard_rows = []
    for name, lab, elapsed in hard_models:
        m = compute_hard_metrics(Xz, lab)
        comp_hard_rows.append({"Metode": name, "Waktu_detik": round(elapsed, 4), **m})
    df_comp_hard = pd.DataFrame(comp_hard_rows)

    fuzzy_rows = []
    for name, res, lab, mat in [
        ("FCM (K=3, w=1.2)", res_fcm, labels_fcm, mu_fcm),
        ("PCM (K=3, w=1.2, Ka=1.2)", res_pcm, labels_pcm, None),
        ("FPCM (K=3, w=1.2, ta=1.8)", res_fpcm, labels_fpcm, mu_fpcm),
    ]:
        fi = compute_fuzzy_indices(mat) if mat is not None else {"PEI": np.nan, "PCI": np.nan, "MPC": np.nan}
        hm = compute_hard_metrics(Xz, lab)
        fuzzy_rows.append(
            {
                "Metode": name,
                "Iterasi": res.n_iter,
                "Waktu_detik": round(res.elapsed_sec, 4),
                "Objective_Akhir": round(float(res.objective_history[-1]), 3),
                **fi,
                "Cluster_Argmax": hm["n_clusters"],
                "Silhouette_Argmax": hm["silhouette"],
                "DB_Index_Argmax": hm["davies_bouldin"],
            }
        )
    df_comp_fuzzy = pd.DataFrame(fuzzy_rows)

    # 5. Profil cluster FCM (utama) & K-Means serta identifikasi wilayah transisional/atipikal
    profile_fcm = build_cluster_profile(df_clean, labels_fcm, ALL_NUMERIC_COLUMNS)
    profile_km = build_cluster_profile(df_clean, labels_km, ALL_NUMERIC_COLUMNS)
    df_transitional, df_atypical = summarize_transitional_regions(
        df_clean, mu_fcm, t_pcm, labels_fcm, labels_db13, top_n=15
    )

    # 6. Simpan dataset hasil pengelompokan terpadu
    df_clustered = df_clean.copy()
    df_clustered["pca_1"] = np.round(Xp[:, 0], 5)
    df_clustered["pca_2"] = np.round(Xp[:, 1], 5)
    df_clustered["cluster_kmeans"] = labels_km
    df_clustered["cluster_ward"] = labels_hc
    df_clustered["cluster_dbscan_13"] = labels_db13
    df_clustered["cluster_fcm"] = labels_fcm
    df_clustered["cluster_pcm"] = labels_pcm
    df_clustered["cluster_fpcm"] = labels_fpcm
    for j in range(DEFAULT_K):
        df_clustered[f"fcm_u{j + 1}"] = np.round(mu_fcm[:, j], 6)
        df_clustered[f"pcm_t{j + 1}"] = np.round(t_pcm[:, j], 6)
    df_clustered["fcm_max_u"] = np.round(np.max(mu_fcm, axis=1), 6)
    df_clustered["pcm_max_t"] = np.round(np.max(t_pcm, axis=1), 6)

    # Simpan semua output CSV/JSON terverifikasi
    df_clustered.to_csv(processed_dir / "kabkot_2025_clustered.csv", index=False)
    df_sweep_k.to_csv(processed_dir / "sweep_k.csv", index=False)
    df_sweep_db.to_csv(processed_dir / "sweep_dbscan.csv", index=False)
    df_sweep_w.to_csv(processed_dir / "sweep_fcm_w.csv", index=False)
    df_comp_hard.to_csv(processed_dir / "comparison_hard_density.csv", index=False)
    df_comp_fuzzy.to_csv(processed_dir / "comparison_fuzzy.csv", index=False)
    profile_fcm.to_csv(processed_dir / "cluster_profiles_fcm.csv")
    profile_km.to_csv(processed_dir / "cluster_profiles_kmeans.csv")
    df_transitional.to_csv(processed_dir / "transitional_regions.csv", index=False)
    df_atypical.to_csv(processed_dir / "atypical_regions.csv", index=False)

    # Simpan artefak numerik untuk plotting ulang tanpa hitung ulang (reachability, linkage, obj history)
    np.savez(
        processed_dir / "model_curves.npz",
        k_dist=k_dist,
        reachability=reachability,
        ordering=ordering,
        linkage_ward=Z_ward,
        fcm_obj=res_fcm.objective_history,
        pcm_obj=res_pcm.objective_history,
        fpcm_obj=res_fpcm.objective_history,
        pca_var_ratio=pca_var_ratio,
    )

    summary_json = {
        "config": {
            "K": DEFAULT_K,
            "w": DEFAULT_W,
            "ta": DEFAULT_TA,
            "ka": DEFAULT_KA,
            "dbscan_eps": DEFAULT_EPS,
            "dbscan_min_samples": DEFAULT_MIN_SAMPLES,
            "random_state": RANDOM_STATE,
        },
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca_var_ratio],
        "pca_total_variance_2d": round(float(np.sum(pca_var_ratio)), 4),
        "kmeans_inertia_k3": round(inertia_km, 3),
        "agreement_kmeans_vs_fcm_pct": round(float(np.mean(labels_km == labels_fcm) * 100), 2),
        "agreement_fcm_vs_fpcm_pct": round(float(np.mean(labels_fcm == labels_fpcm) * 100), 2),
        "dbscan_13_noise_count": int(np.sum(labels_db13 == -1)),
        "fcm_ambiguous_lt_065_count": int(np.sum(np.max(mu_fcm, axis=1) < 0.65)),
    }
    (processed_dir / "modeling_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_json


if __name__ == "__main__":
    out = run_full_modeling_pipeline()
    print(json.dumps(out, indent=2))
