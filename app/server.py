"""Server FastAPI untuk Interactive Statistical Analytics Dashboard (Luaran 1)."""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.config import (
    ALL_NUMERIC_COLUMNS,
    COLUMN_LABELS,
    COLUMN_UNITS,
    FEATURE_COLUMNS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
)
from src.evaluation import (
    align_cluster_labels,
    align_fuzzy_matrix_columns,
    build_cluster_profile,
    compute_fuzzy_indices,
    compute_hard_metrics,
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

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="NusaTipologi 2025 — Tipologi 514 Kabupaten/Kota",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _clean_nan(obj: Any) -> Any:
    """Konversi NaN/Inf/NumPy scalar secara rekursif agar aman diserialisasi ke JSON."""
    if isinstance(obj, dict):
        return {k: _clean_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nan(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    return obj


@lru_cache(maxsize=1)
def _load_base_state() -> dict[str, Any]:
    """Muat dataset bersih, fitur terstandardisasi, dan hasil sweep statis sekali saat startup."""
    df_clean = pd.read_csv(PROCESSED_DATA_DIR / "kabkot_2025_clean.csv")
    df_scaled = pd.read_csv(PROCESSED_DATA_DIR / "kabkot_2025_scaled.csv")
    Xz = df_scaled[[f"z_{c}" for c in FEATURE_COLUMNS]].to_numpy(dtype=float)
    Xp, pca_var = compute_pca_2d(Xz)

    audit_summary = json.loads((PROCESSED_DATA_DIR / "audit_summary.json").read_text(encoding="utf-8"))
    modeling_summary = json.loads((PROCESSED_DATA_DIR / "modeling_summary.json").read_text(encoding="utf-8"))
    sweep_k = pd.read_csv(PROCESSED_DATA_DIR / "sweep_k.csv")
    sweep_db = pd.read_csv(PROCESSED_DATA_DIR / "sweep_dbscan.csv")
    sweep_w = pd.read_csv(PROCESSED_DATA_DIR / "sweep_fcm_w.csv")
    comp_hard = pd.read_csv(PROCESSED_DATA_DIR / "comparison_hard_density.csv")
    comp_fuzzy = pd.read_csv(PROCESSED_DATA_DIR / "comparison_fuzzy.csv")
    curves = np.load(PROCESSED_DATA_DIR / "model_curves.npz")

    return {
        "df_clean": df_clean,
        "df_scaled": df_scaled,
        "Xz": Xz,
        "Xp": Xp,
        "pca_var": pca_var,
        "audit_summary": audit_summary,
        "modeling_summary": modeling_summary,
        "sweep_k": sweep_k.to_dict(orient="records"),
        "sweep_db": sweep_db.to_dict(orient="records"),
        "sweep_w": sweep_w.to_dict(orient="records"),
        "comp_hard": comp_hard.to_dict(orient="records"),
        "comp_fuzzy": comp_fuzzy.to_dict(orient="records"),
        "curves": {
            "k_dist": np.round(curves["k_dist"], 4).tolist(),
            "reachability": [
                None if not np.isfinite(x) else round(float(x), 4)
                for x in curves["reachability"]
            ],
            "fcm_obj": np.round(curves["fcm_obj"], 3).tolist(),
            "pcm_obj": np.round(curves["pcm_obj"], 3).tolist(),
            "fpcm_obj": np.round(curves["fpcm_obj"], 3).tolist(),
        },
    }


def _compute_dynamic_analysis(
    method: str,
    k: int,
    w: float,
    eps: float,
    min_samples: int,
) -> dict[str, Any]:
    """Jalankan analisis real-time melalui fungsi src/ sesuai parameter pilihan user."""
    state = _load_base_state()
    df_clean: pd.DataFrame = state["df_clean"]
    df_scaled: pd.DataFrame = state["df_scaled"]
    Xz: np.ndarray = state["Xz"]
    Xp: np.ndarray = state["Xp"]

    # Selalu hitung FCM & PCM & DBSCAN pada parameter aktif agar badge transisional/noise tetap informatif
    res_fcm = run_fcm(Xz, n_clusters=k, w=w, random_state=RANDOM_STATE)
    labels_fcm, mu_fcm = align_fuzzy_matrix_columns(
        df_clean, res_fcm.labels, res_fcm.membership, sort_by="ipm", ascending=True
    )
    res_pcm = run_pcm(Xz, u_init=res_fcm.membership, v_init=res_fcm.centroids, w=w, ka=1.2)
    labels_pcm, t_pcm = align_fuzzy_matrix_columns(
        df_clean, res_pcm.labels, res_pcm.typicality, sort_by="ipm", ascending=True
    )
    labels_db, _ = run_dbscan(Xz, eps=eps, min_samples=min_samples)

    # Hitung metode pembanding pada (k, w, eps, min_samples) saat ini untuk panel validasi
    labels_km, inertia_km, _ = run_kmeans(Xz, n_clusters=k, random_state=RANDOM_STATE)
    labels_km = align_cluster_labels(df_clean, labels_km, sort_by="ipm", ascending=True)

    labels_ward, _, _ = run_hierarchical(Xz, n_clusters=k, linkage_method="ward")
    labels_ward = align_cluster_labels(df_clean, labels_ward, sort_by="ipm", ascending=True)

    res_fpcm = run_fpcm(Xz, n_clusters=k, w=w, ta=1.8, random_state=RANDOM_STATE)
    labels_fpcm, mu_fpcm = align_fuzzy_matrix_columns(
        df_clean, res_fpcm.labels, res_fpcm.membership, sort_by="ipm", ascending=True
    )

    labels_opt, _, _, _ = run_optics(Xz, min_samples=min_samples, xi=0.05, min_cluster_size=0.05)
    labels_ms = run_multistage_dbscan_kmeans(Xz, labels_db, noise_k=2, random_state=RANDOM_STATE)

    method_map = {
        "fcm": ("FCM (Fuzzy C-Means)", labels_fcm, res_fcm.n_iter, res_fcm.objective_history.tolist(), mu_fcm),
        "fpcm": ("FPCM (Fuzzy Possibilistic)", labels_fpcm, res_fpcm.n_iter, res_fpcm.objective_history.tolist(), mu_fpcm),
        "pcm": ("PCM (Possibilistic C-Means)", labels_pcm, res_pcm.n_iter, res_pcm.objective_history.tolist(), None),
        "kmeans": ("K-Means (Baseline)", labels_km, None, [], None),
        "ward": ("Agglomerative (Ward)", labels_ward, None, [], None),
        "dbscan": ("DBSCAN (Density-Based)", labels_db, None, [], None),
        "optics": ("OPTICS (Varying Density)", labels_opt, None, [], None),
        "multistage": ("Multistage (DBSCAN -> K-Means)", labels_ms, None, [], None),
    }
    if method not in method_map:
        raise HTTPException(status_code=400, detail=f"Metode tidak dikenal: {method}")

    method_label, active_labels, n_iter, obj_hist, active_u = method_map[method]
    hard_metrics = compute_hard_metrics(Xz, active_labels)
    fuzzy_metrics = compute_fuzzy_indices(active_u) if active_u is not None else {"PEI": None, "PCI": None, "MPC": None}

    # Bar perbandingan lintas metode pada parameter K, w, eps saat ini
    validation_bars = []
    for m_name, m_lab in [
        (f"K-Means (K={k})", labels_km),
        (f"FCM (K={k}, w={w:.1f})", labels_fcm),
        (f"FPCM (K={k}, w={w:.1f})", labels_fpcm),
        (f"Ward (K={k})", labels_ward),
        (f"DBSCAN (eps={eps:.1f})", labels_db),
        ("Multistage (DB -> KM)", labels_ms),
    ]:
        hm = compute_hard_metrics(Xz, m_lab)
        validation_bars.append({"label": m_name, **hm})

    # Profil cluster (rata-rata satuan asli & Z-score) berdasar metode aktif
    profile_orig = build_cluster_profile(df_clean, active_labels, ALL_NUMERIC_COLUMNS).reset_index()

    df_z = df_scaled[[f"z_{c}" for c in FEATURE_COLUMNS]].copy()
    df_z.columns = FEATURE_COLUMNS
    df_z["ipm"] = (df_clean["ipm"] - df_clean["ipm"].mean()) / df_clean["ipm"].std(ddof=0)
    df_z["cluster"] = active_labels
    profile_z = df_z.groupby("cluster").mean().round(4).reset_index()

    # Gabungkan baris per wilayah
    max_u_fcm = np.max(mu_fcm, axis=1)
    max_t_pcm = np.max(t_pcm, axis=1)
    sorted_u = np.sort(mu_fcm, axis=1)
    margin_u = sorted_u[:, -1] - sorted_u[:, -2] if mu_fcm.shape[1] >= 2 else sorted_u[:, -1]

    records = []
    for idx, row in df_clean.iterrows():
        rec = {
            "kab_kota": row["kab_kota"],
            "provinsi": row["provinsi"],
            "pca_1": round(float(Xp[idx, 0]), 4),
            "pca_2": round(float(Xp[idx, 1]), 4),
            "cluster_active": int(active_labels[idx]),
            "cluster_fcm": int(labels_fcm[idx]),
            "cluster_dbscan": int(labels_db[idx]),
            "max_u_fcm": round(float(max_u_fcm[idx]), 4),
            "margin_u_fcm": round(float(margin_u[idx]), 4),
            "max_t_pcm": round(float(max_t_pcm[idx]), 4),
            "is_transitional": bool(max_u_fcm[idx] < 0.65),
            "is_noise": bool(labels_db[idx] == -1),
            "u_vector": [round(float(v), 4) for v in mu_fcm[idx]],
            "t_vector": [round(float(v), 4) for v in t_pcm[idx]],
            "z_features": {c: round(float(df_scaled.loc[idx, f"z_{c}"]), 4) for c in FEATURE_COLUMNS},
        }
        for col in ALL_NUMERIC_COLUMNS:
            rec[col] = round(float(row[col]), 3)
        records.append(rec)

    k_dist_current = compute_k_distances(Xz, min_samples=min_samples)

    return _clean_nan(
        {
            "params": {
                "method": method,
                "method_label": method_label,
                "k": k,
                "w": w,
                "eps": eps,
                "min_samples": min_samples,
            },
            "summary": {
                "n_total": int(len(df_clean)),
                "n_provinces": int(df_clean["provinsi"].nunique()),
                "n_clusters": hard_metrics["n_clusters"],
                "noise_pct": hard_metrics["noise_pct"],
                "silhouette": hard_metrics["silhouette"],
                "davies_bouldin": hard_metrics["davies_bouldin"],
                "bss_tss_ratio": hard_metrics["bss_tss_ratio"],
                "fuzzy_indices": fuzzy_metrics,
                "n_iter": n_iter,
                "objective_history": [round(float(x), 3) for x in obj_hist],
                "n_transitional": int(np.sum(max_u_fcm < 0.65)),
                "n_dbscan_noise": int(np.sum(labels_db == -1)),
                "agreement_kmeans_fcm_pct": round(float(np.mean(labels_km == labels_fcm) * 100), 2),
                "kmeans_inertia": round(inertia_km, 2),
            },
            "validation_bars": validation_bars,
            "k_dist": np.round(k_dist_current, 4).tolist(),
            "profiles_orig": profile_orig.to_dict(orient="records"),
            "profiles_z": profile_z.to_dict(orient="records"),
            "regions": records,
        }
    )


@app.get("/")
def serve_index() -> FileResponse:
    """Sajikan halaman utama dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/bootstrap")
def get_bootstrap() -> dict[str, Any]:
    """Kirim metadata statis, hasil audit EDA, kurva benchmark, dan daftar provinsi."""
    state = _load_base_state()
    df_clean: pd.DataFrame = state["df_clean"]
    provinces = sorted(df_clean["provinsi"].unique().tolist())

    # Korelasi 8 variabel untuk Tab 2 (6 fitur jarak + P1 & IPM konteks)
    corr_cols = FEATURE_COLUMNS + ["p1_kedalaman_miskin", "ipm"]
    corr_matrix = df_clean[corr_cols].corr(method="pearson").round(4)

    return _clean_nan(
        {
            "provinces": provinces,
            "feature_columns": FEATURE_COLUMNS,
            "all_numeric_columns": ALL_NUMERIC_COLUMNS,
            "column_labels": COLUMN_LABELS,
            "column_units": COLUMN_UNITS,
            "pca_var_ratio": [round(float(x), 4) for x in state["pca_var"]],
            "audit_summary": state["audit_summary"],
            "modeling_summary": state["modeling_summary"],
            "correlation_8vars": {
                "columns": corr_cols,
                "matrix": corr_matrix.values.tolist(),
            },
            "sweep_k": state["sweep_k"],
            "sweep_db": state["sweep_db"],
            "sweep_w": state["sweep_w"],
            "comp_hard": state["comp_hard"],
            "comp_fuzzy": state["comp_fuzzy"],
            "curves": state["curves"],
        }
    )


@app.get("/api/analyze")
def get_analyze(
    method: str = Query("fcm"),
    k: int = Query(3, ge=2, le=6),
    w: float = Query(1.2, ge=1.1, le=2.5),
    eps: float = Query(1.3, ge=0.6, le=2.5),
    min_samples: int = Query(5, ge=3, le=10),
    province: str = Query("ALL"),
    status: str = Query("all"),
) -> dict[str, Any]:
    """Hitung dan kembalikan hasil clustering real-time sesuai parameter dan filter."""
    payload = _compute_dynamic_analysis(method=method, k=k, w=round(w, 2), eps=round(eps, 2), min_samples=min_samples)

    regions = payload["regions"]
    if province != "ALL":
        regions = [r for r in regions if r["provinsi"] == province]
    if status == "transitional":
        regions = [r for r in regions if r["is_transitional"]]
    elif status == "noise":
        regions = [r for r in regions if r["is_noise"]]

    payload["filtered_regions"] = regions
    payload["filter_meta"] = {
        "province": province,
        "status": status,
        "filtered_count": len(regions),
    }
    return payload


@app.get("/api/export")
def export_csv(
    method: str = Query("fcm"),
    k: int = Query(3, ge=2, le=6),
    w: float = Query(1.2, ge=1.1, le=2.5),
    eps: float = Query(1.3, ge=0.6, le=2.5),
    min_samples: int = Query(5, ge=3, le=10),
    province: str = Query("ALL"),
    status: str = Query("all"),
) -> StreamingResponse:
    """Ekspor tabel wilayah hasil clustering aktif menjadi file CSV siap unduh."""
    data = get_analyze(
        method=method,
        k=k,
        w=w,
        eps=eps,
        min_samples=min_samples,
        province=province,
        status=status,
    )
    rows = data["filtered_regions"]
    export_cols = [
        "kab_kota",
        "provinsi",
        "cluster_active",
        "cluster_fcm",
        "cluster_dbscan",
        "max_u_fcm",
        "max_t_pcm",
        "is_transitional",
        "is_noise",
    ] + ALL_NUMERIC_COLUMNS
    df_out = pd.DataFrame([{c: r[c] for c in export_cols} for r in rows])

    buf = io.StringIO()
    df_out.to_csv(buf, index=False)
    buf.seek(0)
    filename = f"ast_clustering_{method}_k{k}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
