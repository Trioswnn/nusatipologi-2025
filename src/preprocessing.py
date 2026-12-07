"""Pipeline preprocessing, validasi kualitas data, EDA statistik, dan standardisasi."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    ALL_NUMERIC_COLUMNS,
    CONTEXT_COLUMNS,
    FEATURE_COLUMNS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TARGET_YEAR,
)
from src.data_loader import load_all_indicators


def validate_merged_dataset(df: pd.DataFrame) -> dict[str, object]:
    """Lakukan pemeriksaan integritas skema, kelengkapan, dan batas domain variabel."""
    n_rows = len(df)
    n_unique_kab = df["kab_kota"].nunique()
    n_provinces = df["provinsi"].nunique()
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = sum(missing_per_col.values())

    assert n_rows == 514, f"Ekspektasi 514 kab/kota, ditemukan {n_rows}"
    assert n_unique_kab == 514, f"Duplikasi nama kab/kota terdeteksi: {n_unique_kab}"
    assert total_missing == 0, f"Terdapat nilai hilang setelah penggabungan: {missing_per_col}"

    for pct_col in ["p0_persen_miskin", "tpt_persen", "tpak_perempuan", "tpak_laki"]:
        assert (df[pct_col] >= 0).all() and (df[pct_col] <= 100).all(), f"Nilai persentase di luar [0,100]: {pct_col}"

    for pos_col in ["garis_kemiskinan", "rls_tahun", "hls_tahun", "ipm", "pdrb_adhk_milyar"]:
        assert (df[pos_col] > 0).all(), f"Nilai harus positif pada: {pos_col}"

    return {
        "n_kab_kota": int(n_rows),
        "n_unique_kab_kota": int(n_unique_kab),
        "n_provinces": int(n_provinces),
        "total_missing": int(total_missing),
        "all_assertions_passed": True,
    }


def compute_eda_diagnostics(df: pd.DataFrame) -> dict[str, object]:
    """Hitung statistik deskriptif, skewness, korelasi fitur, dan flag outlier (tanpa menghapus)."""
    desc = df[ALL_NUMERIC_COLUMNS].describe().T
    desc["median"] = df[ALL_NUMERIC_COLUMNS].median()
    desc["iqr"] = desc["75%"] - desc["25%"]
    desc["skewness"] = df[ALL_NUMERIC_COLUMNS].skew()
    desc = desc[["count", "mean", "std", "min", "25%", "median", "75%", "max", "iqr", "skewness"]]

    corr_features = df[FEATURE_COLUMNS].corr(method="pearson")

    # Deteksi outlier eksploratif memakai Robust Z-Score (MAD) pada 7 fitur utama (tidak dihapus)
    outlier_summary: list[dict[str, object]] = []
    any_outlier_mask = pd.Series(False, index=df.index)
    for col in FEATURE_COLUMNS:
        med = float(df[col].median())
        mad = float((df[col] - med).abs().median())
        if mad > 0:
            rob_z = 0.6745 * (df[col] - med) / mad
            flag = rob_z.abs() > 3.5
        else:
            flag = pd.Series(False, index=df.index)
        any_outlier_mask = any_outlier_mask | flag
        flagged_names = df.loc[flag, "kab_kota"].tolist()
        outlier_summary.append(
            {
                "feature": col,
                "n_outliers_mad35": int(flag.sum()),
                "sample_regions": flagged_names[:10],
            }
        )

    return {
        "descriptive_stats": desc.round(4).to_dict(orient="index"),
        "feature_correlation": corr_features.round(4).to_dict(),
        "outlier_flags_mad35": outlier_summary,
        "total_regions_with_any_feature_outlier": int(any_outlier_mask.sum()),
        "regions_with_any_feature_outlier": df.loc[any_outlier_mask, ["kab_kota", "provinsi"]].to_dict(orient="records"),
    }


def standardize_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Lakukan standardisasi Z-score (mean=0, std=1) pada fitur clustering."""
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[FEATURE_COLUMNS])
    df_scaled = pd.DataFrame(
        scaled_values,
        columns=[f"z_{col}" for col in FEATURE_COLUMNS],
        index=df.index,
    )
    df_scaled.insert(0, "provinsi", df["provinsi"])
    df_scaled.insert(0, "kab_kota", df["kab_kota"])

    scaler_params = {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(FEATURE_COLUMNS, scaler.mean_, scaler.scale_)
    }
    return df_scaled, scaler_params


def run_preprocessing_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    target_year: int = TARGET_YEAR,
) -> dict[str, object]:
    """Jalankan seluruh pipeline Fase 2 dan simpan dataset bersih serta ringkasan audit."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    df_clean, load_audits = load_all_indicators(raw_dir=raw_dir, target_year=target_year)
    validation = validate_merged_dataset(df_clean)
    eda = compute_eda_diagnostics(df_clean)
    df_scaled, scaler_params = standardize_features(df_clean)

    clean_path = processed_dir / f"kabkot_{target_year}_clean.csv"
    scaled_path = processed_dir / f"kabkot_{target_year}_scaled.csv"
    audit_path = processed_dir / "audit_summary.json"

    df_clean.to_csv(clean_path, index=False)
    df_scaled.to_csv(scaled_path, index=False)

    summary = {
        "target_year": target_year,
        "feature_columns": FEATURE_COLUMNS,
        "context_columns": CONTEXT_COLUMNS,
        "validation": validation,
        "indicator_audits": load_audits,
        "eda": eda,
        "scaler_params": scaler_params,
        "outputs": {
            "clean_csv": str(clean_path.relative_to(processed_dir.parent.parent)),
            "scaled_csv": str(scaled_path.relative_to(processed_dir.parent.parent)),
        },
    }
    audit_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print("Validasi:", json.dumps(result["validation"], indent=2))
    print("Total wilayah dengan >=1 outlier fitur (MAD>3.5):", result["eda"]["total_regions_with_any_feature_outlier"])
