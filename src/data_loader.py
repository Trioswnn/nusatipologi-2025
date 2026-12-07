"""Pemuat dan penormalisasi dataset BPS dari data/raw dengan audit baris yang ketat."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import openpyxl
import pandas as pd

from src.config import NAME_ALIASES, RAW_DATA_DIR, TARGET_YEAR


@dataclass(frozen=True)
class RawIndicatorSpec:
    """Spesifikasi skema satu indikator pada file Excel BPS."""

    column_name: str
    filename: str
    header_row: int
    data_start_row: int
    group_row: Optional[int] = None
    group_label: Optional[str] = None
    has_province_headers: bool = True
    domain: str = ""


INDICATOR_SPECS: list[RawIndicatorSpec] = [
    RawIndicatorSpec(
        column_name="p0_persen_miskin",
        filename="Persentase Penduduk Miskin (P0) Menurut Kabupaten_Kota.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Kemiskinan",
    ),
    RawIndicatorSpec(
        column_name="p1_kedalaman_miskin",
        filename="Indeks Kedalaman Kemiskinan (P1) Menurut Kabupaten_Kota.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Kemiskinan",
    ),
    RawIndicatorSpec(
        column_name="p2_keparahan_miskin",
        filename="Indeks Keparahan Kemiskinan (P2) Menurut Kabupaten_Kota.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Kemiskinan",
    ),
    RawIndicatorSpec(
        column_name="garis_kemiskinan",
        filename="Garis Kemiskinan Menurut Kabupaten_Kota.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Kemiskinan",
    ),
    RawIndicatorSpec(
        column_name="jumlah_penduduk_miskin",
        filename="Jumlah Penduduk Miskin (Ribu Jiwa) Menurut Kabupaten_Kota.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Kemiskinan",
    ),
    RawIndicatorSpec(
        column_name="ipm",
        filename="[Metode Baru] Indeks Pembangunan Manusia (Umur Harapan Hidup Hasil Long Form SP2020).xlsx",
        header_row=1,
        data_start_row=2,
        domain="Pembangunan Manusia",
    ),
    RawIndicatorSpec(
        column_name="rls_tahun",
        filename="66_[Metode Baru] Rata-rata Lama Sekolah.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Pendidikan",
    ),
    RawIndicatorSpec(
        column_name="hls_tahun",
        filename="67_[Metode Baru] Harapan Lama Sekolah.xlsx",
        header_row=1,
        data_start_row=2,
        domain="Pendidikan",
    ),
    RawIndicatorSpec(
        column_name="tpt_persen",
        filename="Tingkat Pengangguran Terbuka menurut Jenis Kelamin dan Kabupaten_Kota.xlsx",
        header_row=2,
        data_start_row=3,
        group_row=1,
        group_label="Jumlah",
        domain="Ketenagakerjaan",
    ),
    RawIndicatorSpec(
        column_name="tpak_perempuan",
        filename="Tingkat Partisipasi Angkatan Kerja Menurut Jenis Kelamin.xlsx",
        header_row=2,
        data_start_row=3,
        group_row=1,
        group_label="Perempuan",
        domain="Ketenagakerjaan",
    ),
    RawIndicatorSpec(
        column_name="tpak_laki",
        filename="Tingkat Partisipasi Angkatan Kerja Menurut Jenis Kelamin.xlsx",
        header_row=2,
        data_start_row=3,
        group_row=1,
        group_label="Laki-laki",
        domain="Ketenagakerjaan",
    ),
    RawIndicatorSpec(
        column_name="pdrb_adhk_milyar",
        filename="[SERI 2010] PDRB Atas Dasar Harga Konstan (2010=100) Menurut Pengeluaran Kabupaten_Kota.xlsx",
        header_row=2,
        data_start_row=3,
        group_row=1,
        group_label="PDRB",
        has_province_headers=False,
        domain="Ekonomi Regional",
    ),
]


@dataclass
class IndicatorAudit:
    """Ringkasan audit pembacaan satu indikator dari file mentah BPS."""

    column_name: str
    filename: str
    domain: str
    total_sheet_rows: int
    aggregate_rows_skipped: int
    raw_kabkot_rows: int
    duplicate_rows_coalesced: int
    unique_kabkot_count: int
    missing_after_coalesce: int
    footer_notes: str


def _canonicalize_name(raw_name: str) -> str:
    """Bersihkan spasi berlebih dan petakan ejaan alternatif ke nama kanonik."""
    cleaned = " ".join(str(raw_name).strip().split())
    return NAME_ALIASES.get(cleaned, cleaned)


def _parse_numeric(value: object) -> Optional[float]:
    """Konversi sel BPS menjadi float; tandai '-', kosong, atau None sebagai None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in {"", "-", "None", "nan", "NaN"}:
        return None
    return float(text)


def _find_target_column(
    rows: list[tuple[object, ...]],
    spec: RawIndicatorSpec,
    target_year: int,
) -> int:
    """Temukan indeks kolom untuk tahun target (dan grup header jika bertingkat)."""
    header_vals = rows[spec.header_row]
    year_str = str(target_year)

    if spec.group_row is None:
        for idx, val in enumerate(header_vals):
            if val is not None and str(val).strip() == year_str:
                return idx
        raise ValueError(f"Tahun {year_str} tidak ditemukan pada {spec.filename}")

    group_vals = rows[spec.group_row]
    current_group: Optional[str] = None
    for idx, year_val in enumerate(header_vals):
        if idx < len(group_vals) and group_vals[idx] is not None:
            g_text = str(group_vals[idx]).strip()
            if g_text:
                current_group = g_text
        if (
            current_group == spec.group_label
            and year_val is not None
            and str(year_val).strip() == year_str
        ):
            return idx

    raise ValueError(
        f"Kolom ({spec.group_label}, {year_str}) tidak ditemukan pada {spec.filename}"
    )


def load_single_indicator(
    spec: RawIndicatorSpec,
    raw_dir: Path = RAW_DATA_DIR,
    target_year: int = TARGET_YEAR,
) -> tuple[pd.DataFrame, IndicatorAudit]:
    """Muat satu indikator BPS level kabupaten/kota dan lakukan rekonsiliasi duplikat."""
    file_path = raw_dir / spec.filename
    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = [tuple(r) for r in ws.iter_rows(values_only=True)]
    finally:
        wb.close()

    col_idx = _find_target_column(rows, spec, target_year)

    agg_skipped = 0
    raw_kabkot_rows = 0
    notes_list: list[str] = []
    records: dict[str, dict[str, object]] = {}
    coalesced_count = 0
    current_province: Optional[str] = None

    for row in rows[spec.data_start_row :]:
        if not row or row[0] is None:
            continue
        raw_label = str(row[0]).strip()
        if not raw_label:
            continue
        lower_label = raw_label.lower()
        if lower_label.startswith("catatan") or lower_label.startswith("sumber"):
            note_parts = [str(x).strip() for x in row[1:] if x is not None and str(x).strip()]
            if note_parts:
                notes_list.append(" | ".join(note_parts))
            continue

        # Baris agregat provinsi / INDONESIA pada tabel BPS bertipe huruf kapital seluruhnya
        if spec.has_province_headers and raw_label == raw_label.upper():
            agg_skipped += 1
            if raw_label != "INDONESIA":
                current_province = raw_label.title()
            continue

        raw_kabkot_rows += 1
        kab_kota = _canonicalize_name(raw_label)
        raw_val = row[col_idx] if col_idx < len(row) else None
        num_val = _parse_numeric(raw_val)

        if kab_kota not in records:
            records[kab_kota] = {
                "kab_kota": kab_kota,
                "provinsi_src": current_province,
                spec.column_name: num_val,
            }
        else:
            coalesced_count += 1
            existing_val = records[kab_kota][spec.column_name]
            # Utamakan baris yang memiliki angka valid (kasus pemekaran 4 provinsi Papua)
            if existing_val is None and num_val is not None:
                records[kab_kota][spec.column_name] = num_val
                records[kab_kota]["provinsi_src"] = current_province

    df = pd.DataFrame(list(records.values()))
    missing_count = int(df[spec.column_name].isna().sum())

    audit = IndicatorAudit(
        column_name=spec.column_name,
        filename=spec.filename,
        domain=spec.domain,
        total_sheet_rows=len(rows),
        aggregate_rows_skipped=agg_skipped,
        raw_kabkot_rows=raw_kabkot_rows,
        duplicate_rows_coalesced=coalesced_count,
        unique_kabkot_count=len(df),
        missing_after_coalesce=missing_count,
        footer_notes=" ; ".join(notes_list)[:400],
    )
    return df, audit


def load_all_indicators(
    raw_dir: Path = RAW_DATA_DIR,
    target_year: int = TARGET_YEAR,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Gabungkan seluruh 12 seri indikator BPS menjadi satu DataFrame terstruktur."""
    merged: Optional[pd.DataFrame] = None
    audits: list[dict[str, object]] = []

    for spec in INDICATOR_SPECS:
        df_ind, audit = load_single_indicator(spec, raw_dir=raw_dir, target_year=target_year)
        audits.append(asdict(audit))

        # Gunakan kolom provinsi mutakhir dari tabel IPM (sudah memuat 38 provinsi termasuk Papua baru)
        if spec.column_name == "ipm":
            df_part = df_ind.rename(columns={"provinsi_src": "provinsi"})
        else:
            df_part = df_ind.drop(columns=["provinsi_src"])

        if merged is None:
            merged = df_part
        else:
            merged = merged.merge(df_part, on="kab_kota", how="outer", validate="one_to_one")

    assert merged is not None
    # Pindahkan kolom identitas ke depan
    id_cols = ["kab_kota", "provinsi"]
    other_cols = [c for c in merged.columns if c not in id_cols]
    merged = merged[id_cols + other_cols].sort_values(["provinsi", "kab_kota"]).reset_index(drop=True)
    return merged, audits
