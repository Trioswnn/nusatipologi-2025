"""Konfigurasi terpusat (Single Source of Truth) untuk seluruh pipeline dan dashboard."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"

TARGET_YEAR = 2025
RANDOM_STATE = 42

# 6 fitur utama (2 per dimensi: Kemiskinan/Biaya Dasar, Pendidikan, Ketenagakerjaan)
# Dipilih setelah audit korelasi p0-p1 (r=0.9159) dan untuk bebas bias ukuran populasi/redundansi IPM
FEATURE_COLUMNS = [
    "p0_persen_miskin",
    "garis_kemiskinan",
    "rls_tahun",
    "hls_tahun",
    "tpt_persen",
    "tpak_perempuan",
]

# 6 variabel konteks/profil (tidak ikut perhitungan jarak clustering)
CONTEXT_COLUMNS = [
    "ipm",
    "p1_kedalaman_miskin",
    "p2_keparahan_miskin",
    "jumlah_penduduk_miskin",
    "tpak_laki",
    "pdrb_adhk_milyar",
]

ALL_NUMERIC_COLUMNS = FEATURE_COLUMNS + CONTEXT_COLUMNS

COLUMN_LABELS = {
    "p0_persen_miskin": "Persentase Penduduk Miskin (P0)",
    "p1_kedalaman_miskin": "Indeks Kedalaman Kemiskinan (P1)",
    "garis_kemiskinan": "Garis Kemiskinan",
    "rls_tahun": "Rata-rata Lama Sekolah (RLS)",
    "hls_tahun": "Harapan Lama Sekolah (HLS)",
    "tpt_persen": "Tingkat Pengangguran Terbuka (TPT)",
    "tpak_perempuan": "TPAK Perempuan",
    "ipm": "Indeks Pembangunan Manusia (IPM)",
    "p2_keparahan_miskin": "Indeks Keparahan Kemiskinan (P2)",
    "jumlah_penduduk_miskin": "Jumlah Penduduk Miskin",
    "tpak_laki": "TPAK Laki-laki",
    "pdrb_adhk_milyar": "PDRB AdHK Pengeluaran (2010=100)",
}

COLUMN_UNITS = {
    "p0_persen_miskin": "%",
    "p1_kedalaman_miskin": "Indeks",
    "garis_kemiskinan": "Rp/kapita/bulan",
    "rls_tahun": "Tahun",
    "hls_tahun": "Tahun",
    "tpt_persen": "%",
    "tpak_perempuan": "%",
    "ipm": "Indeks",
    "p2_keparahan_miskin": "Indeks",
    "jumlah_penduduk_miskin": "Ribu Jiwa",
    "tpak_laki": "%",
    "pdrb_adhk_milyar": "Miliar Rp",
}

# Normalisasi 7 perbedaan ejaan nama kabupaten/kota antar-tabel BPS
NAME_ALIASES = {
    "Kep. Seribu": "Kepulauan Seribu",
    "Kepulauan Seribu": "Kepulauan Seribu",
    "Kota Baru": "Kotabaru",
    "Kotabaru": "Kotabaru",
    "Kota Makasar": "Kota Makassar",
    "Kota Makassar": "Kota Makassar",
    "Maluku Tenggara Barat": "Kepulauan Tanimbar",
    "Maluku Tenggara Barat / Kepulauan Tanimbar": "Kepulauan Tanimbar",
    "Mamuju Utara": "Pasangkayu",
    "Mamuju Utara / Pasangkayu": "Pasangkayu",
    "Pangkajene Dan Kepulauan": "Pangkajene dan Kepulauan",
    "Pangkajene dan Kepulauan": "Pangkajene dan Kepulauan",
    "Toba Samosir": "Toba",
    "Toba Samosir / Toba": "Toba",
}

# Palet warna aksesibel dan netral (non-alarmist)
CLUSTER_PALETTE = [
    "#1B4F72",
    "#D35400",
    "#1E8449",
    "#7D3C98",
    "#B7950B",
    "#2874A6",
    "#884EA0",
]
NOISE_COLOR = "#7F8C8D"
