# NusaTipologi 2025

Multi-dimensional socioeconomic clustering and interactive regional observatory for **514 Indonesian regencies and cities (*Kabupaten/Kota*) across 38 provinces (2025)**, built on official BPS RI statistical publications.

## Overview

Single-indicator rankings (such as poverty rate `P0` alone) often obscure absolute poverty burdens in densely populated regions (e.g., **Kab. Bogor** with `P0 = 6.26%` but `401.86k` residents in poverty vs **Kab. Supiori** with `P0 = 42.56%` and `9.47k`). **NusaTipologi 2025** groups all `514` regions across three balanced dimensions—**poverty & basic living cost, education, and labor market**—while explicitly identifying **21 transitional border regions** and **48 extreme/outlier regions**.

### Key Features
- **Single Source of Truth (`src/`):** Deterministic data reconciliation (`26` Papua province-expansion duplicates coalesced, `7` region name aliases normalized, `0` missing values), Z-score feature separation (`6` distance features vs `6` external context variables), and multi-paradigm clustering (`K-Means`, `Agglomerative Ward`, `DBSCAN`, `OPTICS`, `FCM`, `PCM`, `FPCM`).
- **Atomic Analytical Notebook (`notebooks/01_analytical_pipeline.ipynb`):** 67 structured cells (`38` Markdown + `29` single-output atomic code cells) covering data audit, EDA, parameter sweeps, multi-metric evaluation, and substantive profiling.
- **Interactive Dashboard (`app/server.py`):** Standalone **FastAPI + Plotly.js** web application with real-time parameter tuning (`K`, `w`, `eps`, `min_samples`), regional filtering, region-level membership/typicality inspection modal, and CSV export.

## Repository Structure

```text
nusatipologi-2025/
├── app/                              # FastAPI backend & static Plotly.js frontend
├── data/
│   ├── raw/                          # 11 raw BPS RI 2025 spreadsheets
│   └── processed/                    # Clean dataset, cluster assignments, & summary artifacts
├── notebooks/
│   └── 01_analytical_pipeline.ipynb  # Executed atomic analytical notebook
├── src/                              # Core Python modules (loader, preprocessing, modeling, evaluation, visualization)
├── README.md
└── requirements.txt
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scriptsctivate
pip install -r requirements.txt
uvicorn app.server:app --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` in your browser.
