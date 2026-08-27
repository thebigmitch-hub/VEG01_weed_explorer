# VEG01 — St. Louis Weed / High-Grass Explorer

Interactive Streamlit dashboard for exploring St. Louis Citizens' Service
Bureau (CSB) weed and high-grass service requests: report volume by year,
neighborhood, and problem type, plus address-level recurrence and a CSB
category concentration / chronicity association view.

This is a standalone extract of one dashboard from a larger CSB research
data foundation project. It contains only the code and data needed to run
this specific viewer.

## Requirements

- Python 3.10+
- [Git LFS](https://git-lfs.com/) (required to check out the `*.parquet`
  and large CSV data files tracked in this repo)

## Setup

```powershell
git lfs install
git clone <this-repo-url>
cd VEG01_weed_explorer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
streamlit run PM/VEG01_vegetation_nuisance/code/VEG01_A4B_interactive_bar_explorer.py
```

Then open the local URL Streamlit prints (default `http://localhost:8501`).

## Project layout

```
PM/
  VEG01_vegetation_nuisance/
    code/
      VEG01_A4B_interactive_bar_explorer.py   # Streamlit entry point
      VEG01_category_concentration.py         # shared category/chronicity module
    outputs/
      VEG01_A4_grass_weeds_working_universe_v0.parquet
      VEG01_A4F_location_mapping_v0.parquet
      VEG01_A4R_counterfactual_chronicity_location_v0.csv
  PM03_chronicity_risk/
    outputs/
      location_historical_indices_v0.parquet
data/
  processed/csb_master/csb_master_v1_20260816.parquet
  reference/location_identity/csb_location_identity_v1_20260816_request_location.parquet
config/
  canonical_neighborhood_labels.csv
  csb_year_reliability_v1.csv
  csb_analysis_windows_v1.csv
```

The directory structure mirrors the source project's relative paths so the
app code runs unmodified.

## Data notes

- `csb_master_v1_20260816.parquet` is the reconstructed CSB request master
  used for category-concentration and wildcard-service comparisons.
- QA01 historical reliability findings apply: 2008–2012 have severe source
  undercoverage, 2013 is transitional, 2014–2016 have broad coverage with
  residual omissions, and 2017+ is the best-supported source period. The
  current calendar year is partial.
