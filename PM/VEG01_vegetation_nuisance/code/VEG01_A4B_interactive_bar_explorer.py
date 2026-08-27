from pathlib import Path
import json
from plotly.utils import PlotlyJSONEncoder
import streamlit.components.v1 as components

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import linregress

from VEG01_category_concentration import (
    load_category_data,
    render_category_analysis,
)


# ============================================================
# VEG01-A4B — INTERACTIVE WEED / VEGETATION BAR EXPLORER
#
# Lightweight exploratory dashboard.
#
# Filters:
#   - analytical / historical reliability window
#   - one / many / all years
#   - one / many / all neighborhoods
#   - one / many / all weed/problem types
#
# Charts:
#   1. Reports by year, stacked by weed/problem type
#   2. Reports by neighborhood
#   3. Reports by weed/problem type
#   4. Reports by broad property / setting family
#   5. Address recurrence / occurrence ranking
#
# Source:
#   VEG01_A4_grass_weeds_working_universe_v0.parquet
#
# Historical reliability:
#   config/csb_year_reliability_v1.csv
#   config/csb_analysis_windows_v1.csv
#
# This is EDA/playtime, not a formal analytical product.
# ============================================================


# ------------------------------------------------------------
# 1. PAGE SETUP
# ------------------------------------------------------------

st.set_page_config(
    page_title="VEG01 Weed Explorer",
    layout="wide",
)

st.title(
    "VEG01 — St. Louis Weed / High-Grass Explorer"
)

st.caption(
    "Interactive survey of CSB weed and high-grass reports. "
    "Use the filters to compare years, neighborhoods, and problem types."
)


# ------------------------------------------------------------
# 2. PATHS
# ------------------------------------------------------------

SCRIPT = Path(__file__).resolve()

VEG_ROOT = SCRIPT.parent.parent

PROJECT_ROOT = SCRIPT.parents[3]

OUTPUT_DIR = (
    VEG_ROOT
    / "outputs"
)


DATA_PATH = (
    OUTPUT_DIR
    / "VEG01_A4_grass_weeds_working_universe_v0.parquet"
)


MASTER_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "csb_master"
    / "csb_master_v1_20260816.parquet"
)


MAPPING_PATH = (
    OUTPUT_DIR
    / "VEG01_A4F_location_mapping_v0.parquet"
)


REQUEST_LOCATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "reference"
    / "location_identity"
    / "csb_location_identity_v1_20260816_request_location.parquet"
)

ORIGINAL_CHRONICITY_PATH = (
    PROJECT_ROOT
    / "PM"
    / "PM03_chronicity_risk"
    / "outputs"
    / "location_historical_indices_v0.parquet"
)

EXCLUDED_CHRONICITY_PATH = (
    PROJECT_ROOT
    / "PM"
    / "VEG01_vegetation_nuisance"
    / "outputs"
    / "VEG01_A4R_counterfactual_chronicity_location_v0.csv"
)


NEIGHBORHOOD_LABEL_PATH = (
    PROJECT_ROOT
    / "config"
    / "canonical_neighborhood_labels.csv"
)


RELIABILITY_PATH = (
    PROJECT_ROOT
    / "config"
    / "csb_year_reliability_v1.csv"
)


ANALYSIS_WINDOWS_PATH = (
    PROJECT_ROOT
    / "config"
    / "csb_analysis_windows_v1.csv"
)


# ------------------------------------------------------------
# 2A. REQUIRED FILE CHECKS
# ------------------------------------------------------------

required_files = {
    "Working weed universe":
        DATA_PATH,

    "CSB master for temporary wildcard services":
        MASTER_PATH,

    "Location-level mapping dataset":
        MAPPING_PATH,

    "Request-to-location identity file":
        REQUEST_LOCATION_PATH,

    "Original PM03 chronicity model":
        ORIGINAL_CHRONICITY_PATH,

    "Broad vegetation-excluded chronicity model":
        EXCLUDED_CHRONICITY_PATH,


    "Canonical neighborhood labels":
        NEIGHBORHOOD_LABEL_PATH,

    "Historical reliability configuration":
        RELIABILITY_PATH,

    "Analysis-window configuration":
        ANALYSIS_WINDOWS_PATH,
}


for description, path in required_files.items():

    if not path.exists():

        st.error(
            f"{description} not found:\n\n"
            f"{path}"
        )

        st.stop()


# ------------------------------------------------------------
# 3. LOAD WEED DATA + CANONICAL NEIGHBORHOOD NAMES
# ------------------------------------------------------------

@st.cache_data
def load_data(
    data_path,
    neighborhood_path,
):

    df = pd.read_parquet(
        data_path
    )


    neighborhoods = pd.read_csv(
        neighborhood_path
    )


    # ========================================================
    # REQUEST YEAR
    # ========================================================

    df[
        "REQUEST_YEAR"
    ] = pd.to_numeric(
        df[
            "REQUEST_YEAR"
        ],
        errors="coerce",
    )


    df = df[
        df[
            "REQUEST_YEAR"
        ].notna()
    ].copy()


    df[
        "REQUEST_YEAR"
    ] = (
        df[
            "REQUEST_YEAR"
        ]
        .astype(int)
    )


    # ========================================================
    # CANONICAL NEIGHBORHOOD NUMBER
    #
    # Keep the numeric neighborhood ID separate from the
    # human-readable neighborhood name and dashboard label.
    # ========================================================

    df[
        "NEIGHBORHOOD_RESEARCH"
    ] = pd.to_numeric(
        df[
            "NEIGHBORHOOD_RESEARCH"
        ],
        errors="coerce",
    ).astype(
        "Int64"
    )


    # ========================================================
    # EXPECTED CROSSWALK COLUMNS
    # ========================================================

    neighborhood_number_col = (
        "NEIGHBORHOOD_RESEARCH"
    )

    neighborhood_name_col = (
        "NEIGHBORHOOD_RESEARCH_NAME"
    )


    if (
        neighborhood_number_col
        not in neighborhoods.columns
    ):

        raise ValueError(
            "Missing expected neighborhood number column: "
            f"{neighborhood_number_col}"
        )


    if (
        neighborhood_name_col
        not in neighborhoods.columns
    ):

        raise ValueError(
            "Missing expected neighborhood name column: "
            f"{neighborhood_name_col}"
        )


    # ========================================================
    # STANDARDIZE CROSSWALK
    # ========================================================

    neighborhood_lookup = (
        neighborhoods[
            [
                neighborhood_number_col,
                neighborhood_name_col,
            ]
        ]
        .copy()
        .rename(
            columns={
                neighborhood_number_col:
                    "NEIGHBORHOOD_RESEARCH",

                neighborhood_name_col:
                    "NEIGHBORHOOD_NAME",
            }
        )
    )


    neighborhood_lookup[
        "NEIGHBORHOOD_RESEARCH"
    ] = pd.to_numeric(
        neighborhood_lookup[
            "NEIGHBORHOOD_RESEARCH"
        ],
        errors="coerce",
    ).astype(
        "Int64"
    )


    neighborhood_lookup = (
        neighborhood_lookup
        .dropna(
            subset=[
                "NEIGHBORHOOD_RESEARCH"
            ]
        )
        .drop_duplicates(
            subset=[
                "NEIGHBORHOOD_RESEARCH"
            ]
        )
    )


    neighborhood_lookup[
        "NEIGHBORHOOD_NAME"
    ] = (
        neighborhood_lookup[
            "NEIGHBORHOOD_NAME"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
    )


    # ========================================================
    # JOIN NEIGHBORHOOD NAME
    # ========================================================

    df = df.merge(
        neighborhood_lookup,
        on="NEIGHBORHOOD_RESEARCH",
        how="left",
        validate="m:1",
    )


    # ========================================================
    # DASHBOARD NEIGHBORHOOD LABEL
    #
    # Example:
    #     16 — Dutchtown
    # ========================================================

    df[
        "NEIGHBORHOOD_LABEL"
    ] = df.apply(
        lambda row:
            (
                f"{int(row['NEIGHBORHOOD_RESEARCH'])} — "
                f"{row['NEIGHBORHOOD_NAME']}"
            )
            if (
                pd.notna(
                    row[
                        "NEIGHBORHOOD_RESEARCH"
                    ]
                )
                and pd.notna(
                    row[
                        "NEIGHBORHOOD_NAME"
                    ]
                )
                and str(
                    row[
                        "NEIGHBORHOOD_NAME"
                    ]
                ).strip()
            )
            else "UNKNOWN",
        axis=1,
    )


    # ========================================================
    # WEED SERVICE
    # ========================================================

    if (
        "WEED_SERVICE"
        not in df.columns
    ):

        df[
            "WEED_SERVICE"
        ] = (
            df[
                "SERVICE_NAME"
            ]
            .fillna(
                "UNNAMED / LEGACY WEED SERVICE"
            )
            .astype(str)
            .str.strip()
        )


    df[
        "WEED_SERVICE"
    ] = (
        df[
            "WEED_SERVICE"
        ]
        .fillna(
            "UNNAMED / LEGACY WEED SERVICE"
        )
        .astype(str)
        .str.strip()
    )


    df.loc[
        df[
            "WEED_SERVICE"
        ].eq(""),
        "WEED_SERVICE",
    ] = (
        "UNNAMED / LEGACY WEED SERVICE"
    )


    # ========================================================
    # PROPERTY / SETTING FAMILY
    # ========================================================

    if (
        "WEED_SETTING_FAMILY"
        not in df.columns
    ):

        def setting_family(
            service
        ):

            s = str(
                service
            ).lower()


            if (
                "occupied property"
                in s
            ):
                return (
                    "OCCUPIED_PROPERTY"
                )


            if (
                "vacant building"
                in s
            ):
                return (
                    "VACANT_BUILDING"
                )


            if (
                "vacant lot"
                in s
            ):
                return (
                    "VACANT_LOT"
                )


            if (
                "vacant property"
                in s
            ):
                return (
                    "VACANT_PROPERTY"
                )


            if (
                "median" in s
                or "parkway" in s
                or "grass in park" in s
            ):
                return (
                    "PUBLIC_GREENSPACE"
                )


            return (
                "OTHER_WEED_SERVICE"
            )


        df[
            "WEED_SETTING_FAMILY"
        ] = (
            df[
                "WEED_SERVICE"
            ]
            .apply(
                setting_family
            )
        )


    df[
        "WEED_SETTING_FAMILY"
    ] = (
        df[
            "WEED_SETTING_FAMILY"
        ]
        .fillna(
            "OTHER_WEED_SERVICE"
        )
        .astype(str)
        .str.strip()
    )


    return df


@st.cache_data
def load_wildcard_data(master_path, neighborhood_path):

    wildcard_specs = {
        "Report stray dog(s) roaming at large":
            "Report stray dog(s) roaming at large",
        "Traffic sign needs repair":
            "Traffic sign needs repair",
    }
    master_columns = [
        "SERVICE_REQUEST_ID",
        "REQUEST_DATE_LOCAL",
        "REQUEST_YEAR",
        "REQUEST_MONTH",
        "REQUEST_MONTH_NAME",
        "SERVICE_TAXONOMY_ID",
        "SERVICE_NAME",
        "SERVICE_CATEGORY",
        "PROBLEMSID",
        "PROBLEMCODE",
        "PLAIN_ENGLISH_NAME_FOR_PROBLEMCODE",
        "DESCRIPTION",
        "PROBLEM_GROUP_RAW",
        "BULK_PROBLEM_CODE_RAW",
        "ADDRESS",
        "ADDRESS_ID",
        "PROBADDRESS",
        "PROBADDTYPE",
        "PROBLEM_ADDRESS_TYPE",
        "LATITUDE",
        "LONGITUDE",
        "NEIGHBORHOOD_RESEARCH",
        "WARD_RESEARCH",
        "CALLER_TYPE",
        "STATUS",
        "AGENCY_STANDARDIZED",
    ]
    master = pd.read_parquet(master_path, columns=master_columns)
    master["SERVICE_NAME"] = master["SERVICE_NAME"].fillna("").astype(str).str.strip()
    wildcard = master[master["SERVICE_NAME"].isin(wildcard_specs.values())].copy()
    wildcard["REQUEST_DATE_LOCAL"] = pd.to_datetime(
        wildcard["REQUEST_DATE_LOCAL"], errors="coerce"
    ).dt.date
    wildcard["WILDCARD_LABEL"] = wildcard["SERVICE_NAME"].map(
        {
            "Report stray dog(s) roaming at large":
                "Loose dog — WILDCARD---temporary",
            "Traffic sign needs repair":
                "Sign needs repair — WILDCARD---temporary",
        }
    )
    wildcard["WEED_SERVICE"] = wildcard["WILDCARD_LABEL"]
    wildcard["WEED_SETTING_FAMILY"] = "WILDCARD_TEMPORARY"
    wildcard["VEG_PRIMARY_BUCKET"] = "WILDCARD_TEMPORARY"
    wildcard["VEG_HIT"] = False
    wildcard["WILDCARD_SOURCE"] = "MASTER_EXACT_SERVICE_NAME"
    wildcard["WILDCARD_CATEGORY"] = wildcard["WILDCARD_LABEL"]
    neighborhoods = pd.read_csv(
        neighborhood_path,
        usecols=["NEIGHBORHOOD_RESEARCH", "NEIGHBORHOOD_RESEARCH_NAME"],
    ).rename(columns={"NEIGHBORHOOD_RESEARCH_NAME": "NEIGHBORHOOD_NAME"})
    neighborhoods["NEIGHBORHOOD_RESEARCH"] = pd.to_numeric(
        neighborhoods["NEIGHBORHOOD_RESEARCH"], errors="coerce"
    ).astype("Int64")
    wildcard["NEIGHBORHOOD_RESEARCH"] = pd.to_numeric(
        wildcard["NEIGHBORHOOD_RESEARCH"], errors="coerce"
    ).astype("Int64")
    wildcard = wildcard.merge(
        neighborhoods.drop_duplicates("NEIGHBORHOOD_RESEARCH"),
        on="NEIGHBORHOOD_RESEARCH",
        how="left",
        validate="m:1",
    )
    wildcard["NEIGHBORHOOD_LABEL"] = wildcard.apply(
        lambda row: (
            f"{int(row['NEIGHBORHOOD_RESEARCH'])} — {row['NEIGHBORHOOD_NAME']}"
        )
        if pd.notna(row["NEIGHBORHOOD_RESEARCH"])
        and pd.notna(row["NEIGHBORHOOD_NAME"])
        else "UNKNOWN",
        axis=1,
    )
    return wildcard


# ------------------------------------------------------------
# 3A. LOAD QA01 HISTORICAL RELIABILITY CONFIGURATION
# ------------------------------------------------------------

@st.cache_data
def load_qa_config(
    reliability_path,
    windows_path,
):

    reliability = pd.read_csv(
        reliability_path
    )


    windows = pd.read_csv(
        windows_path
    )


    reliability[
        "REQUEST_YEAR"
    ] = pd.to_numeric(
        reliability[
            "REQUEST_YEAR"
        ],
        errors="coerce",
    ).astype(
        "Int64"
    )


    windows[
        "START_YEAR"
    ] = pd.to_numeric(
        windows[
            "START_YEAR"
        ],
        errors="coerce",
    ).astype(
        int
    )


    windows[
        "END_YEAR"
    ] = pd.to_numeric(
        windows[
            "END_YEAR"
        ],
        errors="coerce",
    ).astype(
        int
    )


    return (
        reliability,
        windows,
    )


# ------------------------------------------------------------
# 3B. LOAD DATA
# ------------------------------------------------------------

df = load_data(
    DATA_PATH,
    NEIGHBORHOOD_LABEL_PATH,
)


wildcard_data = load_wildcard_data(
    MASTER_PATH,
    NEIGHBORHOOD_LABEL_PATH,
)
for column in df.columns:
    if column not in wildcard_data.columns:
        wildcard_data[column] = pd.NA
wildcard_data = wildcard_data[df.columns.tolist() + [
    column for column in wildcard_data.columns if column not in df.columns
]]
df = pd.concat([df, wildcard_data], ignore_index=True)
df["REQUEST_DATE_LOCAL"] = pd.to_datetime(
    df["REQUEST_DATE_LOCAL"], errors="coerce"
).dt.date


@st.cache_data
def load_mapping(mapping_path, request_location_path):

    mapping = pd.read_parquet(mapping_path)
    request_location = pd.read_parquet(
        request_location_path,
        columns=["SERVICE_REQUEST_ID", "LOCATION_KEY"],
    )
    request_location = request_location.drop_duplicates(
        "SERVICE_REQUEST_ID"
    )
    return mapping, request_location


@st.cache_data
def load_chronicity_comparison(original_path, excluded_path):

    original = pd.read_parquet(
        original_path,
        columns=[
            "LOCATION_KEY",
            "CORE_CHRONICITY_SCORE_V0",
            "CORE_CHRONICITY_RANK_V0",
        ],
    ).rename(
        columns={
            "CORE_CHRONICITY_SCORE_V0": "C_INCLUSIVE",
            "CORE_CHRONICITY_RANK_V0": "RANK_INCLUSIVE",
        }
    )
    excluded = pd.read_csv(
        excluded_path,
        usecols=["LOCATION_KEY", "BROAD_SCORE", "BROAD_RANK"],
    ).rename(
        columns={
            "BROAD_SCORE": "C_NO_VEGETATION",
            "BROAD_RANK": "RANK_NO_VEGETATION",
        }
    )
    comparison = original.merge(
        excluded,
        on="LOCATION_KEY",
        how="outer",
        indicator="_MATCH_STATUS",
        validate="1:1",
    )
    comparison["DELTA_C"] = (
        comparison["C_INCLUSIVE"] - comparison["C_NO_VEGETATION"]
    )
    comparison["RANK_CHANGE"] = (
        comparison["RANK_NO_VEGETATION"] - comparison["RANK_INCLUSIVE"]
    )
    return comparison


@st.cache_data
def load_scored_location_geography(master_path, request_location_path):
    """Build the geography lookup needed to retain zero-count PM03 locations."""
    master = pd.read_parquet(
        master_path,
        columns=["SERVICE_REQUEST_ID", "NEIGHBORHOOD_RESEARCH"],
    )
    master["NEIGHBORHOOD_RESEARCH"] = pd.to_numeric(
        master["NEIGHBORHOOD_RESEARCH"], errors="coerce"
    )
    identity = pd.read_parquet(
        request_location_path,
        columns=["SERVICE_REQUEST_ID", "LOCATION_KEY"],
    ).drop_duplicates("SERVICE_REQUEST_ID")
    return (
        master.merge(identity, on="SERVICE_REQUEST_ID", how="left")
        .dropna(subset=["LOCATION_KEY"])
        .groupby("LOCATION_KEY", as_index=False)
        .agg(NEIGHBORHOOD_RESEARCH=("NEIGHBORHOOD_RESEARCH", "first"))
    )


mapping_locations, request_location = load_mapping(
    MAPPING_PATH,
    REQUEST_LOCATION_PATH,
)


chronicity_comparison = load_chronicity_comparison(
    ORIGINAL_CHRONICITY_PATH,
    EXCLUDED_CHRONICITY_PATH,
)

scored_location_geography = load_scored_location_geography(
    MASTER_PATH,
    REQUEST_LOCATION_PATH,
)


(
    year_reliability,
    analysis_windows,
) = load_qa_config(
    RELIABILITY_PATH,
    ANALYSIS_WINDOWS_PATH,
)


# ============================================================
# 4. ANALYTICAL WINDOW / HISTORICAL RELIABILITY
# ============================================================

st.subheader(
    "Analysis window"
)


window_labels = {

    "FULL_HISTORICAL_CONTEXT":
        "All historical context",

    "BROAD_DESCRIPTIVE":
        "Broad descriptive",

    "CONSERVATIVE_ANALYTIC":
        "Conservative analytic",

    "CONSERVATIVE_CURRENT":
        "Conservative current",

    "PREDICTIVE_TRAINING_DEFAULT":
        "Predictive training default",
}


window_ids = (
    analysis_windows[
        "WINDOW_ID"
    ]
    .astype(str)
    .tolist()
)


default_window_id = (
    "FULL_HISTORICAL_CONTEXT"
)


if (
    default_window_id
    in window_ids
):

    default_window_index = (
        window_ids.index(
            default_window_id
        )
    )

else:

    default_window_index = 0


selected_window = st.selectbox(
    "Historical data window",
    options=window_ids,
    index=default_window_index,
    format_func=lambda x:
        window_labels.get(
            x,
            x,
        ),
    help=(
        "QA01 identified substantial differences in historical "
        "CSB source completeness. This control applies the "
        "standard project-wide analytical windows."
    ),
)


window_match = (
    analysis_windows[
        analysis_windows[
            "WINDOW_ID"
        ].astype(str)
        == selected_window
    ]
)


if window_match.empty:

    st.error(
        "Selected analysis window was not found "
        "in the QA01 configuration."
    )

    st.stop()


window_row = (
    window_match
    .iloc[0]
)


window_start = int(
    window_row[
        "START_YEAR"
    ]
)


window_end = int(
    window_row[
        "END_YEAR"
    ]
)


st.caption(
    f"{window_start}–{window_end} · "
    f"{window_row['DEFAULT_USE']} · "
    f"{window_row['DESCRIPTION']}"
)


# ============================================================
# 5. FILTER VALUES
# ============================================================

all_years = sorted(
    df[
        "REQUEST_YEAR"
    ]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


default_years = [
    year
    for year in all_years
    if (
        year >= window_start
        and year <= window_end
    )
]


# ------------------------------------------------------------
# Neighborhood display options
# ------------------------------------------------------------

neighborhood_options = (
    df[
        [
            "NEIGHBORHOOD_RESEARCH",
            "NEIGHBORHOOD_LABEL",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        "NEIGHBORHOOD_RESEARCH",
        na_position="last",
    )
)


all_neighborhoods = (
    neighborhood_options[
        "NEIGHBORHOOD_LABEL"
    ]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)


# ------------------------------------------------------------
# Exact CSB weed / high-grass service types
# ------------------------------------------------------------

all_problem_types = sorted(
    df[
        "WEED_SERVICE"
    ]
    .dropna()
    .astype(str)
    .str.strip()
    .loc[
        lambda s:
            s.ne("")
    ]
    .unique()
    .tolist()
)


for temporary_wildcard in [
    "Loose dog — WILDCARD---temporary",
    "Loud car — WILDCARD---temporary",
    "Sign needs repair — WILDCARD---temporary",
]:
    if temporary_wildcard not in all_problem_types:
        all_problem_types.append(temporary_wildcard)


# ============================================================
# 6. FILTER PANEL
# ============================================================

st.subheader(
    "Filters"
)


col1, col2, col3 = st.columns(
    3
)


with col1:

    selected_years = st.multiselect(
        "Year",
        options=all_years,
        default=default_years,
        key=(
            f"year_filter_"
            f"{selected_window}"
        ),
    )


with col2:

    selected_neighborhoods = st.multiselect(
        "Neighborhood",
        options=all_neighborhoods,
        default=all_neighborhoods,
        help=(
            "Select one, several, or all neighborhoods."
        ),
    )


with col3:

    selected_problem_types = st.multiselect(
        "Weed / vegetation problem type",
        options=all_problem_types,
        default=all_problem_types,
        help=(
            "These are the actual CSB service/problem labels "
            "in the current grass/weed universe."
        ),
    )


# ============================================================
# 7. FILTER VALIDATION
# ============================================================

if (
    not selected_years
    or not selected_neighborhoods
    or not selected_problem_types
):

    st.warning(
        "Select at least one year, neighborhood, "
        "and problem type."
    )

    st.stop()


# ============================================================
# 8. HISTORICAL COVERAGE WARNING
# ============================================================

selected_year_qa = (
    year_reliability[
        year_reliability[
            "REQUEST_YEAR"
        ].isin(
            selected_years
        )
    ]
    .copy()
)


selected_tiers = set(
    selected_year_qa[
        "RELIABILITY_TIER"
    ]
    .dropna()
    .astype(str)
    .tolist()
)


if (
    "RED"
    in selected_tiers
):

    st.error(
        "Historical coverage warning: selected years include "
        "2008–2012, where QA01 demonstrated severe source "
        "undercoverage. Counts from these years represent records "
        "present in the reconstructed source and must not be "
        "interpreted as complete historical incidence, complete "
        "lifetime histories, or population rates."
    )


elif (
    "ORANGE"
    in selected_tiers
):

    st.warning(
        "Historical coverage warning: 2013 is a transitional "
        "source year with demonstrated incomplete and "
        "heterogeneous capture."
    )


elif (
    "YELLOW"
    in selected_tiers
):

    st.warning(
        "Historical coverage note: 2014–2016 represent broad "
        "source recovery, but QA01 identified residual omissions. "
        "Use these years descriptively with an explicit historical "
        "coverage caveat."
    )


if (
    2026
    in selected_years
):

    st.info(
        "2026 is a partial calendar year through the current "
        "data extraction and should not be compared directly "
        "with completed calendar years without adjustment."
    )


# ============================================================
# 9. APPLY FILTERS
# ============================================================

filtered = df[
    df[
        "REQUEST_YEAR"
    ].isin(
        selected_years
    )
    &
    df[
        "NEIGHBORHOOD_LABEL"
    ].isin(
        selected_neighborhoods
    )
    &
    df[
        "WEED_SERVICE"
    ].isin(
        selected_problem_types
    )
].copy()


if filtered.empty:

    st.warning(
        "No reports match the current filter combination."
    )

    st.stop()


# ============================================================
# 10. SUMMARY COUNTERS
# ============================================================

st.divider()


m1, m2, m3, m4 = st.columns(
    4
)


m1.metric(
    "Reports in master",
    f"{len(filtered):,}",
)


m2.metric(
    "Unique addresses",
    f"{filtered['ADDRESS'].nunique():,}",
)


m3.metric(
    "Neighborhoods",
    f"{filtered['NEIGHBORHOOD_LABEL'].nunique():,}",
)


m4.metric(
    "Problem types",
    f"{filtered['WEED_SERVICE'].nunique():,}",
)


# ============================================================
# 11. CHART 1
# REPORTS BY YEAR × PROBLEM TYPE
# ============================================================

st.divider()


st.subheader(
    "Weed / high-grass reports by year"
)


annual = (
    filtered
    .groupby(
        [
            "REQUEST_YEAR",
            "WEED_SERVICE",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="N_REPORTS"
    )
)


fig_year = px.bar(
    annual,
    x="REQUEST_YEAR",
    y="N_REPORTS",
    color="WEED_SERVICE",
    barmode="stack",
    labels={
        "REQUEST_YEAR":
            "Year",

        "N_REPORTS":
            "Reports",

        "WEED_SERVICE":
            "Problem type",
    },
)


fig_year.update_layout(
    xaxis=dict(
        tickmode="linear",
        dtick=1,
    ),
    legend_title_text=(
        "Problem type"
    ),
)


st.plotly_chart(
    fig_year,
    use_container_width=True,
)


# ============================================================
# 12. CHART 2
# REPORTS BY NEIGHBORHOOD
# ============================================================

st.divider()


chart_col, control_col = st.columns(
    [
        4,
        1,
    ]
)


neighborhood_count = int(
    filtered[
        "NEIGHBORHOOD_LABEL"
    ]
    .nunique()
)


with control_col:

    neighborhood_display = st.radio(
        "Neighborhood bar display",
        ["Stacked by problem type", "Total reports"],
        key="a4b_neighborhood_display",
    )

    stack_value_mode = st.radio(
        "Stack values",
        ["Report count", "Percent composition"],
        key="a4b_neighborhood_stack_values",
    )

    if (
        neighborhood_count
        <= 1
    ):

        top_n = 1

        st.caption(
            "1 neighborhood selected"
        )


    else:

        top_n = st.slider(
            "Neighborhoods shown",
            min_value=1,
            max_value=min(
                79,
                neighborhood_count,
            ),
            value=min(
                25,
                neighborhood_count,
            ),
            step=1,
        )


neighborhood_totals = (
    filtered.groupby("NEIGHBORHOOD_LABEL", dropna=False)
    .agg(
        N_REPORTS=("SERVICE_REQUEST_ID", "size"),
    )
    .reset_index()
    .sort_values("N_REPORTS", ascending=False)
)

neighborhood = neighborhood_totals.head(top_n).copy()
filtered_total_reports = int(neighborhood_totals["N_REPORTS"].sum())
neighborhood["NEIGHBORHOOD_RANK"] = range(1, len(neighborhood) + 1)
neighborhood["SHARE_OF_FILTERED_TOTAL"] = (
    neighborhood["N_REPORTS"] / filtered_total_reports
)

neighborhood_categories = (
    filtered.groupby(["NEIGHBORHOOD_LABEL", "WEED_SERVICE"], dropna=False)
    .size()
    .reset_index(name="REPORT_COUNT")
    .merge(
        neighborhood[["NEIGHBORHOOD_LABEL", "N_REPORTS"]],
        on="NEIGHBORHOOD_LABEL",
        how="inner",
        validate="m:1",
    )
)
category_totals = (
    neighborhood_categories.groupby("WEED_SERVICE")["REPORT_COUNT"]
    .sum()
    .sort_values(ascending=False)
)
category_names = category_totals.index.tolist()
if len(category_names) > 8:
    shown_categories = category_names[:7] + ["Other selected vegetation"]
    neighborhood_categories.loc[
        ~neighborhood_categories["WEED_SERVICE"].isin(category_names[:7]),
        "WEED_SERVICE",
    ] = "Other selected vegetation"
else:
    shown_categories = category_names

neighborhood_categories = (
    neighborhood_categories.groupby(
        ["NEIGHBORHOOD_LABEL", "WEED_SERVICE", "N_REPORTS"],
        as_index=False,
    )["REPORT_COUNT"]
    .sum()
)
neighborhood_categories["CATEGORY_SHARE_WITHIN_NEIGHBORHOOD"] = (
    neighborhood_categories["REPORT_COUNT"]
    / neighborhood_categories["N_REPORTS"]
)
neighborhood_categories["SHARE_OF_FILTERED_TOTAL"] = (
    neighborhood_categories["REPORT_COUNT"] / filtered_total_reports
)
neighborhood_categories["NEIGHBORHOOD_RANK"] = neighborhood_categories[
    "NEIGHBORHOOD_LABEL"
].map(neighborhood.set_index("NEIGHBORHOOD_LABEL")["NEIGHBORHOOD_RANK"])
neighborhood_categories["PLOT_VALUE"] = neighborhood_categories["REPORT_COUNT"]
if stack_value_mode == "Percent composition":
    neighborhood_categories["PLOT_VALUE"] = (
        neighborhood_categories["CATEGORY_SHARE_WITHIN_NEIGHBORHOOD"] * 100
    )

neighborhood_categories["WEED_SERVICE"] = pd.Categorical(
    neighborhood_categories["WEED_SERVICE"],
    categories=shown_categories,
    ordered=True,
)
neighborhood_plot = neighborhood_categories.sort_values(
    ["NEIGHBORHOOD_RANK", "WEED_SERVICE"]
)

# The compact QA view confirms that displayed stack segments preserve totals.
displayed_stack_check = neighborhood_categories.groupby(
    "NEIGHBORHOOD_LABEL", observed=False
)["REPORT_COUNT"].sum()
expected_stack_totals = neighborhood.set_index("NEIGHBORHOOD_LABEL")[
    "N_REPORTS"
].astype(int)
assert displayed_stack_check.sort_index().to_dict() == expected_stack_totals.sort_index().to_dict()
print(
    "\nVEG01 neighborhood chart QA (field=WEED_SERVICE):\n"
    + neighborhood.assign(
        N_PROBLEM_TYPES=neighborhood["NEIGHBORHOOD_LABEL"].map(
            neighborhood_categories.groupby("NEIGHBORHOOD_LABEL", observed=False)[
                "WEED_SERVICE"
            ].nunique()
        )
    )[["NEIGHBORHOOD_LABEL", "N_REPORTS", "N_PROBLEM_TYPES"]]
    .to_string(index=False)
)


with chart_col:

    st.subheader(
        "Vegetation reports by neighborhood"
    )

    selected_problem_count = filtered["WEED_SERVICE"].nunique()
    st.caption(
        f"Total qualifying vegetation reports under current year and problem-type "
        f"filters · {selected_problem_count:,} selected problem types · "
        f"{min(selected_years):,}–{max(selected_years):,}"
    )
    st.caption(
        f"Top {top_n:,} neighborhoods account for {int(neighborhood['N_REPORTS'].sum()):,} "
        f"of {filtered_total_reports:,} qualifying filtered reports "
        f"({neighborhood['N_REPORTS'].sum() / filtered_total_reports:.1%})."
    )

    if neighborhood_display == "Stacked by problem type":
        fig_neighborhood = px.bar(
            neighborhood_plot.sort_values("NEIGHBORHOOD_RANK", ascending=False),
            x="PLOT_VALUE",
            y="NEIGHBORHOOD_LABEL",
            color="WEED_SERVICE",
            orientation="h",
            category_orders={
                "NEIGHBORHOOD_LABEL": neighborhood["NEIGHBORHOOD_LABEL"].tolist(),
                "WEED_SERVICE": shown_categories,
            },
            custom_data=[
                "REPORT_COUNT",
                "CATEGORY_SHARE_WITHIN_NEIGHBORHOOD",
                "N_REPORTS",
                "SHARE_OF_FILTERED_TOTAL",
                "NEIGHBORHOOD_RANK",
            ],
            labels={
                "PLOT_VALUE": (
                    "Share of neighborhood reports (%)"
                    if stack_value_mode == "Percent composition"
                    else "Qualifying vegetation reports"
                ),
                "NEIGHBORHOOD_LABEL": "Neighborhood",
                "WEED_SERVICE": "Problem type",
            },
        )
        fig_neighborhood.update_traces(
            hovertemplate=(
                "<b>Neighborhood: %{y}</b><br>"
                "Problem type: %{fullData.name}<br>"
                "Reports: %{customdata[0]:,}<br>"
                "Share of neighborhood: %{customdata[1]:.1%}<br>"
                "Neighborhood total: %{customdata[2]:,}<br>"
                "Share of filtered total: %{customdata[3]:.1%}<br>"
                "Neighborhood rank: %{customdata[4]}<extra></extra>"
            )
        )
        fig_neighborhood.update_layout(
            barmode="stack",
            legend_title_text="Problem type",
            showlegend=True,
        )
        if stack_value_mode == "Percent composition":
            fig_neighborhood.update_xaxes(range=[0, 100])
    else:
        neighborhood_plot = neighborhood.sort_values(
            "NEIGHBORHOOD_RANK", ascending=False
        )
        fig_neighborhood = px.bar(
            neighborhood_plot,
            x="N_REPORTS",
            y="NEIGHBORHOOD_LABEL",
            orientation="h",
            text="N_REPORTS",
            custom_data=["SHARE_OF_FILTERED_TOTAL", "NEIGHBORHOOD_RANK"],
            labels={
                "N_REPORTS": "Qualifying vegetation reports",
                "NEIGHBORHOOD_LABEL": "Neighborhood",
            },
        )
        fig_neighborhood.update_traces(
            hovertemplate=(
                "<b>Neighborhood: %{y}</b><br>"
                "Qualifying vegetation reports: %{x:,}<br>"
                "Share of filtered total: %{customdata[0]:.1%}<br>"
                "Neighborhood rank: %{customdata[1]}<extra></extra>"
            ),
            texttemplate="%{x:,}",
            textposition="outside",
            cliponaxis=False,
        )
        fig_neighborhood.update_layout(showlegend=False)

    # Put the total at the bar end in stacked mode too; segment hover remains detailed.
    if neighborhood_display == "Stacked by problem type":
        totals_for_labels = neighborhood.sort_values(
            "NEIGHBORHOOD_RANK", ascending=False
        )
        fig_neighborhood.add_trace(
            go.Scatter(
                x=(
                    totals_for_labels["N_REPORTS"]
                    if stack_value_mode == "Report count"
                    else np.full(len(totals_for_labels), 100.0)
                ),
                y=totals_for_labels["NEIGHBORHOOD_LABEL"],
                mode="text",
                text=totals_for_labels["N_REPORTS"].map(lambda value: f"{value:,}"),
                textposition="middle right",
                textfont={"color": "#222222"},
                hoverinfo="skip",
                showlegend=False,
                cliponaxis=False,
            )
        )

    fig_neighborhood.update_layout(
        title="Vegetation reports by neighborhood",
        height=max(430, 28 * len(neighborhood) + 170),
        margin={"r": 90, "t": 70, "l": 10, "b": 20},
        yaxis={"categoryorder": "array", "categoryarray": neighborhood["NEIGHBORHOOD_LABEL"].tolist()},
    )


    st.plotly_chart(
        fig_neighborhood,
        use_container_width=True,
    )


# ============================================================
# 13. CHART 3
# PROBLEM-TYPE COMPOSITION
# ============================================================

st.divider()


st.subheader(
    "Weed / vegetation reports by problem type"
)


problem_profile = (
    filtered
    .groupby(
        "WEED_SERVICE",
        dropna=False,
    )
    .agg(
        REPORT_COUNT=("SERVICE_REQUEST_ID", "size"),
        N_NEIGHBORHOODS=("NEIGHBORHOOD_LABEL", "nunique"),
        N_LOCATIONS=("SERVICE_REQUEST_ID", "nunique"),
    )
    .reset_index(
    )
    .sort_values(
        "REPORT_COUNT",
        ascending=False,
    )
)
filtered_location_rows = filtered[["SERVICE_REQUEST_ID", "WEED_SERVICE"]].merge(
    request_location,
    on="SERVICE_REQUEST_ID",
    how="left",
    validate="m:1",
)
location_counts_by_problem = (
    filtered_location_rows.dropna(subset=["LOCATION_KEY"])
    .groupby("WEED_SERVICE")["LOCATION_KEY"]
    .nunique()
)
problem_profile["N_LOCATIONS"] = problem_profile["WEED_SERVICE"].map(
    location_counts_by_problem
).fillna(0).astype(int)
problem_profile["PCT_FILTERED_TOTAL"] = (
    problem_profile["REPORT_COUNT"] / len(filtered)
)
problem_profile["PROBLEM_TYPE_RANK"] = range(1, len(problem_profile) + 1)

top_neighborhood_by_problem = (
    filtered.groupby(["WEED_SERVICE", "NEIGHBORHOOD_LABEL"], dropna=False)
    .size()
    .reset_index(name="REPORT_COUNT")
    .sort_values(
        ["WEED_SERVICE", "REPORT_COUNT", "NEIGHBORHOOD_LABEL"],
        ascending=[True, False, True],
    )
)
problem_profile["TOP_NEIGHBORHOOD"] = problem_profile["WEED_SERVICE"].map(
    top_neighborhood_by_problem.drop_duplicates("WEED_SERVICE").set_index(
        "WEED_SERVICE"
    )["NEIGHBORHOOD_LABEL"]
)
problem_profile["TOP_NEIGHBORHOOD_COUNT"] = problem_profile["WEED_SERVICE"].map(
    top_neighborhood_by_problem.drop_duplicates("WEED_SERVICE").set_index(
        "WEED_SERVICE"
    )["REPORT_COUNT"]
)

print(
    "\nVEG01 problem-type chart QA (field=WEED_SERVICE):\n"
    f"Source dataframe: filtered; years={selected_years}; "
    f"neighborhoods={selected_neighborhoods}; "
    f"problem types={selected_problem_types}; VEG01 rows={len(filtered):,}\n"
    + problem_profile[
        [
            "WEED_SERVICE",
            "REPORT_COUNT",
            "PCT_FILTERED_TOTAL",
            "N_NEIGHBORHOODS",
            "TOP_NEIGHBORHOOD",
            "TOP_NEIGHBORHOOD_COUNT",
        ]
    ].to_string(index=False)
)
assert int(problem_profile["REPORT_COUNT"].sum()) == len(filtered)

problem_display_mode = st.radio(
    "Problem-type display",
    ["Combined across selected neighborhoods", "Stacked by neighborhood"],
    key="a4b_problem_display_mode",
)

st.caption(
    f"{len(filtered):,} qualifying vegetation reports across "
    f"{filtered['NEIGHBORHOOD_LABEL'].nunique():,} selected neighborhoods · "
    f"{min(selected_years):,}–{max(selected_years):,}."
)

if problem_display_mode == "Combined across selected neighborhoods":
    problem_plot = problem_profile.sort_values("REPORT_COUNT", ascending=True)
    fig_problem = px.bar(
        problem_plot,
        x="REPORT_COUNT",
        y="WEED_SERVICE",
        orientation="h",
        text="REPORT_COUNT",
        custom_data=[
            "PCT_FILTERED_TOTAL",
            "N_NEIGHBORHOODS",
            "N_LOCATIONS",
            "PROBLEM_TYPE_RANK",
        ],
        labels={
            "REPORT_COUNT": "Qualifying vegetation reports",
            "WEED_SERVICE": "Problem type",
        },
    )
    fig_problem.update_traces(
        texttemplate="%{x:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>Problem type: %{y}</b><br>"
            "Qualifying vegetation reports: %{x:,}<br>"
            "Share of filtered vegetation reports: %{customdata[0]:.1%}<br>"
            "Neighborhoods represented: %{customdata[1]}<br>"
            "Neighborhoods selected: "
            f"{filtered['NEIGHBORHOOD_LABEL'].nunique():,}<br>"
            f"Current period: {min(selected_years):,}–{max(selected_years):,}<br>"
            "Unique affected locations: %{customdata[2]:,}<br>"
            "Problem-type rank: %{customdata[3]}<extra></extra>"
        ),
    )
else:
    selected_neighborhood_count = filtered["NEIGHBORHOOD_LABEL"].nunique()
    all_neighborhood_contributions = (
        filtered.groupby(["WEED_SERVICE", "NEIGHBORHOOD_LABEL"], dropna=False)
        .size()
        .reset_index(name="REPORT_COUNT")
    )
    neighborhood_contribution_totals = (
        all_neighborhood_contributions.groupby("NEIGHBORHOOD_LABEL")["REPORT_COUNT"]
        .sum()
        .sort_values(ascending=False)
    )
    neighborhood_names = neighborhood_contribution_totals.index.tolist()
    if selected_neighborhood_count > 8:
        shown_neighborhoods = neighborhood_names[:7] + [
            "Other selected neighborhoods"
        ]
        all_neighborhood_contributions.loc[
            ~all_neighborhood_contributions["NEIGHBORHOOD_LABEL"].isin(
                neighborhood_names[:7]
            ),
            "NEIGHBORHOOD_LABEL",
        ] = "Other selected neighborhoods"
    else:
        shown_neighborhoods = neighborhood_names
    stacked_problem = (
        all_neighborhood_contributions.groupby(
            ["WEED_SERVICE", "NEIGHBORHOOD_LABEL"], as_index=False
        )["REPORT_COUNT"]
        .sum()
    )
    stacked_problem["PROBLEM_TYPE_TOTAL"] = stacked_problem["WEED_SERVICE"].map(
        problem_profile.set_index("WEED_SERVICE")["REPORT_COUNT"]
    )
    stacked_problem["SHARE_OF_PROBLEM_TYPE"] = (
        stacked_problem["REPORT_COUNT"] / stacked_problem["PROBLEM_TYPE_TOTAL"]
    )
    stacked_problem["SHARE_OF_FILTERED_TOTAL"] = (
        stacked_problem["REPORT_COUNT"] / len(filtered)
    )
    displayed_stack_check = stacked_problem.groupby("WEED_SERVICE")[
        "REPORT_COUNT"
    ].sum()
    expected_problem_totals = problem_profile.set_index("WEED_SERVICE")[
        "REPORT_COUNT"
    ]
    assert displayed_stack_check.sort_index().to_dict() == expected_problem_totals.sort_index().to_dict()
    stacked_problem["NEIGHBORHOOD_LABEL"] = pd.Categorical(
        stacked_problem["NEIGHBORHOOD_LABEL"],
        categories=shown_neighborhoods,
        ordered=True,
    )
    stacked_problem["WEED_SERVICE"] = pd.Categorical(
        stacked_problem["WEED_SERVICE"],
        categories=problem_profile["WEED_SERVICE"].tolist(),
        ordered=True,
    )
    fig_problem = px.bar(
        stacked_problem.sort_values("WEED_SERVICE"),
        x="REPORT_COUNT",
        y="WEED_SERVICE",
        color="NEIGHBORHOOD_LABEL",
        orientation="h",
        custom_data=[
            "REPORT_COUNT",
            "SHARE_OF_PROBLEM_TYPE",
            "PROBLEM_TYPE_TOTAL",
            "SHARE_OF_FILTERED_TOTAL",
        ],
        category_orders={
            "WEED_SERVICE": problem_profile["WEED_SERVICE"].tolist(),
            "NEIGHBORHOOD_LABEL": shown_neighborhoods,
        },
        labels={
            "REPORT_COUNT": "Qualifying vegetation reports",
            "WEED_SERVICE": "Problem type",
            "NEIGHBORHOOD_LABEL": "Neighborhood",
        },
    )
    fig_problem.update_traces(
        hovertemplate=(
            "<b>Problem type: %{y}</b><br>"
            "Neighborhood: %{fullData.name}<br>"
            "Reports: %{customdata[0]:,}<br>"
            "Share of this problem type: %{customdata[1]:.1%}<br>"
            "Problem-type total: %{customdata[2]:,}<br>"
            "Share of filtered vegetation reports: %{customdata[3]:.1%}<extra></extra>"
        )
    )
    fig_problem.update_layout(
        barmode="stack",
        legend_title_text="Neighborhood",
    )

    totals_for_labels = problem_profile.sort_values(
        "PROBLEM_TYPE_RANK", ascending=False
    )
    fig_problem.add_trace(
        go.Scatter(
            x=totals_for_labels["REPORT_COUNT"],
            y=totals_for_labels["WEED_SERVICE"],
            mode="text",
            text=totals_for_labels["REPORT_COUNT"].map(lambda value: f"{value:,}"),
            textposition="middle right",
            textfont={"color": "#222222"},
            hoverinfo="skip",
            showlegend=False,
            cliponaxis=False,
        )
    )

fig_problem.update_layout(
    height=max(430, 30 * len(problem_profile) + 170),
    margin={"r": 90, "t": 70, "l": 10, "b": 20},
)


st.plotly_chart(
    fig_problem,
    use_container_width=True,
)


# ============================================================
# 14. CHART 4
# BROAD PROPERTY / SETTING FAMILY
# ============================================================

st.divider()


st.subheader(
    "Reports by property / setting family"
)


setting_profile = (
    filtered
    .groupby(
        "WEED_SETTING_FAMILY",
        dropna=False,
    )
    .size()
    .reset_index(
        name="N_REPORTS"
    )
    .sort_values(
        "N_REPORTS",
        ascending=True,
    )
)


fig_setting = px.bar(
    setting_profile,
    x="N_REPORTS",
    y="WEED_SETTING_FAMILY",
    orientation="h",
    labels={
        "N_REPORTS":
            "Reports",

        "WEED_SETTING_FAMILY":
            "Property / setting",
    },
)


fig_setting.update_layout(
    showlegend=False
)


st.plotly_chart(
    fig_setting,
    use_container_width=True,
)


# ============================================================
# 15. ADDRESS RECURRENCE / OCCURRENCE RANKING
#
# Inherits:
#   - selected year(s)
#   - selected neighborhood(s)
#   - selected weed/problem type(s)
#
# Primary ranking metric:
#   unique CSB reports per exact address
#
# Mixed weed/problem types are intentionally allowed.
# ============================================================

st.divider()


st.subheader(
    "Highest-occurrence weed / high-grass addresses"
)


st.caption(
    "Addresses are ranked by total unique reports present in the "
    "reconstructed CSB master within the current year, neighborhood, "
    "and problem-type selections. When historically incomplete years "
    "are selected, these counts are lower-bound observed histories "
    "rather than complete lifetime histories."
)


# ------------------------------------------------------------
# 15A. PREPARE ADDRESS POPULATION
# ------------------------------------------------------------

address_base = (
    filtered.copy()
)


address_base[
    "ADDRESS"
] = (
    address_base[
        "ADDRESS"
    ]
    .fillna("")
    .astype(str)
    .str.strip()
)


address_base = address_base[
    address_base[
        "ADDRESS"
    ].ne("")
].copy()


# ------------------------------------------------------------
# 15B. ADDRESS-LEVEL RANKING
# ------------------------------------------------------------

address_rank = (
    address_base
    .groupby(
        [
            "ADDRESS",
            "NEIGHBORHOOD_LABEL",
        ],
        dropna=False,
    )
    .agg(
        N_REPORTS=(
            "SERVICE_REQUEST_ID",
            "nunique",
        ),

        FIRST_YEAR=(
            "REQUEST_YEAR",
            "min",
        ),

        LAST_YEAR=(
            "REQUEST_YEAR",
            "max",
        ),

        ACTIVE_YEARS=(
            "REQUEST_YEAR",
            "nunique",
        ),

        N_PROBLEM_TYPES=(
            "WEED_SERVICE",
            "nunique",
        ),
    )
    .reset_index()
    .sort_values(
        [
            "N_REPORTS",
            "ACTIVE_YEARS",
            "LAST_YEAR",
            "ADDRESS",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
    )
    .reset_index(
        drop=True
    )
)


address_rank.insert(
    0,
    "RANK",
    range(
        1,
        len(
            address_rank
        )
        + 1,
    ),
)


address_rank[
    "REPORTS_PER_ACTIVE_YEAR"
] = (
    address_rank[
        "N_REPORTS"
    ]
    /
    address_rank[
        "ACTIVE_YEARS"
    ]
).round(
    2
)


address_rank[
    "ADDRESS_SELECTION_LABEL"
] = (
    address_rank
    .apply(
        lambda row:
            (
                f"#{int(row['RANK'])} — "
                f"{row['ADDRESS']} — "
                f"{row['NEIGHBORHOOD_LABEL']} "
                f"({int(row['N_REPORTS']):,} reports)"
            ),
        axis=1,
    )
)


# ------------------------------------------------------------
# 15C. SUMMARY METRICS
# ------------------------------------------------------------

r1, r2, r3, r4 = st.columns(
    4
)


r1.metric(
    "Ranked addresses",
    f"{len(address_rank):,}",
)


if not address_rank.empty:

    r2.metric(
        "Highest master report count",
        f"{int(address_rank['N_REPORTS'].max()):,}",
    )


    r3.metric(
        "Addresses with 2+ reports",
        f"{int((address_rank['N_REPORTS'] >= 2).sum()):,}",
    )


    r4.metric(
        "Addresses with 5+ reports",
        f"{int((address_rank['N_REPORTS'] >= 5).sum()):,}",
    )


else:

    r2.metric(
        "Highest master report count",
        "0",
    )


    r3.metric(
        "Addresses with 2+ reports",
        "0",
    )


    r4.metric(
        "Addresses with 5+ reports",
        "0",
    )


# ------------------------------------------------------------
# 15D. TOP-N CONTROL
# ------------------------------------------------------------

if not address_rank.empty:

    max_rank_display = min(
        100,
        len(
            address_rank
        ),
    )


    if (
        max_rank_display
        <= 1
    ):

        top_address_n = 1

        st.caption(
            "1 ranked address available"
        )


    else:

        top_address_n = st.slider(
            "Number of ranked addresses to display",
            min_value=1,
            max_value=max_rank_display,
            value=min(
                25,
                max_rank_display,
            ),
            step=1,
        )


    top_addresses = (
        address_rank
        .head(
            top_address_n
        )
        .copy()
    )


    # --------------------------------------------------------
    # 15E. RANKING TABLE
    # --------------------------------------------------------

    st.dataframe(
        top_addresses[
            [
                "RANK",
                "ADDRESS",
                "NEIGHBORHOOD_LABEL",
                "N_REPORTS",
                "FIRST_YEAR",
                "LAST_YEAR",
                "ACTIVE_YEARS",
                "N_PROBLEM_TYPES",
                "REPORTS_PER_ACTIVE_YEAR",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


    # --------------------------------------------------------
    # 15F. TOP-ADDRESS BAR CHART
    # --------------------------------------------------------

    top_addresses_plot = (
        top_addresses
        .sort_values(
            [
                "N_REPORTS",
                "RANK",
            ],
            ascending=[
                True,
                False,
            ],
        )
    )


    fig_address_rank = px.bar(
        top_addresses_plot,
        x="N_REPORTS",
        y="ADDRESS",
        orientation="h",
        hover_data={
            "RANK":
                True,

            "NEIGHBORHOOD_LABEL":
                True,

            "FIRST_YEAR":
                True,

            "LAST_YEAR":
                True,

            "ACTIVE_YEARS":
                True,

            "N_PROBLEM_TYPES":
                True,

            "REPORTS_PER_ACTIVE_YEAR":
                True,
        },
        labels={
            "N_REPORTS":
                "Total reports in master",

            "ADDRESS":
                "Address",

            "NEIGHBORHOOD_LABEL":
                "Neighborhood",

            "ACTIVE_YEARS":
                "Active years",

            "N_PROBLEM_TYPES":
                "Problem types",

            "REPORTS_PER_ACTIVE_YEAR":
                "Reports / active year",
        },
    )


    fig_address_rank.update_layout(
        showlegend=False
    )


    st.plotly_chart(
        fig_address_rank,
        use_container_width=True,
    )


    # --------------------------------------------------------
    # 15G. SELECT ONE OR MULTIPLE RANKED ADDRESSES
    # --------------------------------------------------------

    st.subheader(
        "Inspect ranked addresses"
    )


    selectable_addresses = (
        address_rank
        .head(
            min(
                250,
                len(
                    address_rank
                ),
            )
        )
        .copy()
    )


    selected_address_labels = st.multiselect(
        "Select ranked address(es)",
        options=selectable_addresses[
            "ADDRESS_SELECTION_LABEL"
        ].tolist(),
        help=(
            "Select one or several addresses from the ranking. "
            "The first 250 ranked addresses are available."
        ),
    )


    # --------------------------------------------------------
    # 15H. DECODE SELECTED ADDRESS + NEIGHBORHOOD COMBINATIONS
    # --------------------------------------------------------

    if selected_address_labels:

        selected_rank_rows = (
            selectable_addresses[
                selectable_addresses[
                    "ADDRESS_SELECTION_LABEL"
                ].isin(
                    selected_address_labels
                )
            ][
                [
                    "ADDRESS",
                    "NEIGHBORHOOD_LABEL",
                ]
            ]
            .drop_duplicates()
            .copy()
        )


        selected_address_data = (
            address_base
            .merge(
                selected_rank_rows,
                on=[
                    "ADDRESS",
                    "NEIGHBORHOOD_LABEL",
                ],
                how="inner",
                validate="m:1",
            )
            .copy()
        )


        # ----------------------------------------------------
        # 15I. SELECTED ADDRESS × YEAR
        # ----------------------------------------------------

        selected_annual = (
            selected_address_data
            .groupby(
                [
                    "REQUEST_YEAR",
                    "ADDRESS",
                ],
                dropna=False,
            )
            .size()
            .reset_index(
                name="N_REPORTS"
            )
        )


        fig_selected_address_year = px.bar(
            selected_annual,
            x="REQUEST_YEAR",
            y="N_REPORTS",
            color="ADDRESS",
            barmode="stack",
            labels={
                "REQUEST_YEAR":
                    "Year",

                "N_REPORTS":
                    "Reports",

                "ADDRESS":
                    "Address",
            },
        )


        fig_selected_address_year.update_layout(
            xaxis=dict(
                tickmode="linear",
                dtick=1,
            ),
            legend_title_text=(
                "Address"
            ),
        )


        st.plotly_chart(
            fig_selected_address_year,
            use_container_width=True,
        )


        # ----------------------------------------------------
        # 15J. SELECTED ADDRESS × PROBLEM TYPE
        # ----------------------------------------------------

        selected_problem_mix = (
            selected_address_data
            .groupby(
                [
                    "ADDRESS",
                    "WEED_SERVICE",
                ],
                dropna=False,
            )
            .size()
            .reset_index(
                name="N_REPORTS"
            )
        )


        fig_selected_problem_mix = px.bar(
            selected_problem_mix,
            x="N_REPORTS",
            y="ADDRESS",
            color="WEED_SERVICE",
            barmode="stack",
            orientation="h",
            labels={
                "N_REPORTS":
                    "Reports",

                "ADDRESS":
                    "Address",

                "WEED_SERVICE":
                    "Problem type",
            },
        )


        fig_selected_problem_mix.update_layout(
            legend_title_text=(
                "Problem type"
            )
        )


        st.plotly_chart(
            fig_selected_problem_mix,
            use_container_width=True,
        )


        # ----------------------------------------------------
        # 15K. EXACT REQUEST HISTORY
        # ----------------------------------------------------

        with st.expander(
            "Show report history for selected address(es)"
        ):

            address_detail_cols = [
                "SERVICE_REQUEST_ID",
                "REQUEST_DATE_LOCAL",
                "REQUEST_YEAR",
                "ADDRESS",
                "NEIGHBORHOOD_RESEARCH",
                "NEIGHBORHOOD_NAME",
                "NEIGHBORHOOD_LABEL",
                "WEED_SERVICE",
                "WEED_SETTING_FAMILY",
                "STATUS",
                "LATITUDE",
                "LONGITUDE",
            ]


            address_detail_cols = [
                column
                for column
                in address_detail_cols
                if (
                    column
                    in selected_address_data.columns
                )
            ]


            selected_detail = (
                selected_address_data[
                    address_detail_cols
                ]
                .copy()
            )


            sort_columns = [
                column
                for column
                in [
                    "ADDRESS",
                    "REQUEST_DATE_LOCAL",
                ]
                if (
                    column
                    in selected_detail.columns
                )
            ]


            if sort_columns:

                ascending_values = [
                    True
                    if column == "ADDRESS"
                    else False
                    for column
                    in sort_columns
                ]


                selected_detail = (
                    selected_detail
                    .sort_values(
                        sort_columns,
                        ascending=ascending_values,
                    )
                )


            st.dataframe(
                selected_detail,
                use_container_width=True,
                hide_index=True,
            )


else:

    st.info(
        "No usable addresses are available for the "
        "current filter combination."
    )


# ============================================================
# 16. LAYERED LOCATION MAP
#
# The vegetation points inherit every current A4B filter. The
# chronicity surface is deliberately a separate PM03 context
# layer and is not presented as vegetation-specific chronicity.
# ============================================================

st.divider()

st.subheader(
    "Vegetation locations and broader nuisance chronicity"
)

st.caption(
    "Points show filtered VEG01 locations. The heat layer shows the existing "
    "PM03 chronicity score as broader nuisance context; it is not a vegetation "
    "forecast and does not change with the selected vegetation service/type."
)

map_controls = st.columns(2)
with map_controls[0]:
    show_heat = st.checkbox(
        "Show PM03 chronicity heat layer",
        value=True,
        key="a4b_show_pm03_heat",
    )
with map_controls[1]:
    show_points = st.checkbox(
        "Show filtered vegetation points",
        value=True,
        key="a4b_show_veg_points",
    )

map_requests = filtered.merge(
    request_location,
    on="SERVICE_REQUEST_ID",
    how="left",
    validate="m:1",
)

vegetation_points = (
    map_requests
    .dropna(subset=["LOCATION_KEY"])
    .groupby("LOCATION_KEY", as_index=False)
    .agg(
        VEG_REPORTS=("SERVICE_REQUEST_ID", "nunique"),
        VEG_SERVICES=("WEED_SERVICE", lambda values: ", ".join(sorted(set(values)))),
        VEG_TYPES=("VEG_PRIMARY_BUCKET", lambda values: ", ".join(sorted(set(values)))),
        FIRST_YEAR=("REQUEST_YEAR", "min"),
        LAST_YEAR=("REQUEST_YEAR", "max"),
    )
    .merge(
        mapping_locations[
            [
                "LOCATION_KEY",
                "MAP_LATITUDE",
                "MAP_LONGITUDE",
                "REPRESENTATIVE_ADDRESS_NORMALIZED",
                "CHRONICITY_SCORE_V0",
                "CHRONICITY_PERCENTILE_V0",
            ]
        ],
        on="LOCATION_KEY",
        how="left",
        validate="1:1",
    )
    .dropna(subset=["MAP_LATITUDE", "MAP_LONGITUDE"])
)

chronicity_points = mapping_locations.dropna(
    subset=[
        "MAP_LATITUDE",
        "MAP_LONGITUDE",
        "CHRONICITY_SCORE_V0",
    ]
).copy()

if not show_heat and not show_points:
    st.info("Select at least one map layer.")
elif vegetation_points.empty and show_points:
    st.warning("No filtered vegetation locations have usable map coordinates.")
else:
    if show_heat:
        st.caption(
            f"PM03 heat context: {len(chronicity_points):,} scored locations. "
            "Displaying the full 0–100 chronicity scale; this layer remains "
            "fixed to the broader nuisance chronicity dataset."
        )

    if show_points:
        st.caption(
            f"Filtered vegetation points: {len(vegetation_points):,} locations, "
            f"{int(vegetation_points['VEG_REPORTS'].sum()):,} reports."
        )

    center_lat = (
        float(vegetation_points["MAP_LATITUDE"].mean())
        if not vegetation_points.empty
        else 38.63
    )
    center_lon = (
        float(vegetation_points["MAP_LONGITUDE"].mean())
        if not vegetation_points.empty
        else -90.23
    )
    fig_map = go.Figure()

    if show_heat and not chronicity_points.empty:
        fig_map.add_trace(
            go.Densitymapbox(
                lat=chronicity_points["MAP_LATITUDE"],
                lon=chronicity_points["MAP_LONGITUDE"],
                z=chronicity_points["CHRONICITY_SCORE_V0"],
                radius=14,
                opacity=0.34,
                zmin=0,
                zmax=100,
                colorscale=[
                    [0.00, "rgba(8, 48, 107, 0)"],
                    [0.12, "#2c7bb6"],
                    [0.38, "#00a6ca"],
                    [0.62, "#fdae61"],
                    [0.82, "#f46d43"],
                    [1.00, "#d73027"],
                ],
                name="PM03 chronicity context",
                hovertemplate="PM03 chronicity score: %{z:.1f}<extra></extra>",
                showscale=True,
                colorbar={"title": "PM03 chronicity"},
            )
        )
        if show_heat:
            fig_map.add_trace(
                go.Scattermapbox(
                    lat=chronicity_points["MAP_LATITUDE"],
                    lon=chronicity_points["MAP_LONGITUDE"],
                    mode="markers",
                    name="Chronicity detail",
                    marker={
                        "size": 3,
                        "color": chronicity_points["CHRONICITY_SCORE_V0"],
                        "colorscale": [
                            [0.00, "rgba(8, 48, 107, 0)"],
                            [0.12, "#2c7bb6"],
                            [0.38, "#00a6ca"],
                            [0.62, "#fdae61"],
                            [0.82, "#f46d43"],
                            [1.00, "#d73027"],
                        ],
                        "cmin": 0,
                        "cmax": 100,
                        "opacity": 0.16,
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    if show_points and not vegetation_points.empty:
        points = vegetation_points.copy()
        points["POINT_SIZE"] = 6 + points["VEG_REPORTS"].clip(upper=30) * 0.25
        fig_map.add_trace(
            go.Scattermapbox(
                lat=points["MAP_LATITUDE"],
                lon=points["MAP_LONGITUDE"],
                mode="markers",
                name="Filtered VEG01 locations",
                marker={
                    "size": points["POINT_SIZE"],
                    "color": "#202020",
                    "opacity": 0.82,
                },
                customdata=points[
                    [
                        "REPRESENTATIVE_ADDRESS_NORMALIZED",
                        "VEG_REPORTS",
                        "VEG_SERVICES",
                        "VEG_TYPES",
                        "FIRST_YEAR",
                        "LAST_YEAR",
                        "CHRONICITY_SCORE_V0",
                        "CHRONICITY_PERCENTILE_V0",
                    ]
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Vegetation reports: %{customdata[1]}<br>"
                    "Services: %{customdata[2]}<br>"
                    "Vegetation types: %{customdata[3]}<br>"
                    "Years: %{customdata[4]:.0f}–%{customdata[5]:.0f}<br>"
                    "PM03 chronicity: %{customdata[6]:.1f}<br>"
                    "PM03 percentile: %{customdata[7]:.1f}<extra></extra>"
                ),
            )
        )

    fig_map.update_layout(
        mapbox={
            "style": "open-street-map",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 10.5,
        },
        height=700,
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        legend={"orientation": "h", "y": 1.02, "x": 0},
    )
    st.plotly_chart(fig_map, use_container_width=True)


# ============================================================
# 17. CHRONICITY COMPARISON
# ============================================================

st.divider()

st.subheader(
    "Chronicity Comparison"
)

st.caption(
    "The same VEG01 vegetation locations are displayed on each map. The chronicity "
    "surface changes; the vegetation observations do not."
)

comparison_controls = st.columns(2)
with comparison_controls[0]:
    show_comparison = st.checkbox(
        "Show chronicity comparison",
        value=False,
        key="a4b_show_chronicity_comparison",
    )
with comparison_controls[1]:
    show_delta = st.checkbox(
        "Show Δ chronicity map",
        value=False,
        key="a4b_show_chronicity_delta",
        disabled=not show_comparison,
    )

show_comparison_points = st.checkbox(
    "Show VEG01 vegetation points on comparison maps",
    value=True,
    key="a4b_show_comparison_veg_points",
    disabled=not show_comparison,
)

if show_comparison:
    comparison_map_data = chronicity_comparison.merge(
        mapping_locations[
            [
                "LOCATION_KEY",
                "MAP_LATITUDE",
                "MAP_LONGITUDE",
            ]
        ],
        on="LOCATION_KEY",
        how="left",
        validate="1:1",
    )
    comparison_map_data = comparison_map_data.dropna(
        subset=["MAP_LATITUDE", "MAP_LONGITUDE", "C_INCLUSIVE", "C_NO_VEGETATION"]
    ).copy()
    comparison_map_data = comparison_map_data[
        comparison_map_data["C_INCLUSIVE"].ge(20)
        | comparison_map_data["C_NO_VEGETATION"].ge(20)
    ].copy()

    if comparison_map_data.empty:
        st.warning("No matched chronicity locations have usable map coordinates.")
    else:
        comparison_points = vegetation_points[
            [
                "MAP_LATITUDE",
                "MAP_LONGITUDE",
                "VEG_REPORTS",
                "REPRESENTATIVE_ADDRESS_NORMALIZED",
                "CHRONICITY_SCORE_V0",
                "CHRONICITY_PERCENTILE_V0",
            ]
        ].copy()
        comparison_points = comparison_points.dropna(
            subset=["MAP_LATITUDE", "MAP_LONGITUDE"]
        )

        comparison_center = {
            "lat": float(comparison_map_data["MAP_LATITUDE"].mean()),
            "lon": float(comparison_map_data["MAP_LONGITUDE"].mean()),
        }
        chronicity_palette = [
            [0.00, "rgba(8, 48, 107, 0)"],
            [0.12, "#2c7bb6"],
            [0.38, "#00a6ca"],
            [0.62, "#fdae61"],
            [0.82, "#f46d43"],
            [1.00, "#d73027"],
        ]

        def comparison_map(score_column, title, colorbar_title, delta=False):
            figure = go.Figure()
            heat_data = comparison_map_data.dropna(subset=[score_column]).copy()
            if delta:
                delta_limit = max(
                    1.0,
                    float(
                        np.nanquantile(
                            np.abs(comparison_map_data["DELTA_C"]),
                            0.98,
                        )
                    ),
                )
                figure.add_trace(
                    go.Densitymapbox(
                        lat=heat_data["MAP_LATITUDE"],
                        lon=heat_data["MAP_LONGITUDE"],
                        z=heat_data[score_column],
                        radius=14,
                        opacity=0.34,
                        zmin=-delta_limit,
                        zmax=delta_limit,
                        colorscale=[
                            [0.00, "#2166ac"],
                            [0.50, "#f7f7f7"],
                            [1.00, "#b2182b"],
                        ],
                        name="Delta sensitivity",
                        showscale=True,
                        colorbar={"title": colorbar_title},
                    )
                )
                figure.add_trace(
                    go.Scattermapbox(
                        lat=heat_data["MAP_LATITUDE"],
                        lon=heat_data["MAP_LONGITUDE"],
                        mode="markers",
                        name="Delta location values",
                        marker={
                            "size": 3,
                            "color": heat_data[score_column],
                            "colorscale": [
                                [0.00, "#2166ac"],
                                [0.50, "#f7f7f7"],
                                [1.00, "#b2182b"],
                            ],
                            "cmin": -delta_limit,
                            "cmax": delta_limit,
                            "opacity": 0.24,
                        },
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
            else:
                figure.add_trace(
                    go.Densitymapbox(
                        lat=heat_data["MAP_LATITUDE"],
                        lon=heat_data["MAP_LONGITUDE"],
                        z=heat_data[score_column],
                        radius=14,
                        opacity=0.34,
                        zmin=0,
                        zmax=100,
                        colorscale=chronicity_palette,
                        name=title,
                        showscale=True,
                        colorbar={"title": colorbar_title},
                    )
                )
                figure.add_trace(
                    go.Scattermapbox(
                        lat=heat_data["MAP_LATITUDE"],
                        lon=heat_data["MAP_LONGITUDE"],
                        mode="markers",
                        name="Chronicity location values",
                        marker={
                            "size": 3,
                            "color": heat_data[score_column],
                            "colorscale": chronicity_palette,
                            "cmin": 0,
                            "cmax": 100,
                            "opacity": 0.16,
                        },
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
            if show_comparison_points and not comparison_points.empty:
                figure.add_trace(
                    go.Scattermapbox(
                        lat=comparison_points["MAP_LATITUDE"],
                        lon=comparison_points["MAP_LONGITUDE"],
                        mode="markers",
                        name="VEG01 locations",
                                marker={
                                    "size": 6 + comparison_points["VEG_REPORTS"].clip(upper=30) * 0.25,
                                    "color": "#202020",
                                    "opacity": 0.82,
                                },
                        customdata=comparison_points[
                            [
                                "REPRESENTATIVE_ADDRESS_NORMALIZED",
                                "VEG_REPORTS",
                            ]
                        ],
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            "VEG01 reports: %{customdata[1]}<extra></extra>"
                        ),
                    )
                )
            figure.update_layout(
                title={"text": title, "font": {"size": 14}},
                mapbox={
                    "style": "open-street-map",
                    "center": comparison_center,
                    "zoom": 10.5,
                },
                height=640,
                margin={"r": 0, "t": 42, "l": 0, "b": 0},
                legend={"orientation": "h", "y": 1.01, "x": 0},
                uirevision="a4b-chronicity-comparison",
            )
            return figure

        comparison_figures = [
            comparison_map(
                "C_INCLUSIVE",
                "All-Inclusive Chronicity",
                "Chronicity score",
            ),
            comparison_map(
                "C_NO_VEGETATION",
                "Vegetation-Excluded Chronicity",
                "Chronicity score",
            ),
        ]
        if show_delta:
            comparison_figures.append(
                comparison_map(
                    "DELTA_C",
                    "Δ Chronicity: Inclusive minus Vegetation-Excluded",
                    "Δ chronicity",
                    delta=True,
                )
            )

        figure_json = [
            json.dumps(
                figure.to_plotly_json(),
                cls=PlotlyJSONEncoder,
            )
            for figure in comparison_figures
        ]
        map_labels = [
            "All-Inclusive Chronicity",
            "Vegetation-Excluded Chronicity",
        ]
        if show_delta:
            map_labels.append("Δ Chronicity")
        component_id = "a4b_chronicity_comparison_" + str(len(comparison_figures))
        html = f"""
        <style>
          body {{ margin: 0; font-family: sans-serif; }}
          .comparison-grid {{ display: grid; grid-template-columns: repeat({len(comparison_figures)}, minmax(0, 1fr)); gap: 10px; }}
          .comparison-map {{ min-width: 0; }}
          .comparison-label {{ font-weight: 600; font-size: 14px; margin: 2px 0 4px; }}
          @media (max-width: 1050px) {{ .comparison-grid {{ grid-template-columns: 1fr; }} }}
        </style>
        <div id="{component_id}" class="comparison-grid">
          {''.join(f'<div class="comparison-map"><div class="comparison-label">{label}</div><div id="{component_id}_{index}"></div></div>' for index, label in enumerate(map_labels))}
        </div>
        <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
        <script>
          const comparisonFigures = [{','.join(figure_json)}];
          const comparisonIds = [{','.join(json.dumps(f'{component_id}_{index}') for index in range(len(comparison_figures)))}];
          const config = {{responsive: true, displaylogo: false, scrollZoom: true}};
          Promise.all(comparisonFigures.map((figure, index) =>
            Plotly.newPlot(comparisonIds[index], figure.data, figure.layout, config)
          )).then(() => {{
            let synchronizing = false;
            comparisonIds.forEach((sourceId) => {{
              document.getElementById(sourceId).on('plotly_relayout', (event) => {{
                if (synchronizing) return;
                const update = {{}};
                if (event['mapbox.center']) update['mapbox.center'] = event['mapbox.center'];
                if (event['mapbox.zoom'] !== undefined) update['mapbox.zoom'] = event['mapbox.zoom'];
                if (event['mapbox.center.lat'] !== undefined || event['mapbox.center.lon'] !== undefined) {{
                  update['mapbox.center'] = {{
                    lat: event['mapbox.center.lat'],
                    lon: event['mapbox.center.lon']
                  }};
                }}
                if (Object.keys(update).length === 0) return;
                synchronizing = true;
                Promise.all(comparisonIds.filter((targetId) => targetId !== sourceId).map((targetId) =>
                  Plotly.relayout(targetId, update)
                )).finally(() => {{ synchronizing = false; }});
              }});
            }});
          }});
        </script>
        """
        components.html(html, height=660 if not show_delta else 1280, scrolling=False)
        st.caption(
            f"Comparison QA: inclusive={int((chronicity_comparison['C_INCLUSIVE'].notna()).sum()):,}; "
            f"excluded={int((chronicity_comparison['C_NO_VEGETATION'].notna()).sum()):,}; "
            f"matched={int((chronicity_comparison['_MATCH_STATUS'].eq('both')).sum()):,}; "
            f"VEG01 points={len(comparison_points):,}. Shared chronicity scale: 0–100."
        )


# ============================================================
# 18. VEGETATION / CHRONICITY RELATIONSHIPS
# ============================================================

st.divider()

st.subheader(
    "Vegetation reports and chronicity"
)

st.caption(
    "Vegetation counts respond to the current year, neighborhood, and problem "
    "filters. PM03 chronicity is a fixed broader nuisance score attached to each "
    "canonical location; it is not recalculated by these vegetation filters."
)

relationship_request_counts = (
    filtered[["SERVICE_REQUEST_ID", "REQUEST_YEAR"]]
    .merge(
        request_location,
        on="SERVICE_REQUEST_ID",
        how="left",
        validate="m:1",
    )
    .dropna(subset=["LOCATION_KEY"])
    .groupby("LOCATION_KEY", as_index=False)
    .agg(
        FILTERED_VEG_REPORTS=("SERVICE_REQUEST_ID", "nunique"),
        FILTERED_VEG_ACTIVE_YEARS=("REQUEST_YEAR", "nunique"),
    )
)

# Start with every PM03-scored location. A left join is essential here:
# locations with no matching filtered VEG01 report must remain as zeroes.
relationship_data = chronicity_comparison[
    ["LOCATION_KEY", "C_INCLUSIVE"]
].rename(columns={"C_INCLUSIVE": "CHRONICITY_SCORE_V0"}).merge(
    scored_location_geography,
    on="LOCATION_KEY",
    how="left",
    validate="1:1",
).merge(
    relationship_request_counts,
    on="LOCATION_KEY",
    how="left",
    validate="1:1",
)
unmatched_scored_locations = int(
    relationship_data["CHRONICITY_SCORE_V0"].isna().sum()
)
relationship_data["FILTERED_VEG_REPORTS"] = relationship_data[
    "FILTERED_VEG_REPORTS"
].fillna(0).astype(int)
relationship_data["FILTERED_VEG_ACTIVE_YEARS"] = relationship_data[
    "FILTERED_VEG_ACTIVE_YEARS"
].fillna(0).astype(int)
relationship_data = relationship_data.merge(
    mapping_locations[
        ["LOCATION_KEY", "REPRESENTATIVE_ADDRESS_NORMALIZED"]
    ].drop_duplicates("LOCATION_KEY"),
    on="LOCATION_KEY",
    how="left",
    validate="1:1",
)

location_labels = relationship_data[
    ["LOCATION_KEY", "REPRESENTATIVE_ADDRESS_NORMALIZED"]
].copy()
location_labels["LOCATION_LABEL"] = (
    location_labels["REPRESENTATIVE_ADDRESS_NORMALIZED"].fillna("Unknown address")
    + " | "
    + location_labels["LOCATION_KEY"]
)

relationship_controls = st.columns(2)
with relationship_controls[0]:
    location_scope = st.radio(
        "Locations included",
        ["All scored locations", "VEG01-positive locations", "Select locations"],
        key="a4b_relationship_location_scope",
    )
with relationship_controls[1]:
    relationship_measure = st.radio(
        "Vegetation measure",
        ["Filtered report count", "Reports per active year"],
        key="a4b_relationship_measure",
    )

display_controls = st.columns(3)
with display_controls[0]:
    chronicity_display = st.selectbox(
        "Chronicity display measure",
        [
            "Deviation from citywide median",
            "Raw Chronicity Score",
            "Absolute deviation from citywide median",
        ],
        key="a4b_chronicity_display_measure",
    )
with display_controls[1]:
    chronicity_baseline_scope = st.selectbox(
        "Baseline",
        ["Citywide PM03 median", "Current filtered geography median"],
        key="a4b_chronicity_baseline",
    )
with display_controls[2]:
    relationship_aggregation = st.selectbox(
        "Aggregation",
        ["Median", "Mean"],
        key="a4b_relationship_aggregation",
    )

vegetation_x_axis = st.selectbox(
    "Vegetation x-axis / grouping",
    ["Count bins", "Log-scaled count", "Raw count"],
    key="a4b_vegetation_x_axis",
)

if location_scope == "VEG01-positive locations":
    relationship_data = relationship_data[
        relationship_data["FILTERED_VEG_REPORTS"].ge(1)
    ].copy()
elif location_scope == "Select locations":
    selected_location_labels = st.multiselect(
        "Select one or more locations",
        options=location_labels["LOCATION_LABEL"].tolist(),
        key="a4b_relationship_selected_locations",
    )
    selected_keys = set(
        location_labels.loc[
            location_labels["LOCATION_LABEL"].isin(selected_location_labels),
            "LOCATION_KEY",
        ]
    )
    relationship_data = relationship_data[
        relationship_data["LOCATION_KEY"].isin(selected_keys)
    ].copy()

if relationship_measure == "Reports per active year":
    relationship_data["VEGETATION_MEASURE"] = (
        relationship_data["FILTERED_VEG_REPORTS"]
        / relationship_data["FILTERED_VEG_ACTIVE_YEARS"].replace(0, pd.NA)
    )
    relationship_axis_label = "Filtered vegetation reports per active year"
else:
    relationship_data["VEGETATION_MEASURE"] = relationship_data[
        "FILTERED_VEG_REPORTS"
    ]
    relationship_axis_label = "Filtered vegetation reports"

relationship_data = relationship_data.dropna(
    subset=["CHRONICITY_SCORE_V0"]
).copy()

if chronicity_baseline_scope == "Citywide PM03 median":
    chronicity_baseline = chronicity_comparison["C_INCLUSIVE"].median()
else:
    chronicity_baseline = relationship_data["CHRONICITY_SCORE_V0"].median()

relationship_data["CHRONICITY_DEVIATION"] = (
    relationship_data["CHRONICITY_SCORE_V0"] - chronicity_baseline
)
relationship_data["ABS_CHRONICITY_DEVIATION"] = relationship_data[
    "CHRONICITY_DEVIATION"
].abs()
relationship_data["LOG_VEG_COUNT"] = np.log1p(
    relationship_data["FILTERED_VEG_REPORTS"]
)

citywide_top10_threshold = chronicity_comparison["C_INCLUSIVE"].quantile(0.90)
relationship_data["TOP_10_CHRONICITY"] = relationship_data[
    "CHRONICITY_SCORE_V0"
].ge(citywide_top10_threshold)

if chronicity_display == "Raw Chronicity Score":
    display_column = "CHRONICITY_SCORE_V0"
    display_axis_label = "PM03 Chronicity Score"
elif chronicity_display == "Absolute deviation from citywide median":
    display_column = "ABS_CHRONICITY_DEVIATION"
    display_axis_label = "Absolute chronicity deviation from citywide median"
else:
    display_column = "CHRONICITY_DEVIATION"
    display_axis_label = "Chronicity deviation from citywide median"

if vegetation_x_axis == "Count bins":
    count_bin_order = ["0", "1", "2", "3", "4–5", "6–10", "11–20", "21–40", "41+"]
    relationship_data["VEGETATION_COUNT_BIN"] = pd.cut(
        relationship_data["FILTERED_VEG_REPORTS"],
        bins=[-1, 0, 1, 2, 3, 5, 10, 20, 40, np.inf],
        labels=count_bin_order,
    )
    plot_data = relationship_data.dropna(subset=["VEGETATION_COUNT_BIN"]).copy()
    grouped = plot_data.groupby("VEGETATION_COUNT_BIN", observed=False)
    band_relationship = grouped.agg(
        N_LOCATIONS=("LOCATION_KEY", "size"),
        MEDIAN_VEG_COUNT=("FILTERED_VEG_REPORTS", "median"),
        MEDIAN_CHRONICITY=("CHRONICITY_SCORE_V0", "median"),
        MEAN_CHRONICITY=("CHRONICITY_SCORE_V0", "mean"),
        MEDIAN_DEVIATION=("CHRONICITY_DEVIATION", "median"),
        MEAN_DEVIATION=("CHRONICITY_DEVIATION", "mean"),
        P25_CHRONICITY=("CHRONICITY_SCORE_V0", lambda s: s.quantile(.25)),
        P75_CHRONICITY=("CHRONICITY_SCORE_V0", lambda s: s.quantile(.75)),
        PCT_TOP_10_CHRONICITY=("TOP_10_CHRONICITY", "mean"),
        MEDIAN_DISPLAY=(display_column, "median"),
        MEAN_DISPLAY=(display_column, "mean"),
    ).reindex(count_bin_order).reset_index()
    band_relationship["PCT_TOP_10_CHRONICITY"] *= 100
    band_relationship["PLOT_VALUE"] = band_relationship[
        "MEDIAN_DISPLAY" if relationship_aggregation == "Median" else "MEAN_DISPLAY"
    ]
    x_column = "VEGETATION_COUNT_BIN"
    x_axis_label = "Vegetation reports at location"
else:
    plot_data = relationship_data.copy()
    if vegetation_x_axis == "Log-scaled count":
        x_column = "LOG_VEG_COUNT"
        x_axis_label = "log1p(filtered vegetation reports)"
    else:
        x_column = "FILTERED_VEG_REPORTS"
        x_axis_label = "Filtered vegetation reports"
    band_relationship = pd.DataFrame()

if relationship_data.empty:
    st.info("No scored locations match the relationship controls.")
else:
    chart_col, summary_col = st.columns([3, 1])
    with summary_col:
        summary_col.metric("Locations tested", f"{len(relationship_data):,}")
        summary_col.metric(
            "Zero-count locations",
            f"{int(relationship_data['FILTERED_VEG_REPORTS'].eq(0).sum()):,}",
        )
        summary_col.metric(
            "Positive-count locations",
            f"{int(relationship_data['FILTERED_VEG_REPORTS'].ge(1).sum()):,}",
        )
        st.caption(
            f"PM03 scored: {len(chronicity_comparison):,}; "
            f"baseline: {chronicity_baseline:.2f}; "
            f"unmatched location IDs: {unmatched_scored_locations:,}"
        )

    with chart_col:
        if vegetation_x_axis == "Count bins":
            figure = go.Figure()
            figure.add_trace(go.Scatter(
                x=band_relationship[x_column],
                y=band_relationship["PLOT_VALUE"],
                mode="lines+markers",
                name=relationship_aggregation,
                customdata=band_relationship[[
                    "N_LOCATIONS", "MEDIAN_VEG_COUNT", "MEDIAN_CHRONICITY",
                    "MEAN_CHRONICITY", "MEDIAN_DEVIATION", "MEAN_DEVIATION",
                    "P25_CHRONICITY", "P75_CHRONICITY", "PCT_TOP_10_CHRONICITY",
                ]],
                hovertemplate=(
                    "<b>Vegetation bin: %{x}</b><br>"
                    "N locations: %{customdata[0]}<br>"
                    "Median vegetation count: %{customdata[1]:.1f}<br>"
                    "Median Chronicity Score: %{customdata[2]:.2f}<br>"
                    "Mean Chronicity Score: %{customdata[3]:.2f}<br>"
                    "Median deviation: %{customdata[4]:.2f}<br>"
                    "Mean deviation: %{customdata[5]:.2f}<br>"
                    "P25/P75 Chronicity: %{customdata[6]:.2f} / %{customdata[7]:.2f}<br>"
                    "PM03 top 10%: %{customdata[8]:.1f}%<extra></extra>"
                ),
            ))
            figure.update_xaxes(categoryorder="array", categoryarray=count_bin_order)
        else:
            figure = px.scatter(
                plot_data,
                x=x_column,
                y=display_column,
                opacity=0.22,
                labels={x_column: x_axis_label, display_column: display_axis_label},
                hover_data={"LOCATION_KEY": True, "FILTERED_VEG_REPORTS": True, display_column: ":.2f"},
            )
        figure.update_layout(title="Vegetation recurrence and chronicity deviation", height=520)
        if display_column == "CHRONICITY_DEVIATION":
            figure.add_hline(y=0, line_dash="dot", annotation_text="Citywide median")
        st.plotly_chart(figure, use_container_width=True)

    if vegetation_x_axis == "Count bins":
        st.dataframe(band_relationship, use_container_width=True, hide_index=True)

    st.caption(
        "The displayed trend is an empirical summary, not a causal effect. "
        "Deviation is Chronicity Score minus the selected fixed baseline; translating "
        "the score changes the intercept but not Pearson r, Spearman rho, or slope."
    )

    stats_rows = []
    for label, x_values in [
        ("Raw vegetation count", relationship_data["FILTERED_VEG_REPORTS"]),
        ("log1p vegetation count", relationship_data["LOG_VEG_COUNT"]),
    ]:
        valid = pd.DataFrame({"X": x_values, "Y": relationship_data["CHRONICITY_SCORE_V0"]}).dropna()
        fit = linregress(valid["X"], valid["Y"])
        stats_rows.append({"VEGETATION_MEASURE": label, "N": len(valid), "PEARSON_R": valid.corr().iloc[0, 1], "SPEARMAN_RHO": valid.corr(method="spearman").iloc[0, 1], "SLOPE": fit.slope, "INTERCEPT": fit.intercept, "R2": fit.rvalue ** 2, "P_VALUE": fit.pvalue})
    st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)

    st.dataframe(
        relationship_data.sort_values(
            ["FILTERED_VEG_REPORTS", "CHRONICITY_SCORE_V0"],
            ascending=False,
        )[
            [
                "LOCATION_KEY",
                "REPRESENTATIVE_ADDRESS_NORMALIZED",
                "FILTERED_VEG_REPORTS",
                "CHRONICITY_DEVIATION",
                "CHRONICITY_SCORE_V0",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 18. OPTIONAL FILTERED DATA PREVIEW
# ============================================================

st.divider()


with st.expander(
    "Show filtered records"
):

    preview_cols = [
        "SERVICE_REQUEST_ID",
        "REQUEST_DATE_LOCAL",
        "REQUEST_YEAR",
        "WEED_SERVICE",
        "WEED_SETTING_FAMILY",
        "ADDRESS",
        "NEIGHBORHOOD_RESEARCH",
        "NEIGHBORHOOD_NAME",
        "NEIGHBORHOOD_LABEL",
        "WARD_RESEARCH",
        "LATITUDE",
        "LONGITUDE",
    ]


    preview_cols = [
        column
        for column
        in preview_cols
        if (
            column
            in filtered.columns
        )
    ]


    preview = (
        filtered[
            preview_cols
        ]
        .copy()
    )


    if (
        "REQUEST_DATE_LOCAL"
        in preview.columns
    ):

        preview = (
            preview
            .sort_values(
                "REQUEST_DATE_LOCAL",
                ascending=False,
            )
        )


    st.dataframe(
        preview,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 19. CSB CATEGORY CONCENTRATION AND CHRONICITY ASSOCIATION
# ============================================================

category_requests, category_scores = load_category_data(
    MASTER_PATH,
    REQUEST_LOCATION_PATH,
    ORIGINAL_CHRONICITY_PATH,
    EXCLUDED_CHRONICITY_PATH,
    NEIGHBORHOOD_LABEL_PATH,
)

render_category_analysis(
    category_requests,
    category_scores,
    all_years,
    all_neighborhoods,
    selected_years,
    selected_neighborhoods,
)


# ============================================================
# 20. FOOTNOTE
# ============================================================

st.caption(
    "Current universe is the high-confidence grass/weed population "
    "identified in VEG01-A4. Ordinary tree/forestry requests remain "
    "excluded from this dashboard. Historical QA01 findings apply: "
    "2008–2012 have severe source undercoverage; 2013 is transitional; "
    "2014–2016 have broad coverage with residual omissions; 2017+ is "
    "the best-supported source period. 2026 is a partial calendar year."
)


