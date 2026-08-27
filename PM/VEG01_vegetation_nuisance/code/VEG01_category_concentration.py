"""CSB category concentration and chronicity association analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import linregress, pearsonr, spearmanr


COVERAGE_OPTIONS = {
    "Top 1%": 0.01,
    "Top 5%": 0.05,
    "Top 10%": 0.10,
    "Top 25%": 0.25,
    "Top 33%": 0.33,
    "Top 50%": 0.50,
    "Top 66%": 0.66,
    "Top 75%": 0.75,
    "Top 90%": 0.90,
    "Top 95%": 0.95,
    "Top 99%": 0.99,
    "100% / All Categories": 1.00,
}


@st.cache_data
def load_category_data(
    master_path: Path,
    request_location_path: Path,
    inclusive_path: Path,
    excluded_path: Path,
    neighborhood_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load canonical request fields and fixed PM03 location scores."""
    requests = pd.read_parquet(
        master_path,
        columns=[
            "SERVICE_REQUEST_ID",
            "SERVICE_NAME",
            "REQUEST_YEAR",
            "NEIGHBORHOOD_RESEARCH",
        ],
    )
    requests["REQUEST_YEAR"] = pd.to_numeric(
        requests["REQUEST_YEAR"], errors="coerce"
    ).astype("Int64")
    requests["NEIGHBORHOOD_RESEARCH"] = pd.to_numeric(
        requests["NEIGHBORHOOD_RESEARCH"], errors="coerce"
    ).astype("Int64")
    requests["CATEGORY"] = (
        requests["SERVICE_NAME"]
        .fillna("UNNAMED / LEGACY SERVICE")
        .astype(str)
        .str.strip()
    )
    requests.loc[requests["CATEGORY"].eq(""), "CATEGORY"] = (
        "UNNAMED / LEGACY SERVICE"
    )

    neighborhoods = pd.read_csv(
        neighborhood_path,
        usecols=["NEIGHBORHOOD_RESEARCH", "NEIGHBORHOOD_RESEARCH_NAME"],
    ).rename(columns={"NEIGHBORHOOD_RESEARCH_NAME": "NEIGHBORHOOD_NAME"})
    neighborhoods["NEIGHBORHOOD_RESEARCH"] = pd.to_numeric(
        neighborhoods["NEIGHBORHOOD_RESEARCH"], errors="coerce"
    ).astype("Int64")
    neighborhoods = neighborhoods.drop_duplicates("NEIGHBORHOOD_RESEARCH")
    requests = requests.merge(
        neighborhoods,
        on="NEIGHBORHOOD_RESEARCH",
        how="left",
        validate="m:1",
    )
    requests["NEIGHBORHOOD_LABEL"] = requests.apply(
        lambda row: (
            f"{int(row['NEIGHBORHOOD_RESEARCH'])} — {row['NEIGHBORHOOD_NAME']}"
            if pd.notna(row["NEIGHBORHOOD_RESEARCH"])
            and pd.notna(row["NEIGHBORHOOD_NAME"])
            and str(row["NEIGHBORHOOD_NAME"]).strip()
            else "UNKNOWN"
        ),
        axis=1,
    )

    request_location = pd.read_parquet(
        request_location_path,
        columns=["SERVICE_REQUEST_ID", "LOCATION_KEY"],
    ).drop_duplicates("SERVICE_REQUEST_ID")
    requests = requests.merge(
        request_location,
        on="SERVICE_REQUEST_ID",
        how="left",
        validate="m:1",
    )

    inclusive = pd.read_parquet(
        inclusive_path,
        columns=["LOCATION_KEY", "CORE_CHRONICITY_SCORE_V0"],
    ).rename(columns={"CORE_CHRONICITY_SCORE_V0": "INCLUSIVE_CHRONICITY"})
    excluded = pd.read_csv(
        excluded_path,
        usecols=["LOCATION_KEY", "BROAD_SCORE"],
    ).rename(columns={"BROAD_SCORE": "VEGETATION_EXCLUDED_CHRONICITY"})
    scores = inclusive.merge(
        excluded,
        on="LOCATION_KEY",
        how="outer",
        validate="1:1",
    )
    return requests, scores


def category_frequency_table(requests: pd.DataFrame) -> pd.DataFrame:
    """Rank categories by request volume; cumulative percentages use requests, not names."""
    table = (
        requests.groupby("CATEGORY", dropna=False)
        .size()
        .rename("REQUEST_COUNT")
        .reset_index()
        .sort_values(["REQUEST_COUNT", "CATEGORY"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total = table["REQUEST_COUNT"].sum()
    table["PERCENT_OF_REQUESTS"] = table["REQUEST_COUNT"] / total * 100
    table["CUMULATIVE_REQUEST_COUNT"] = table["REQUEST_COUNT"].cumsum()
    table["CUMULATIVE_PERCENT"] = table["CUMULATIVE_REQUEST_COUNT"] / total * 100
    table["RANK"] = np.arange(1, len(table) + 1)
    return table


def select_cumulative_coverage(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Keep the category crossing the request-share threshold."""
    if table.empty:
        return table.copy()
    crossing = table["CUMULATIVE_PERCENT"].ge(threshold * 100)
    end = int(np.flatnonzero(crossing.to_numpy())[0]) + 1 if crossing.any() else len(table)
    return table.head(end).copy()


def aggregate_location_categories(
    requests: pd.DataFrame,
    scores: pd.DataFrame,
    categories: list[str],
) -> pd.DataFrame:
    selected = requests[requests["CATEGORY"].isin(categories)].copy()
    counts = (
        selected.dropna(subset=["LOCATION_KEY"])
        .groupby(["LOCATION_KEY", "CATEGORY"])
        .size()
        .unstack(fill_value=0)
    )
    counts = counts.reindex(columns=categories, fill_value=0)
    counts.columns = [f"CATEGORY_{index}" for index in range(len(categories))]
    result = scores.merge(counts, left_on="LOCATION_KEY", right_index=True, how="left")
    for column in counts.columns:
        result[column] = result[column].fillna(0).astype(int)
    return result


def binned_trends(data: pd.DataFrame, score_column: str, count_columns: list[str]) -> pd.DataFrame:
    valid = data.dropna(subset=[score_column]).copy()
    if valid.empty:
        return pd.DataFrame()
    bin_count = min(20, max(1, valid[score_column].nunique()))
    valid["SCORE_BIN"] = pd.qcut(
        valid[score_column].rank(method="first"),
        q=bin_count,
        labels=False,
        duplicates="drop",
    )
    rows = []
    for score_bin, group in valid.groupby("SCORE_BIN", observed=False):
        row = {
            "BIN": int(score_bin) + 1,
            "SCORE_MIDPOINT": group[score_column].mean(),
            "N_LOCATIONS": len(group),
        }
        for index, column in enumerate(count_columns):
            row[f"CATEGORY_{index}_MEAN"] = group[column].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def association_statistics(data: pd.DataFrame, score_column: str, count_columns: list[str], categories: list[str]) -> pd.DataFrame:
    rows = []
    for index, (category, count_column) in enumerate(zip(categories, count_columns)):
        valid = data[[score_column, count_column]].dropna()
        if len(valid) < 2 or valid[score_column].nunique() < 2 or valid[count_column].nunique() < 2:
            rows.append({"CATEGORY": category, "N": len(valid), "PEARSON_R": np.nan, "SPEARMAN_RHO": np.nan, "SLOPE": np.nan, "INTERCEPT": np.nan, "R2": np.nan, "P_VALUE": np.nan})
            continue
        linear = linregress(valid[score_column], valid[count_column])
        rows.append({
            "CATEGORY": category,
            "N": len(valid),
            "PEARSON_R": pearsonr(valid[score_column], valid[count_column]).statistic,
            "SPEARMAN_RHO": spearmanr(valid[score_column], valid[count_column]).statistic,
            "SLOPE": linear.slope,
            "INTERCEPT": linear.intercept,
            "R2": linear.rvalue ** 2,
            "P_VALUE": linear.pvalue,
        })
    return pd.DataFrame(rows)


def category_pair_statistics(data: pd.DataFrame, x_column: str, y_column: str) -> dict[str, float]:
    valid = data[[x_column, y_column]].dropna()
    if len(valid) < 2 or valid[x_column].nunique() < 2 or valid[y_column].nunique() < 2:
        return {"N": len(valid), "PEARSON_R": np.nan, "SPEARMAN_RHO": np.nan, "R2": np.nan, "SLOPE": np.nan, "INTERCEPT": np.nan}
    linear = linregress(valid[x_column], valid[y_column])
    return {"N": len(valid), "PEARSON_R": pearsonr(valid[x_column], valid[y_column]).statistic, "SPEARMAN_RHO": spearmanr(valid[x_column], valid[y_column]).statistic, "R2": linear.rvalue ** 2, "SLOPE": linear.slope, "INTERCEPT": linear.intercept}


def _qa_figures(data: pd.DataFrame, score_column: str, count_columns: list[str]) -> None:
    """Provide lightweight direct-execution QA plots without writing artifacts."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    data[count_columns].sum(axis=1).plot.hist(ax=axes[0], bins=30, color="#3f6f8f")
    axes[0].set_title("Category requests per location")
    data[score_column].plot.hist(ax=axes[1], bins=30, color="#c43d3d")
    axes[1].set_title(score_column)
    corr = data[[score_column, *count_columns]].corr()
    axes[2].imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    axes[2].set_title("Association matrix")
    axes[2].set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=7)
    axes[2].set_yticks(range(len(corr)), corr.columns, fontsize=7)
    figure.tight_layout()
    plt.show()
    plt.close(figure)


def render_category_analysis(
    requests: pd.DataFrame,
    scores: pd.DataFrame,
    all_years: list[int],
    all_neighborhoods: list[str],
    existing_years: list[int],
    existing_neighborhoods: list[str],
) -> None:
    st.divider()
    st.header("CSB Category Concentration")
    st.caption("Category coverage is cumulative share of qualifying requests, not percentage of category names. Chronicity remains a fixed PM03 location score and is not recalculated by these filters.")

    source_summary = (
        "Canonical fields: SERVICE_NAME -> CATEGORY; REQUEST_YEAR; NEIGHBORHOOD_RESEARCH; "
        "LOCATION_KEY; CORE_CHRONICITY_SCORE_V0 and counterfactual BROAD_SCORE."
    )
    st.info(source_summary)

    controls = st.columns(3)
    with controls[0]:
        use_existing = st.checkbox("Use current Weed Explorer year/neighborhood filters", value=False, key="category_use_existing_filters")
    with controls[1]:
        coverage_label = st.selectbox("Category coverage", list(COVERAGE_OPTIONS), index=5, key="category_coverage")
    with controls[2]:
        display_limit = st.selectbox("Chart display limit", [10, 25, 50, 100, "All selected categories"], index=1, key="category_display_limit")

    if use_existing:
        chosen_years = existing_years
        chosen_neighborhoods = existing_neighborhoods
    else:
        filter_controls = st.columns(2)
        with filter_controls[0]:
            chosen_years = st.multiselect("Category analysis years", all_years, default=all_years, key="category_analysis_years")
        with filter_controls[1]:
            chosen_neighborhoods = st.multiselect("Category analysis neighborhoods", all_neighborhoods, default=all_neighborhoods, key="category_analysis_neighborhoods")

    filtered = requests[requests["REQUEST_YEAR"].isin(chosen_years) & requests["NEIGHBORHOOD_LABEL"].isin(chosen_neighborhoods)].copy()
    frequency = category_frequency_table(filtered)
    selected = select_cumulative_coverage(frequency, COVERAGE_OPTIONS[coverage_label])
    if frequency.empty:
        st.warning("No qualifying CSB requests match the category filters.")
        return

    missing_category = int(requests["CATEGORY"].isna().sum())
    missing_location = int(filtered["LOCATION_KEY"].isna().sum())
    metrics = st.columns(4)
    metrics[0].metric("Qualifying requests", f"{len(filtered):,}")
    metrics[1].metric("Unique categories", f"{len(frequency):,}")
    metrics[2].metric("Categories selected", f"{len(selected):,}")
    metrics[3].metric("Actual coverage", f"{selected['CUMULATIVE_PERCENT'].iloc[-1]:.1f}%")
    st.caption(f"{len(selected):,} categories account for {selected['CUMULATIVE_PERCENT'].iloc[-1]:.1f}% of {len(filtered):,} qualifying requests. Missing category: {missing_category:,}; missing location identifier in filtered requests: {missing_location:,}.")

    chart_data = selected if display_limit == "All selected categories" else selected.head(int(display_limit))
    figure = px.bar(chart_data, x="CATEGORY", y="REQUEST_COUNT", custom_data=["PERCENT_OF_REQUESTS", "CUMULATIVE_PERCENT", "RANK"], labels={"CATEGORY": "CSB service-request category", "REQUEST_COUNT": "Total request count"})
    figure.update_traces(hovertemplate="<b>%{x}</b><br>Count: %{y:,}<br>Percent of total: %{customdata[0]:.2f}%<br>Cumulative percent: %{customdata[1]:.2f}%<br>Rank: %{customdata[2]}<extra></extra>")
    figure.update_layout(height=520, xaxis_tickangle=-45, showlegend=False)
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(selected, use_container_width=True, hide_index=True)

    st.divider()
    st.header("Chronicity Association Explorer")
    score_options = {"Inclusive Chronicity": "INCLUSIVE_CHRONICITY", "Vegetation-Excluded Chronicity": "VEGETATION_EXCLUDED_CHRONICITY"}
    available_scores = [label for label, column in score_options.items() if scores[column].notna().any()]
    score_label = st.selectbox("Chronicity score definition", available_scores or ["Inclusive Chronicity"], key="category_score_definition")
    score_column = score_options.get(score_label, "INCLUSIVE_CHRONICITY")
    if score_label == "Inclusive Chronicity":
        st.warning("Inclusive Chronicity includes the existing PM03 nuisance universe; vegetation-related requests may contribute mechanically to this fixed score. This analysis is descriptive and does not imply causation.")
    else:
        st.info("Vegetation-Excluded Chronicity is the fixed broad-exclusion counterfactual score generated by VEG01 A4R; it is not recomputed here.")

    category_options = frequency["CATEGORY"].tolist()
    selected_categories = st.multiselect("Select up to 5 CSB categories", category_options, default=category_options[:2], max_selections=5, key="category_association_categories")
    mode = st.radio("Analysis mode", ["Chronicity Association", "Category vs Category"], horizontal=True, key="category_association_mode")
    if not selected_categories:
        st.info("Select at least one category to display association results.")
        return

    location_data = aggregate_location_categories(filtered, scores, selected_categories)
    valid_locations = int(location_data[score_column].notna().sum())
    unmatched_locations = int(location_data[score_column].isna().sum())
    st.caption(f"Rows loaded: {len(requests):,}; valid score locations: {valid_locations:,}; locations not joined to the selected chronicity score: {unmatched_locations:,}; requests missing location identifier: {missing_location:,}.")

    count_columns = [f"CATEGORY_{index}" for index in range(len(selected_categories))]
    if mode == "Chronicity Association":
        association_data = location_data.dropna(subset=[score_column]).copy()
        trends = binned_trends(association_data, score_column, count_columns)
        if trends.empty:
            st.warning("No scored locations are available for the selected filters.")
            return
        figure = go.Figure()
        for index, category in enumerate(selected_categories):
            figure.add_trace(go.Scatter(x=trends["SCORE_MIDPOINT"], y=trends[f"CATEGORY_{index}_MEAN"], mode="lines+markers", name=category, customdata=trends[["N_LOCATIONS"]], hovertemplate=f"<b>{category}</b><br>Chronicity: %{{x:.2f}}<br>Mean requests/location: %{{y:.2f}}<br>Locations in bin: %{{customdata[0]}}<extra></extra>"))
        figure.update_layout(height=540, xaxis_title=f"{score_label} (fixed location score)", yaxis_title="Mean requests per location", legend_title="Category")
        st.plotly_chart(figure, use_container_width=True)
        metrics_table = association_statistics(association_data, score_column, count_columns, selected_categories)
        st.dataframe(metrics_table.style.format({column: "{:.4f}" for column in ["PEARSON_R", "SPEARMAN_RHO", "SLOPE", "INTERCEPT", "R2", "P_VALUE"]}), use_container_width=True, hide_index=True)
    else:
        if len(selected_categories) < 2:
            st.info("Select at least two categories for Category vs Category mode.")
            return
        pair_controls = st.columns(2)
        with pair_controls[0]:
            x_category = st.selectbox("X category", selected_categories, key="category_pair_x")
        with pair_controls[1]:
            y_category = st.selectbox("Y category", selected_categories, index=1 if len(selected_categories) > 1 else 0, key="category_pair_y")
        x_column = f"CATEGORY_{selected_categories.index(x_category)}"
        y_column = f"CATEGORY_{selected_categories.index(y_category)}"
        pair_data = location_data.dropna(subset=[score_column]).copy()
        stats = category_pair_statistics(pair_data, x_column, y_column)
        figure = px.scatter(pair_data, x=x_column, y=y_column, opacity=0.25, labels={x_column: x_category + " requests/location", y_column: y_category + " requests/location"})
        if pd.notna(stats["SLOPE"]):
            x_grid = np.linspace(pair_data[x_column].min(), pair_data[x_column].max(), 100)
            figure.add_trace(go.Scatter(x=x_grid, y=stats["INTERCEPT"] + stats["SLOPE"] * x_grid, mode="lines", name="Linear trend"))
        figure.update_layout(height=540)
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(pd.DataFrame([{"X_CATEGORY": x_category, "Y_CATEGORY": y_category, **stats}]).style.format({column: "{:.4f}" for column in ["PEARSON_R", "SPEARMAN_RHO", "R2", "SLOPE", "INTERCEPT"]}), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    raise SystemExit("Run this module through the Weed Explorer Streamlit app.")
