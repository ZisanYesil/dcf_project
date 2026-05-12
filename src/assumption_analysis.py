"""Assumption diagnostics for naive and LLM-assisted DCF models.

The analyses in this module test whether trailing historical assumptions are
systematically misleading, and when LLM-adjusted assumptions improve valuation
accuracy.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import benchmark as benchmark_module


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

LLM_RESULTS_FILE = "llm_dcf_results.parquet"
FUNDAMENTALS_FILE = "compustat_annual_fundamentals.parquet"
RATIOS_FILE = "firm_ratios.parquet"

MAX_ABS_INTRINSIC = 5_000
MIN_MARKET_PRICE = 1.0
MIN_LLM_GROWTH = -0.30
CRISIS_WINDOW_YEARS = {2020, 2021, 2022}
FIXED_SHRINKAGE_WEIGHT = 0.50
SHRINKAGE_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)
SHRINKAGE_TERMINAL_GROWTH = 0.025
REASONING_COLUMNS = [
    "llm_reasoning_growth",
    "llm_reasoning_margin",
    "llm_reasoning_risks",
]


def ape(predicted: pd.Series, actual: pd.Series) -> pd.Series:
    """Calculate absolute percentage error."""
    return ((predicted - actual).abs() / actual.abs()).replace([np.inf, -np.inf], np.nan)


def load_llm_results(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Load LLM DCF results used by benchmark-style analyses."""
    path = processed_dir / LLM_RESULTS_FILE
    if not path.exists():
        raise FileNotFoundError(f"LLM DCF results not found: {path}")
    return pd.read_parquet(path)


def load_fundamentals(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load Compustat fundamentals needed for revenue growth tests."""
    path = raw_dir / FUNDAMENTALS_FILE
    if not path.exists():
        raise FileNotFoundError(f"Compustat fundamentals not found: {path}")
    return pd.read_parquet(path, columns=["permno", "fyear", "revenue", "ebit"])


def load_sector_codes(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one Fama-French 48 sector label per company."""
    path = raw_dir / RATIOS_FILE
    if not path.exists():
        raise FileNotFoundError(f"Firm ratios not found: {path}")
    ratios = pd.read_parquet(path, columns=["permno", "ffi48_desc", "public_date"])
    ratios["public_date"] = pd.to_datetime(ratios["public_date"], errors="coerce")
    return (
        ratios.sort_values(["permno", "public_date"])
        .groupby("permno", as_index=False, group_keys=False)
        .tail(1)
        [["permno", "ffi48_desc"]]
    )


def clean_llm_frame(llm: pd.DataFrame) -> pd.DataFrame:
    """Apply the same core filters used by benchmark and Monte Carlo analyses."""
    data = llm.copy()
    if "llm_error" in data.columns:
        data = data[data["llm_error"].isna()].copy()

    numeric_columns = [
        "permno",
        "fyear",
        "market_price",
        "intrinsic_value_per_share",
        "llm_intrinsic_value_per_share",
        "revenue_growth_3y",
        "llm_revenue_growth",
        "ebit_margin",
        "llm_ebit_margin",
        "llm_terminal_growth",
        "llm_wacc_adjustment",
        "wacc",
        "beta",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    mask = (
        (data["market_price"] >= MIN_MARKET_PRICE)
        & (data["intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (data["llm_intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (data["llm_revenue_growth"] >= MIN_LLM_GROWTH)
        & data["market_price"].notna()
        & data["intrinsic_value_per_share"].notna()
        & data["llm_intrinsic_value_per_share"].notna()
    )
    return data[mask].copy()


def prepare_growth_panel(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Compute trailing and forward 3-year revenue CAGRs by company-year."""
    data = fundamentals.copy()
    for column in ["permno", "fyear", "revenue", "ebit"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = (
        data.dropna(subset=["permno", "fyear", "revenue"])
        .sort_values(["permno", "fyear"])
        .groupby(["permno", "fyear"], as_index=False)
        .agg(revenue=("revenue", "last"), ebit=("ebit", "last"))
        .sort_values(["permno", "fyear"])
    )
    data["revenue_lag_3y"] = data.groupby("permno")["revenue"].shift(3)
    data["revenue_lead_3y"] = data.groupby("permno")["revenue"].shift(-3)
    data["fyear_lag_3y"] = data.groupby("permno")["fyear"].shift(3)
    data["fyear_lead_3y"] = data.groupby("permno")["fyear"].shift(-3)

    valid_trailing = (
        (data["revenue"] > 0)
        & (data["revenue_lag_3y"] > 0)
        & ((data["fyear"] - data["fyear_lag_3y"]) == 3)
    ).fillna(False)
    valid_forward = (
        (data["revenue"] > 0)
        & (data["revenue_lead_3y"] > 0)
        & ((data["fyear_lead_3y"] - data["fyear"]) == 3)
    ).fillna(False)
    data["trailing_cagr"] = np.where(
        valid_trailing,
        (data["revenue"] / data["revenue_lag_3y"]) ** (1 / 3) - 1,
        np.nan,
    )
    data["realized_cagr_forward"] = np.where(
        valid_forward,
        (data["revenue_lead_3y"] / data["revenue"]) ** (1 / 3) - 1,
        np.nan,
    )
    data["prediction_error"] = data["trailing_cagr"] - data["realized_cagr_forward"]
    return data.dropna(subset=["trailing_cagr", "realized_cagr_forward"]).copy()


def run_mean_reversion_test(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Test whether trailing revenue growth mean-reverts over the next 3 years."""
    detail = prepare_growth_panel(load_fundamentals(raw_dir))
    model_data = detail[["trailing_cagr", "realized_cagr_forward"]].dropna()
    x = sm.add_constant(model_data["trailing_cagr"])
    model = sm.OLS(model_data["realized_cagr_forward"], x).fit()

    trailing = model_data["trailing_cagr"]
    realized = model_data["realized_cagr_forward"]
    detail["correlation"] = trailing.corr(realized)
    detail["ols_intercept"] = model.params.get("const", np.nan)
    detail["ols_slope_trailing_cagr"] = model.params.get("trailing_cagr", np.nan)
    detail["ols_pvalue_trailing_cagr"] = model.pvalues.get("trailing_cagr", np.nan)
    detail["ols_r_squared"] = model.rsquared
    detail["mean_absolute_forecast_error"] = (detail["prediction_error"].abs()).mean()
    detail["mean_reversion_coefficient"] = 1 - model.params.get("trailing_cagr", np.nan)

    output = detail[
        [
            "permno",
            "fyear",
            "trailing_cagr",
            "realized_cagr_forward",
            "prediction_error",
            "correlation",
            "ols_intercept",
            "ols_slope_trailing_cagr",
            "ols_pvalue_trailing_cagr",
            "ols_r_squared",
            "mean_absolute_forecast_error",
            "mean_reversion_coefficient",
        ]
    ]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(processed_dir / "assumption_analysis_mean_reversion.csv", index=False)
    return output


def mann_whitney_row(group_a: pd.Series, group_b: pd.Series, metric: str) -> dict[str, float | str]:
    """Run a Mann-Whitney U test for two non-missing samples."""
    a = group_a.dropna()
    b = group_b.dropna()
    if len(a) == 0 or len(b) == 0:
        u_stat, p_value = np.nan, np.nan
    else:
        u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "metric": metric,
        "crisis_n": len(a),
        "non_crisis_n": len(b),
        "crisis_mdape": float(a.median()) if len(a) else np.nan,
        "non_crisis_mdape": float(b.median()) if len(b) else np.nan,
        "mdape_difference": float(a.median() - b.median()) if len(a) and len(b) else np.nan,
        "mann_whitney_u": float(u_stat) if pd.notna(u_stat) else np.nan,
        "mann_whitney_p": float(p_value) if pd.notna(p_value) else np.nan,
    }


def run_crisis_distortion_analysis(
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Compare naive and LLM valuation errors when trailing windows include 2020."""
    data = clean_llm_frame(load_llm_results(processed_dir))
    data["naive_ape"] = ape(data["intrinsic_value_per_share"], data["market_price"])
    data["llm_ape"] = ape(data["llm_intrinsic_value_per_share"], data["market_price"])
    data["crisis_window_includes_2020"] = data["fyear"].isin(CRISIS_WINDOW_YEARS)

    crisis = data[data["crisis_window_includes_2020"]]
    non_crisis = data[~data["crisis_window_includes_2020"]]
    rows = [
        mann_whitney_row(crisis["naive_ape"], non_crisis["naive_ape"], "naive_ape"),
        mann_whitney_row(crisis["llm_ape"], non_crisis["llm_ape"], "llm_ape"),
    ]
    result = pd.DataFrame(rows)
    processed_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(processed_dir / "assumption_analysis_crisis.csv", index=False)
    return result


def regression_rows(model: sm.regression.linear_model.RegressionResultsWrapper) -> list[dict[str, float | str]]:
    """Convert a statsmodels OLS result to tidy CSV rows."""
    rows = []
    conf_int = model.conf_int()
    for variable in model.params.index:
        rows.append(
            {
                "section": "regression_coefficient",
                "segment": "all",
                "variable": variable,
                "n": int(model.nobs),
                "value": float(model.params[variable]),
                "std_error": float(model.bse[variable]),
                "t_stat": float(model.tvalues[variable]),
                "p_value": float(model.pvalues[variable]),
                "ci_low": float(conf_int.loc[variable, 0]),
                "ci_high": float(conf_int.loc[variable, 1]),
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
            }
        )
    model_fit = {
        "nobs": model.nobs,
        "df_model": model.df_model,
        "df_resid": model.df_resid,
        "r_squared": model.rsquared,
        "adj_r_squared": model.rsquared_adj,
        "f_statistic": model.fvalue,
        "f_pvalue": model.f_pvalue,
        "aic": model.aic,
        "bic": model.bic,
    }
    for variable, value in model_fit.items():
        rows.append(
            {
                "section": "regression_model_fit",
                "segment": "all",
                "variable": variable,
                "n": int(model.nobs),
                "value": float(value) if pd.notna(value) else np.nan,
                "std_error": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "r_squared": float(model.rsquared),
                "adj_r_squared": float(model.rsquared_adj),
            }
        )
    return rows


def segment_summary(data: pd.DataFrame, group_col: str, section: str) -> pd.DataFrame:
    """Summarize assumption gaps and APE improvement by segment."""
    return (
        data.groupby(group_col, dropna=False)
        .agg(
            n=("ape_improvement", "size"),
            mean_ape_improvement=("ape_improvement", "mean"),
            median_ape_improvement=("ape_improvement", "median"),
            llm_win_rate=("ape_improvement", lambda values: (values > 0).mean()),
            mean_assumption_gap_growth=("assumption_gap_growth", "mean"),
            mean_assumption_gap_margin=("assumption_gap_margin", "mean"),
            naive_mdape=("naive_ape", "median"),
            llm_mdape=("llm_ape", "median"),
        )
        .reset_index()
        .rename(columns={group_col: "segment"})
        .assign(section=section, variable="segment_mean")
    )


def run_llm_improvement_regression(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Regress LLM valuation improvement on assumption adjustments and controls."""
    data = clean_llm_frame(load_llm_results(processed_dir))
    data = data.merge(load_sector_codes(raw_dir), on="permno", how="left")
    data["naive_ape"] = ape(data["intrinsic_value_per_share"], data["market_price"])
    data["llm_ape"] = ape(data["llm_intrinsic_value_per_share"], data["market_price"])
    data["assumption_gap_growth"] = data["llm_revenue_growth"] - data["revenue_growth_3y"]
    data["assumption_gap_margin"] = data["llm_ebit_margin"] - data["ebit_margin"]
    data["ape_improvement"] = data["naive_ape"] - data["llm_ape"]
    data["high_naive_growth"] = np.where(data["revenue_growth_3y"] > 0.15, "naive_growth_gt_15pct", "other")

    model_columns = ["assumption_gap_growth", "assumption_gap_margin", "wacc", "beta"]
    regression_data = data[["ape_improvement", *model_columns]].dropna()
    x = sm.add_constant(regression_data[model_columns])
    model = sm.OLS(regression_data["ape_improvement"], x).fit()

    rows = regression_rows(model)
    high_growth = segment_summary(data.dropna(subset=["ape_improvement"]), "high_naive_growth", "high_growth_segment")
    sector = segment_summary(data.dropna(subset=["ape_improvement"]), "ffi48_desc", "sector_segment")

    segment_rows = pd.concat([high_growth, sector], ignore_index=True)
    for column in ["value", "std_error", "t_stat", "p_value", "ci_low", "ci_high", "r_squared", "adj_r_squared"]:
        segment_rows[column] = np.nan

    regression_df = pd.DataFrame(rows)
    output = pd.concat([regression_df, segment_rows], ignore_index=True, sort=False)
    processed_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(processed_dir / "assumption_analysis_regression.csv", index=False)
    return output


def prepare_benchmark_frame(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Load the clean paired benchmark frame with sector priors and APE columns."""
    llm, ratios, _, _ = benchmark_module.load_data(processed_dir, raw_dir)
    data = benchmark_module.build_analysis_frame(llm, ratios)
    data = benchmark_module.compute_errors(data)

    required = [
        "fund_revenue",
        "fund_shares_outstanding",
        "revenue_growth_3y",
        "sector_median_growth",
        "ebit_margin",
        "sector_median_margin",
        "wacc",
        "market_price",
    ]
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=required).copy()
    data = data[data["fund_shares_outstanding"] > 0].copy()
    return data.reset_index(drop=True)


def shrinkage_sample_audit(raw_frame: pd.DataFrame, shrinkage_frame: pd.DataFrame) -> pd.DataFrame:
    """Track how the shrinkage benchmark sample is formed."""
    rows = [
        {
            "stage": "clean_paired_benchmark_sample",
            "n_rows": len(raw_frame),
            "n_company_years": raw_frame[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": raw_frame["permno"].nunique(),
            "note": "Clean LLM-vs-Naive paired benchmark sample before requiring sector priors.",
        },
        {
            "stage": "missing_sector_prior",
            "n_rows": int(raw_frame[["sector_median_growth", "sector_median_margin", "ffi48_desc"]].isna().any(axis=1).sum()),
            "n_company_years": int(
                raw_frame.loc[
                    raw_frame[["sector_median_growth", "sector_median_margin", "ffi48_desc"]].isna().any(axis=1),
                    ["permno", "fyear"],
                ]
                .drop_duplicates()
                .shape[0]
            ),
            "n_companies": int(
                raw_frame.loc[
                    raw_frame[["sector_median_growth", "sector_median_margin", "ffi48_desc"]].isna().any(axis=1),
                    "permno",
                ].nunique()
            ),
            "note": "Excluded from sector-prior shrinkage because no usable sector median is available.",
        },
        {
            "stage": "sector_prior_shrinkage_sample",
            "n_rows": len(shrinkage_frame),
            "n_company_years": shrinkage_frame[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": shrinkage_frame["permno"].nunique(),
            "note": "Final sample for LLM-vs-shrinkage horse race.",
        },
    ]
    return pd.DataFrame(rows)


def dcf_values(
    df: pd.DataFrame,
    growth: pd.Series | np.ndarray,
    margin: pd.Series | np.ndarray,
    terminal_growth: float = SHRINKAGE_TERMINAL_GROWTH,
    wacc_adjustment: float | pd.Series | np.ndarray = 0.0,
) -> pd.Series:
    """Vectorized 5-year DCF values for supplied growth and margin assumptions."""
    revenue = pd.to_numeric(df["fund_revenue"], errors="coerce").to_numpy(dtype=float)
    shares = pd.to_numeric(df["fund_shares_outstanding"], errors="coerce").to_numpy(dtype=float)
    wacc_base = pd.to_numeric(df["wacc"], errors="coerce").to_numpy(dtype=float)
    growth_arr = np.asarray(growth, dtype=float)
    margin_arr = np.asarray(margin, dtype=float)
    wacc_adj_arr = np.asarray(wacc_adjustment, dtype=float)
    if wacc_adj_arr.ndim == 0:
        wacc_adj_arr = np.full(len(df), float(wacc_adj_arr))

    dna_ratio = pd.to_numeric(df.get("fund_dna_to_revenue", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    capex_ratio = pd.to_numeric(df.get("fund_capex_to_revenue", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    wcap_ratio = pd.to_numeric(df.get("fund_delta_wcap_to_revenue", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    values = np.full(len(df), np.nan)
    valid = (
        np.isfinite(revenue)
        & np.isfinite(shares)
        & np.isfinite(wacc_base)
        & np.isfinite(growth_arr)
        & np.isfinite(margin_arr)
        & (shares > 0)
    )
    if not valid.any():
        return pd.Series(values, index=df.index)

    growth_arr = np.clip(growth_arr[valid], -0.20, 0.40)
    margin_arr = np.clip(margin_arr[valid], -0.25, 0.60)
    terminal = float(np.clip(terminal_growth, 0.0, 0.05))
    wacc = np.maximum(wacc_base[valid] + wacc_adj_arr[valid], terminal + 0.005)

    rev = revenue[valid].copy()
    pv_fcfs = np.zeros(valid.sum())
    last_fcf = np.zeros(valid.sum())
    for year in range(1, benchmark_module.FORECAST_YEARS + 1):
        rev *= 1 + growth_arr
        fcf = (
            rev * margin_arr * (1 - benchmark_module.TAX_RATE)
            + rev * dna_ratio[valid]
            - rev * capex_ratio[valid]
            - rev * wcap_ratio[valid]
        )
        pv_fcfs += fcf / ((1 + wacc) ** year)
        last_fcf = fcf

    terminal_value = last_fcf * (1 + terminal) / (wacc - terminal)
    pv_terminal = terminal_value / ((1 + wacc) ** benchmark_module.FORECAST_YEARS)
    values[valid] = (pv_fcfs + pv_terminal) / shares[valid]
    return pd.Series(values, index=df.index)


def shrinkage_assumptions(df: pd.DataFrame, alpha_growth: float, alpha_margin: float) -> tuple[pd.Series, pd.Series]:
    """Blend company trailing assumptions with sector priors."""
    growth = alpha_growth * df["revenue_growth_3y"] + (1 - alpha_growth) * df["sector_median_growth"]
    margin = alpha_margin * df["ebit_margin"] + (1 - alpha_margin) * df["sector_median_margin"]
    return growth, margin


def add_fixed_shrinkage(df: pd.DataFrame) -> pd.DataFrame:
    """Add transparent 50/50 shrinkage assumptions and DCF values."""
    data = df.copy()
    growth, margin = shrinkage_assumptions(data, FIXED_SHRINKAGE_WEIGHT, FIXED_SHRINKAGE_WEIGHT)
    data["fixed_shrinkage_growth"] = growth
    data["fixed_shrinkage_margin"] = margin
    data["fixed_shrinkage_intrinsic_value_per_share"] = dcf_values(data, growth, margin)
    data["fixed_shrinkage_ape"] = ape(data["fixed_shrinkage_intrinsic_value_per_share"], data["market_price"])
    return data


def median_ape_for_weights(df: pd.DataFrame, alpha_growth: float, alpha_margin: float) -> float:
    """Score shrinkage weights using median APE."""
    growth, margin = shrinkage_assumptions(df, alpha_growth, alpha_margin)
    values = dcf_values(df, growth, margin)
    errors = ape(values, df["market_price"]).dropna()
    return float(errors.median()) if len(errors) else np.inf


def choose_shrinkage_weights(train: pd.DataFrame) -> tuple[float, float, float]:
    """Grid-search convex shrinkage weights on a training sample."""
    best_alpha_growth = FIXED_SHRINKAGE_WEIGHT
    best_alpha_margin = FIXED_SHRINKAGE_WEIGHT
    best_score = np.inf
    best_distance = np.inf
    for alpha_growth in SHRINKAGE_GRID:
        for alpha_margin in SHRINKAGE_GRID:
            score = median_ape_for_weights(train, float(alpha_growth), float(alpha_margin))
            distance = abs(float(alpha_growth) - FIXED_SHRINKAGE_WEIGHT) + abs(float(alpha_margin) - FIXED_SHRINKAGE_WEIGHT)
            if score < best_score or (np.isclose(score, best_score) and distance < best_distance):
                best_score = score
                best_alpha_growth = float(alpha_growth)
                best_alpha_margin = float(alpha_margin)
                best_distance = distance
    return best_alpha_growth, best_alpha_margin, best_score


def add_leave_one_out_optimized_shrinkage(df: pd.DataFrame) -> pd.DataFrame:
    """Add cross-validated optimized shrinkage values using leave-one-out fitting."""
    data = df.copy()
    optimized_values = []
    optimized_growth = []
    optimized_margin = []
    selected_alpha_growth = []
    selected_alpha_margin = []
    train_mdape = []

    for idx in data.index:
        train = data.drop(index=idx)
        alpha_growth, alpha_margin, score = choose_shrinkage_weights(train)
        row = data.loc[[idx]]
        growth, margin = shrinkage_assumptions(row, alpha_growth, alpha_margin)
        value = dcf_values(row, growth, margin).iloc[0]

        selected_alpha_growth.append(alpha_growth)
        selected_alpha_margin.append(alpha_margin)
        train_mdape.append(score)
        optimized_growth.append(float(growth.iloc[0]))
        optimized_margin.append(float(margin.iloc[0]))
        optimized_values.append(value)

    data["optimized_shrinkage_alpha_growth"] = selected_alpha_growth
    data["optimized_shrinkage_alpha_margin"] = selected_alpha_margin
    data["optimized_shrinkage_train_mdape"] = train_mdape
    data["optimized_shrinkage_growth"] = optimized_growth
    data["optimized_shrinkage_margin"] = optimized_margin
    data["optimized_shrinkage_intrinsic_value_per_share"] = optimized_values
    data["optimized_shrinkage_ape"] = ape(data["optimized_shrinkage_intrinsic_value_per_share"], data["market_price"])
    return data


def model_comparison_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Naive, LLM, Sector, and Shrinkage models on the paired sample."""
    models = [
        ("Naive DCF (Model A)", "intrinsic_value_per_share", "naive_ape"),
        ("LLM DCF (Model B)", "llm_intrinsic_value_per_share", "llm_ape"),
        ("Sector-Mean DCF (Model C)", "sector_intrinsic_value_per_share", "sector_ape"),
        ("Fixed Shrinkage DCF (50/50)", "fixed_shrinkage_intrinsic_value_per_share", "fixed_shrinkage_ape"),
        ("LOO Optimized Shrinkage DCF", "optimized_shrinkage_intrinsic_value_per_share", "optimized_shrinkage_ape"),
    ]
    rows = []
    naive = df["naive_ape"]
    fixed = df["fixed_shrinkage_ape"]
    optimized = df["optimized_shrinkage_ape"]
    for label, pred_col, ape_col in models:
        valid = df[[pred_col, "market_price", ape_col]].dropna()
        row = {
            "Model": label,
            "N": len(valid),
            "MdAPE (%)": round(valid[ape_col].median() * 100, 2),
            "MAPE (%)": round(valid[ape_col].mean() * 100, 2),
            "MAE ($/share)": round((valid[pred_col] - valid["market_price"]).abs().mean(), 2),
        }
        paired_naive = pd.concat([naive, df[ape_col]], axis=1).dropna()
        paired_fixed = pd.concat([fixed, df[ape_col]], axis=1).dropna()
        paired_optimized = pd.concat([optimized, df[ape_col]], axis=1).dropna()
        if label != "Naive DCF (Model A)":
            row["Beat Naive (%)"] = round((paired_naive.iloc[:, 1] < paired_naive.iloc[:, 0]).mean() * 100, 1)
        if label != "Fixed Shrinkage DCF (50/50)":
            row["Beat Fixed Shrinkage (%)"] = round((paired_fixed.iloc[:, 1] < paired_fixed.iloc[:, 0]).mean() * 100, 1)
        if label != "LOO Optimized Shrinkage DCF":
            row["Beat Optimized Shrinkage (%)"] = round(
                (paired_optimized.iloc[:, 1] < paired_optimized.iloc[:, 0]).mean() * 100,
                1,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def shrinkage_pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run paired tests for LLM versus transparent shrinkage benchmarks."""
    comparisons = [
        ("LLM vs Naive", "llm_ape", "naive_ape"),
        ("LLM vs Sector-Mean", "llm_ape", "sector_ape"),
        ("LLM vs Fixed Shrinkage", "llm_ape", "fixed_shrinkage_ape"),
        ("LLM vs LOO Optimized Shrinkage", "llm_ape", "optimized_shrinkage_ape"),
        ("Fixed Shrinkage vs Naive", "fixed_shrinkage_ape", "naive_ape"),
        ("LOO Optimized Shrinkage vs Naive", "optimized_shrinkage_ape", "naive_ape"),
    ]
    rows = []
    for label, first, second in comparisons:
        paired = df[[first, second]].dropna()
        if paired.empty:
            rows.append(
                {
                    "comparison": label,
                    "n": 0,
                    "first_model_win_rate": np.nan,
                    "median_first_minus_second_ape": np.nan,
                    "wilcoxon_p": np.nan,
                    "ttest_p": np.nan,
                    "log_ttest_p": np.nan,
                }
            )
            continue
        x = paired[first]
        y = paired[second]
        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(x, y)
        except ValueError:
            wilcoxon_stat, wilcoxon_p = np.nan, np.nan
        ttest_stat, ttest_p = stats.ttest_rel(x, y)
        log_ttest_stat, log_ttest_p = stats.ttest_rel(np.log1p(x), np.log1p(y))
        rows.append(
            {
                "comparison": label,
                "n": len(paired),
                "first_model_win_rate": float((x < y).mean()),
                "median_first_minus_second_ape": float((x - y).median()),
                "wilcoxon_stat": float(wilcoxon_stat) if pd.notna(wilcoxon_stat) else np.nan,
                "wilcoxon_p": float(wilcoxon_p) if pd.notna(wilcoxon_p) else np.nan,
                "ttest_stat": float(ttest_stat) if pd.notna(ttest_stat) else np.nan,
                "ttest_p": float(ttest_p) if pd.notna(ttest_p) else np.nan,
                "log_ttest_stat": float(log_ttest_stat) if pd.notna(log_ttest_stat) else np.nan,
                "log_ttest_p": float(log_ttest_p) if pd.notna(log_ttest_p) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def replication_model_row(df: pd.DataFrame, target: str, predictors: list[str], label: str) -> dict[str, float | str]:
    """Fit an OLS replication model for an LLM assumption."""
    model_data = df[[target, *predictors]].dropna()
    x = sm.add_constant(model_data[predictors])
    y = model_data[target]
    model = sm.OLS(y, x).fit()
    fitted = model.predict(x)
    residual = y - fitted
    row: dict[str, float | str] = {
        "assumption": label,
        "n": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "corr_fitted_actual": float(pd.Series(fitted, index=y.index).corr(y)),
        "median_abs_residual": float(residual.abs().median()),
        "residual_std": float(residual.std(ddof=1)),
        "target_std": float(y.std(ddof=1)),
        "intercept": float(model.params.get("const", np.nan)),
    }
    for predictor in predictors:
        row[f"coef_{predictor}"] = float(model.params.get(predictor, np.nan))
        row[f"p_{predictor}"] = float(model.pvalues.get(predictor, np.nan))
    return row


def shrinkage_replication(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify how well simple numeric priors replicate LLM assumptions."""
    rows = [
        replication_model_row(
            df,
            "llm_revenue_growth",
            ["revenue_growth_3y", "sector_median_growth"],
            "llm_revenue_growth",
        ),
        replication_model_row(
            df,
            "llm_ebit_margin",
            ["ebit_margin", "sector_median_margin"],
            "llm_ebit_margin",
        ),
    ]
    return pd.DataFrame(rows)


def residual_value_test(df: pd.DataFrame) -> pd.DataFrame:
    """Test whether LLM deviations from optimized shrinkage explain incremental accuracy."""
    data = df.copy()
    data["llm_growth_residual_vs_optimized"] = data["llm_revenue_growth"] - data["optimized_shrinkage_growth"]
    data["llm_margin_residual_vs_optimized"] = data["llm_ebit_margin"] - data["optimized_shrinkage_margin"]
    data["llm_vs_optimized_shrinkage_improvement"] = data["optimized_shrinkage_ape"] - data["llm_ape"]

    model_columns = [
        "llm_growth_residual_vs_optimized",
        "llm_margin_residual_vs_optimized",
        "wacc",
        "beta",
    ]
    regression_data = data[["llm_vs_optimized_shrinkage_improvement", *model_columns]].dropna()
    x = sm.add_constant(regression_data[model_columns])
    model = sm.OLS(regression_data["llm_vs_optimized_shrinkage_improvement"], x).fit()

    rows = regression_rows(model)
    for row in rows:
        row["dependent_variable"] = "optimized_shrinkage_ape_minus_llm_ape"
    return pd.DataFrame(rows)


def count_numeric_tokens(text: str) -> int:
    """Count percentage-like or numeric references in reasoning text."""
    return len(re.findall(r"[-+]?\d+(?:\.\d+)?\s*%?", text or ""))


def reasoning_flags(row: pd.Series) -> dict[str, object]:
    """Generate first-pass quality flags for LLM reasoning text."""
    text = " ".join(str(row.get(column, "") or "") for column in REASONING_COLUMNS)
    text_lower = text.lower()
    ticker = str(row.get("ticker", "") or "").lower()
    sector = str(row.get("ffi48_desc", "") or "").lower()

    mechanical_terms = [
        "historical cagr",
        "revenue growth cagr",
        "sector median",
        "sector average",
        "align with the sector",
        "conservative outlook",
        "more conservative",
        "moderate",
        "mean reversion",
    ]
    generic_terms = [
        "competition",
        "competitive",
        "market saturation",
        "slowing",
        "macroeconomic",
        "regulatory",
        "cost pressures",
        "margin compression",
        "operational challenges",
    ]
    firm_specific_terms = [
        "cloud",
        "software",
        "semiconductor",
        "energy",
        "oil",
        "gas",
        "utility",
        "patent",
        "pharma",
        "aerospace",
        "retail",
        "consumer",
        "acquisition",
        "scale",
        "subscription",
        "data center",
        "ai",
        "electric",
        "commodity",
    ]

    mentions_ticker = bool(ticker) and ticker in text_lower
    mentions_sector_label = bool(sector) and sector in text_lower
    mechanical_hits = sum(term in text_lower for term in mechanical_terms)
    generic_hits = sum(term in text_lower for term in generic_terms)
    firm_hits = sum(term in text_lower for term in firm_specific_terms) + int(mentions_ticker) + int(mentions_sector_label)
    word_count = len(re.findall(r"[A-Za-z]+", text))
    numeric_echo_count = count_numeric_tokens(text)

    if word_count < 20:
        category = "inconsistent_or_weak_reasoning"
    elif mechanical_hits >= 2 and firm_hits == 0:
        category = "mechanical_shrinkage"
    elif firm_hits > 0:
        category = "firm_specific_reasoning"
    elif generic_hits > 0:
        category = "generic_business_language"
    else:
        category = "inconsistent_or_weak_reasoning"

    return {
        "reasoning_word_count": word_count,
        "numeric_echo_count": numeric_echo_count,
        "mechanical_term_hits": mechanical_hits,
        "generic_term_hits": generic_hits,
        "firm_specific_term_hits": firm_hits,
        "mentions_ticker": mentions_ticker,
        "mentions_sector_label": mentions_sector_label,
        "reasoning_quality_category": category,
    }


def reasoning_quality_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Create an automated first-pass audit of LLM reasoning quality."""
    rows = []
    for _, row in df.iterrows():
        flags = reasoning_flags(row)
        rows.append(
            {
                "ticker": row.get("ticker"),
                "permno": row.get("permno"),
                "fyear": row.get("fyear"),
                "ffi48_desc": row.get("ffi48_desc"),
                "llm_ape": row.get("llm_ape"),
                "optimized_shrinkage_ape": row.get("optimized_shrinkage_ape"),
                "llm_beats_optimized_shrinkage": row.get("llm_ape") < row.get("optimized_shrinkage_ape"),
                "llm_growth_residual_vs_optimized": row.get("llm_revenue_growth") - row.get("optimized_shrinkage_growth"),
                "llm_margin_residual_vs_optimized": row.get("llm_ebit_margin") - row.get("optimized_shrinkage_margin"),
                **flags,
                "llm_reasoning_growth": row.get("llm_reasoning_growth"),
                "llm_reasoning_margin": row.get("llm_reasoning_margin"),
                "llm_reasoning_risks": row.get("llm_reasoning_risks"),
            }
        )
    return pd.DataFrame(rows)


def run_shrinkage_analysis(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, pd.DataFrame]:
    """Run the full LLM-vs-shrinkage diagnostic suite."""
    llm, ratios, _, _ = benchmark_module.load_data(processed_dir, raw_dir)
    raw_frame = benchmark_module.compute_errors(benchmark_module.build_analysis_frame(llm, ratios))
    data = prepare_benchmark_frame(raw_dir, processed_dir)
    sample_audit = shrinkage_sample_audit(raw_frame, data)
    data = add_fixed_shrinkage(data)
    data = add_leave_one_out_optimized_shrinkage(data)

    summary = model_comparison_summary(data)
    tests = shrinkage_pairwise_tests(data)
    replication = shrinkage_replication(data)
    residual = residual_value_test(data)
    reasoning = reasoning_quality_audit(data)

    detail_columns = [
        "ticker",
        "permno",
        "fyear",
        "ffi48_desc",
        "market_price",
        "intrinsic_value_per_share",
        "llm_intrinsic_value_per_share",
        "sector_intrinsic_value_per_share",
        "fixed_shrinkage_intrinsic_value_per_share",
        "optimized_shrinkage_intrinsic_value_per_share",
        "naive_ape",
        "llm_ape",
        "sector_ape",
        "fixed_shrinkage_ape",
        "optimized_shrinkage_ape",
        "revenue_growth_3y",
        "sector_median_growth",
        "llm_revenue_growth",
        "fixed_shrinkage_growth",
        "optimized_shrinkage_growth",
        "ebit_margin",
        "sector_median_margin",
        "llm_ebit_margin",
        "fixed_shrinkage_margin",
        "optimized_shrinkage_margin",
        "optimized_shrinkage_alpha_growth",
        "optimized_shrinkage_alpha_margin",
        "optimized_shrinkage_train_mdape",
        "wacc",
        "beta",
    ]
    detail_columns = [column for column in detail_columns if column in data.columns]
    detail = data[detail_columns].copy()

    processed_dir.mkdir(parents=True, exist_ok=True)
    sample_audit.to_csv(processed_dir / "shrinkage_sample_audit.csv", index=False)
    summary.to_csv(processed_dir / "shrinkage_benchmark_summary.csv", index=False)
    tests.to_csv(processed_dir / "shrinkage_benchmark_tests.csv", index=False)
    detail.to_csv(processed_dir / "shrinkage_benchmark_detail.csv", index=False)
    replication.to_csv(processed_dir / "llm_shrinkage_replication.csv", index=False)
    residual.to_csv(processed_dir / "llm_residual_value_test.csv", index=False)
    reasoning.to_csv(processed_dir / "reasoning_quality_audit.csv", index=False)

    return {
        "sample_audit": sample_audit,
        "summary": summary,
        "tests": tests,
        "detail": detail,
        "replication": replication,
        "residual": residual,
        "reasoning": reasoning,
    }


def run_all() -> dict[str, pd.DataFrame]:
    """Run all assumption analyses and print a compact summary."""
    mean_reversion = run_mean_reversion_test()
    crisis = run_crisis_distortion_analysis()
    regression = run_llm_improvement_regression()
    shrinkage = run_shrinkage_analysis()

    slope = mean_reversion["ols_slope_trailing_cagr"].iloc[0]
    correlation = mean_reversion["correlation"].iloc[0]
    mafe = mean_reversion["mean_absolute_forecast_error"].iloc[0]
    mean_reversion_coef = mean_reversion["mean_reversion_coefficient"].iloc[0]

    print("Assumption analysis complete")
    print(f"- Mean reversion sample: {len(mean_reversion):,} company-years")
    print(f"- Realized vs trailing growth correlation: {correlation:.3f}")
    print(f"- OLS slope on trailing CAGR: {slope:.3f}")
    print(f"- Mean reversion coefficient: {mean_reversion_coef:.3f}")
    print(f"- Trailing CAGR mean absolute forecast error: {mafe:.3f}")
    print("- Crisis distortion:")
    print(crisis.to_string(index=False))
    print("- LLM improvement regression coefficients:")
    print(regression[regression["section"] == "regression_coefficient"].to_string(index=False))
    print("- LLM vs shrinkage benchmark:")
    print(shrinkage["summary"].to_string(index=False))
    print("- LLM assumption replication:")
    print(shrinkage["replication"].to_string(index=False))
    print(f"Outputs saved to: {PROCESSED_DIR}")

    return {
        "mean_reversion": mean_reversion,
        "crisis": crisis,
        "regression": regression,
        "shrinkage_sample_audit": shrinkage["sample_audit"],
        "shrinkage_summary": shrinkage["summary"],
        "shrinkage_tests": shrinkage["tests"],
        "shrinkage_detail": shrinkage["detail"],
        "shrinkage_replication": shrinkage["replication"],
        "llm_residual_value_test": shrinkage["residual"],
        "reasoning_quality_audit": shrinkage["reasoning"],
    }


if __name__ == "__main__":
    run_all()
