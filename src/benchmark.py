"""
benchmark.py
============
Compares three DCF valuation models against realised market prices:

  Model A  – Naive DCF   : trailing 3-year revenue CAGR as the growth assumption
  Model B  – LLM DCF     : LLM-generated assumptions (revenue growth, EBIT margin,
                            terminal growth, WACC adjustment)
  Model C  – Sector Mean : sector-median revenue growth and EBIT margin as assumptions

Metrics reported
----------------
  • Median / Mean Absolute Percentage Error (MdAPE, MAPE)
  • Mean Absolute Error in $ per share (MAE)
  • Hit Rate  : fraction of companies where |model error| < |naive error|
  • Win Rate  : fraction of companies where LLM correctly calls under/over-valued
  • Wilcoxon signed-rank test  (paired, non-parametric)
  • Paired t-test on raw and log-transformed APE

Output files
------------
  data/processed/benchmark_summary.csv     – top-level model comparison
  data/processed/benchmark_by_sector.csv   – sector-level breakdown
  data/processed/benchmark_detail.csv      – company-level detail table
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DCF_RESULTS_FILE = "dcf_results.parquet"
LLM_RESULTS_FILE = "llm_dcf_results.parquet"
DCF_LLM_SAMPLE_FILE = "dcf_results_llm_sample.parquet"
SAMPLE_AUDIT_FILE = "benchmark_sample_audit.csv"

# Outlier caps — values outside these are excluded before scoring
MAX_ABS_INTRINSIC = 5_000   # $/share
MIN_MARKET_PRICE  = 1.0     # $/share  (exclude penny stocks / SPAC stubs)
MIN_LLM_GROWTH    = -0.30   # revenue growth floor (clips encoding artefacts)

TAX_RATE       = 0.21
FORECAST_YEARS = 5


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(processed_dir: Path = PROCESSED_DIR,
              raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load DCF, LLM results, and firm-ratio sector codes."""
    dcf_path = processed_dir / DCF_RESULTS_FILE
    llm_path = processed_dir / LLM_RESULTS_FILE
    rat_path  = raw_dir      / "firm_ratios.parquet"

    if not dcf_path.exists():
        raise FileNotFoundError(f"DCF results not found: {dcf_path}")
    if not llm_path.exists():
        raise FileNotFoundError(f"LLM results not found: {llm_path}")
    if not rat_path.exists():
        raise FileNotFoundError(f"Firm ratios not found: {rat_path}")

    dcf    = pd.read_parquet(dcf_path)
    llm    = pd.read_parquet(llm_path)
    dcf_sample, llm = align_to_llm_sample(dcf, llm, processed_dir)
    llm = ensure_fund_columns(llm, raw_dir)
    ratios = pd.read_parquet(rat_path,
                             columns=["permno", "ffi48", "ffi48_desc"])
    ratios = ratios.drop_duplicates("permno")
    return llm, ratios, dcf, dcf_sample


def normalize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize company-year keys before joining DCF and LLM samples."""
    data = df.copy()
    data["permno"] = pd.to_numeric(data["permno"], errors="coerce")
    data["fyear"] = pd.to_numeric(data["fyear"], errors="coerce")
    return data


def align_to_llm_sample(
    dcf: pd.DataFrame,
    llm: pd.DataFrame,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict the traditional DCF benchmark to the exact company-years with LLM output.

    The DCF engine values the full historical panel, while the LLM engine is run on a
    much smaller set of company-years. Benchmarking must therefore be paired on
    identical permno-fyear observations.
    """
    dcf = normalize_key_columns(dcf)
    llm = normalize_key_columns(llm)

    key_cols = ["permno", "fyear"]
    llm_keys = llm[key_cols].dropna().drop_duplicates()
    dcf_sample = dcf.merge(llm_keys, on=key_cols, how="inner")
    if "datadate" in dcf_sample.columns:
        dcf_sample["datadate"] = pd.to_datetime(dcf_sample["datadate"], errors="coerce")
        dcf_sample = (
            dcf_sample.sort_values([*key_cols, "datadate"])
            .drop_duplicates(key_cols, keep="last")
            .reset_index(drop=True)
        )
    else:
        dcf_sample = dcf_sample.drop_duplicates(key_cols, keep="last").reset_index(drop=True)

    dcf_value_cols = [
        "gvkey",
        "ticker",
        "datadate",
        "revenue_growth_3y",
        "ebit_margin",
        "fcf",
        "beta",
        "wacc",
        "cost_of_equity",
        "cost_of_debt",
        "intrinsic_value_per_share",
        "market_price",
        "price_to_intrinsic",
    ]
    refresh_cols = [column for column in dcf_value_cols if column in dcf_sample.columns and column in llm.columns]
    llm = llm.drop(columns=refresh_cols, errors="ignore").merge(
        dcf_sample[key_cols + refresh_cols],
        on=key_cols,
        how="inner",
        validate="one_to_one",
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    dcf_sample.to_parquet(processed_dir / DCF_LLM_SAMPLE_FILE, index=False)
    return dcf_sample, llm


def build_sample_audit(
    dcf: pd.DataFrame,
    dcf_sample: pd.DataFrame,
    llm: pd.DataFrame,
    clean: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact audit trail for apples-to-apples sample construction."""
    rows = [
        {
            "stage": "traditional_dcf_full_panel",
            "n_rows": len(dcf),
            "n_company_years": dcf[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": dcf["permno"].nunique(),
        },
        {
            "stage": "traditional_dcf_restricted_to_llm_keys",
            "n_rows": len(dcf_sample),
            "n_company_years": dcf_sample[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": dcf_sample["permno"].nunique(),
        },
        {
            "stage": "llm_raw_output",
            "n_rows": len(llm),
            "n_company_years": llm[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": llm["permno"].nunique(),
        },
        {
            "stage": "benchmark_clean_paired_sample",
            "n_rows": len(clean),
            "n_company_years": clean[["permno", "fyear"]].drop_duplicates().shape[0],
            "n_companies": clean["permno"].nunique(),
        },
    ]
    return pd.DataFrame(rows)


def prepare_fundamental_fallback(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Build fund_* columns from raw Compustat for older LLM output files."""
    path = raw_dir / "compustat_annual_fundamentals.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Compustat fundamentals not found for benchmark fallback: {path}")

    columns = [
        "permno",
        "fyear",
        "datadate",
        "revenue",
        "depreciation_amortization",
        "capex",
        "working_capital",
        "shares_outstanding",
    ]
    data = pd.read_parquet(path, columns=columns)
    data["datadate"] = pd.to_datetime(data["datadate"], errors="coerce")
    for column in [
        "permno",
        "fyear",
        "revenue",
        "depreciation_amortization",
        "capex",
        "working_capital",
        "shares_outstanding",
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(["permno", "fyear", "datadate"])
    data["delta_wcap"] = data.groupby("permno")["working_capital"].diff()
    valid_revenue = data["revenue"].notna() & (data["revenue"] != 0)
    data["fund_revenue"] = data["revenue"]
    data["fund_shares_outstanding"] = data["shares_outstanding"]
    data["fund_dna_to_revenue"] = np.where(valid_revenue, data["depreciation_amortization"] / data["revenue"], np.nan)
    data["fund_capex_to_revenue"] = np.where(valid_revenue, data["capex"] / data["revenue"], np.nan)
    data["fund_delta_wcap_to_revenue"] = np.where(valid_revenue, data["delta_wcap"] / data["revenue"], np.nan)
    return data[
        [
            "permno",
            "fyear",
            "fund_revenue",
            "fund_shares_outstanding",
            "fund_dna_to_revenue",
            "fund_capex_to_revenue",
            "fund_delta_wcap_to_revenue",
        ]
    ]


def ensure_fund_columns(df: pd.DataFrame, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Ensure sector DCF inputs exist even when using older LLM result files."""
    required = [
        "fund_revenue",
        "fund_shares_outstanding",
        "fund_dna_to_revenue",
        "fund_capex_to_revenue",
        "fund_delta_wcap_to_revenue",
    ]
    if all(column in df.columns for column in required):
        return df

    fallback = prepare_fundamental_fallback(raw_dir)
    existing_fund_cols = [column for column in required if column in df.columns]
    data = df.drop(columns=existing_fund_cols, errors="ignore")
    return data.merge(fallback, on=["permno", "fyear"], how="left")


# ---------------------------------------------------------------------------
# Sector-mean (Model C) DCF
# ---------------------------------------------------------------------------

def compute_sector_dcf(df: pd.DataFrame) -> pd.Series:
    """
    Re-run a 5-year DCF using sector-median revenue growth and EBIT margin.
    Terminal growth = 2.5 %, no WACC adjustment.
    Returns a Series of per-share intrinsic values aligned to df.index.
    """
    TERMINAL_GROWTH = 0.025
    results: list[float] = []

    for _, row in df.iterrows():
        revenue = row.get("fund_revenue", np.nan)
        shares  = row.get("fund_shares_outstanding", np.nan)
        growth  = row.get("sector_median_growth", np.nan)
        margin  = row.get("sector_median_margin", np.nan)
        wacc    = row.get("wacc", np.nan)

        if any(pd.isna(v) for v in [revenue, shares, growth, margin, wacc]):
            results.append(np.nan)
            continue
        if shares <= 0 or wacc <= TERMINAL_GROWTH:
            results.append(np.nan)
            continue

        growth = float(np.clip(growth, -0.20, 0.40))
        margin = float(np.clip(margin, -0.25, 0.60))
        wacc   = max(float(wacc), TERMINAL_GROWTH + 0.005)

        dna_r  = 0.0 if pd.isna(row.get("fund_dna_to_revenue"))   else float(row["fund_dna_to_revenue"])
        capx_r = 0.0 if pd.isna(row.get("fund_capex_to_revenue")) else float(row["fund_capex_to_revenue"])
        wc_r   = 0.0 if pd.isna(row.get("fund_delta_wcap_to_revenue")) else float(row["fund_delta_wcap_to_revenue"])

        rev = float(revenue)
        fcfs: list[float] = []
        for _ in range(FORECAST_YEARS):
            rev *= (1 + growth)
            fcf  = (rev * margin * (1 - TAX_RATE)
                    + rev * dna_r
                    - rev * capx_r
                    - rev * wc_r)
            fcfs.append(fcf)

        pv_fcfs   = sum(f / (1 + wacc) ** (t + 1) for t, f in enumerate(fcfs))
        tv        = fcfs[-1] * (1 + TERMINAL_GROWTH) / (wacc - TERMINAL_GROWTH)
        pv_tv     = tv / (1 + wacc) ** FORECAST_YEARS
        results.append((pv_fcfs + pv_tv) / float(shares))

    return pd.Series(results, index=df.index, name="sector_intrinsic_value_per_share")


# ---------------------------------------------------------------------------
# Filtering & enrichment
# ---------------------------------------------------------------------------

def build_analysis_frame(llm: pd.DataFrame,
                          ratios: pd.DataFrame) -> pd.DataFrame:
    """
    Merge sector codes, attach sector medians, compute sector DCF,
    and apply quality filters.
    """
    df = llm.merge(ratios, on="permno", how="left")

    # ---- sector medians for Model C ------------------------------------
    sector_growth  = (df.groupby("ffi48_desc")["revenue_growth_3y"]
                        .transform("median")
                        .rename("sector_median_growth"))
    sector_margin  = (df.groupby("ffi48_desc")["ebit_margin"]
                        .transform("median")
                        .rename("sector_median_margin"))
    df = df.join(sector_growth).join(sector_margin)

    # ---- sector DCF (Model C) ------------------------------------------
    # We need the revenue / shares columns from llm_engine's enriched row
    # They may be stored as fund_* columns if llm_engine exposed them;
    # otherwise fall back to NaN (sector model will be excluded gracefully).
    df["sector_intrinsic_value_per_share"] = compute_sector_dcf(df)

    # ---- quality filter ------------------------------------------------
    mask = (
        (df["market_price"]                    >= MIN_MARKET_PRICE)
        & (df["intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (df["llm_intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (df["llm_revenue_growth"]             >= MIN_LLM_GROWTH)
        & df["market_price"].notna()
        & df["intrinsic_value_per_share"].notna()
        & df["llm_intrinsic_value_per_share"].notna()
    )
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------

def ape(predicted: pd.Series, actual: pd.Series) -> pd.Series:
    """Absolute Percentage Error (element-wise)."""
    return ((predicted - actual).abs() / actual.abs()).replace([np.inf, -np.inf], np.nan)


def mae(predicted: pd.Series, actual: pd.Series) -> float:
    """Mean Absolute Error in $ per share."""
    return (predicted - actual).abs().mean()


def compute_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Attach APE columns for all three models."""
    df = df.copy()
    df["naive_ape"]  = ape(df["intrinsic_value_per_share"],         df["market_price"])
    df["llm_ape"]    = ape(df["llm_intrinsic_value_per_share"],     df["market_price"])
    df["sector_ape"] = ape(df["sector_intrinsic_value_per_share"],  df["market_price"])
    return df


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def run_tests(a: pd.Series, b: pd.Series,
              label_a: str = "A", label_b: str = "B") -> dict:
    """
    Paired Wilcoxon signed-rank test and paired t-test (raw + log-transformed).
    Returns a dict suitable for a single-row DataFrame.
    """
    paired = pd.concat([a, b], axis=1).dropna()
    if len(paired) == 0:
        return {
            "comparison":          f"{label_a} vs {label_b}",
            "n":                   0,
            "wilcoxon_stat":       np.nan,
            "wilcoxon_p":          np.nan,
            "wilcoxon_sig":        False,
            "ttest_stat":          np.nan,
            "ttest_p":             np.nan,
            "ttest_sig":           False,
            "log_ttest_stat":      np.nan,
            "log_ttest_p":         np.nan,
            "log_ttest_sig":       False,
        }
    x, y   = paired.iloc[:, 0], paired.iloc[:, 1]

    w_stat, w_p = stats.wilcoxon(x, y)
    t_stat, t_p = stats.ttest_rel(x, y)

    log_x  = np.log1p(x)
    log_y  = np.log1p(y)
    lt_stat, lt_p = stats.ttest_rel(log_x, log_y)

    return {
        "comparison":          f"{label_a} vs {label_b}",
        "n":                   len(paired),
        "wilcoxon_stat":       round(w_stat, 2),
        "wilcoxon_p":          round(w_p, 6),
        "wilcoxon_sig":        w_p < 0.05,
        "ttest_stat":          round(t_stat, 4),
        "ttest_p":             round(t_p, 6),
        "ttest_sig":           t_p < 0.05,
        "log_ttest_stat":      round(lt_stat, 4),
        "log_ttest_p":         round(lt_p, 6),
        "log_ttest_sig":       lt_p < 0.05,
    }


# ---------------------------------------------------------------------------
# Summary table builders
# ---------------------------------------------------------------------------

def model_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Overall model comparison table."""
    rows = []
    models = {
        "Naive DCF (Model A)":       ("intrinsic_value_per_share",        "naive_ape"),
        "LLM DCF (Model B)":         ("llm_intrinsic_value_per_share",    "llm_ape"),
        "Sector-Mean DCF (Model C)": ("sector_intrinsic_value_per_share", "sector_ape"),
    }

    for label, (pred_col, ape_col) in models.items():
        valid = df[[pred_col, "market_price", ape_col]].dropna()
        rows.append({
            "Model":          label,
            "N":              len(valid),
            "MdAPE (%)":      round(valid[ape_col].median() * 100, 2),
            "MAPE (%)":       round(valid[ape_col].mean()   * 100, 2),
            "MAE ($/share)":  round(mae(valid[pred_col], valid["market_price"]), 2),
        })

    summary = pd.DataFrame(rows).set_index("Model")

    # Add "Beat Naive" column
    naive_ape = df["naive_ape"]
    for label, (_, ape_col) in models.items():
        if label == "Naive DCF (Model A)":
            continue
        model_ape = df[ape_col]
        paired    = pd.concat([naive_ape, model_ape], axis=1).dropna()
        beat_rate = (paired.iloc[:, 1] < paired.iloc[:, 0]).mean()
        summary.loc[label, "Beat Naive (%)"] = round(beat_rate * 100, 1)

    return summary


def sector_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Sector-level model comparison (sectors with n ≥ 3)."""
    r = (df.groupby("ffi48_desc")
           .apply(lambda g: pd.Series({
               "N":                len(g),
               "Naive MdAPE (%)":  round(g["naive_ape"].median() * 100, 2),
               "LLM MdAPE (%)":    round(g["llm_ape"].median()   * 100, 2),
               "LLM Beat Naive":   round((g["llm_ape"] < g["naive_ape"]).mean() * 100, 1),
               "Naive Median Growth (%)": round(g["revenue_growth_3y"].median() * 100, 2),
               "LLM Median Growth (%)":   round(g["llm_revenue_growth"].median() * 100, 2),
               "LLM Median Margin (%)":   round(g["llm_ebit_margin"].median()    * 100, 2),
           }), include_groups=False)
           .query("N >= 3")
           .sort_values("LLM Beat Naive", ascending=False))
    r["LLM Improvement (%)"] = round(
        (r["Naive MdAPE (%)"] - r["LLM MdAPE (%)"]) / r["Naive MdAPE (%)"] * 100, 1
    )
    return r


def assumption_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics: Naive vs LLM assumptions."""
    rows = [
        ("Revenue Growth - Naive (trailing 3Y CAGR)",
         df["revenue_growth_3y"].median() * 100,
         df["revenue_growth_3y"].mean()   * 100,
         df["revenue_growth_3y"].std()    * 100),
        ("Revenue Growth - LLM",
         df["llm_revenue_growth"].median() * 100,
         df["llm_revenue_growth"].mean()   * 100,
         df["llm_revenue_growth"].std()    * 100),
        ("EBIT Margin - Naive (historical)",
         df["ebit_margin"].median() * 100,
         df["ebit_margin"].mean()   * 100,
         df["ebit_margin"].std()    * 100),
        ("EBIT Margin - LLM",
         df["llm_ebit_margin"].median() * 100,
         df["llm_ebit_margin"].mean()   * 100,
         df["llm_ebit_margin"].std()    * 100),
        ("Terminal Growth - LLM",
         df["llm_terminal_growth"].median() * 100,
         df["llm_terminal_growth"].mean()   * 100,
         df["llm_terminal_growth"].std()    * 100),
        ("WACC Adjustment - LLM",
         df["llm_wacc_adjustment"].median() * 100,
         df["llm_wacc_adjustment"].mean()   * 100,
         df["llm_wacc_adjustment"].std()    * 100),
    ]
    return pd.DataFrame(rows,
                        columns=["Assumption", "Median (%)", "Mean (%)", "Std (%)"]
                        ).set_index("Assumption").round(2)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_benchmark(processed_dir: Path = PROCESSED_DIR,
                  raw_dir: Path = RAW_DIR) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s - %(message)s")

    LOGGER.info("Loading data...")
    llm, ratios, dcf, dcf_sample = load_data(processed_dir, raw_dir)

    LOGGER.info("Building analysis frame...")
    df = build_analysis_frame(llm, ratios)
    df = compute_errors(df)

    n = len(df)
    LOGGER.info(
        "Apples-to-apples sample: DCF full panel=%d rows; DCF restricted to LLM keys=%d rows; clean paired sample=%d rows",
        len(dcf),
        len(dcf_sample),
        n,
    )

    # ---- Overall summary -----------------------------------------------
    summary = model_summary(df)
    print("\n" + "=" * 65)
    print("  OVERALL MODEL COMPARISON")
    print("=" * 65)
    print(summary.to_string())

    # ---- Statistical tests ---------------------------------------------
    tests_llm    = run_tests(df["naive_ape"], df["llm_ape"],
                             "Naive", "LLM")
    tests_sector = run_tests(df["naive_ape"].dropna(),
                             df["sector_ape"].reindex(df["naive_ape"].dropna().index),
                             "Naive", "Sector")

    tests_df = pd.DataFrame([tests_llm, tests_sector])
    print("\n" + "=" * 65)
    print("  STATISTICAL TESTS (Ho: models have equal accuracy)")
    print("=" * 65)
    print(tests_df[["comparison", "n",
                    "wilcoxon_p", "wilcoxon_sig",
                    "ttest_p",    "ttest_sig",
                    "log_ttest_p","log_ttest_sig"]].to_string(index=False))

    # ---- Sector breakdown ----------------------------------------------
    sector = sector_summary(df)
    print("\n" + "=" * 65)
    print("  SECTOR-LEVEL BREAKDOWN (n >= 3)")
    print("=" * 65)
    print(sector.to_string())

    # ---- Assumption descriptives ---------------------------------------
    assump = assumption_summary(df)
    print("\n" + "=" * 65)
    print("  ASSUMPTION DESCRIPTIVE STATISTICS")
    print("=" * 65)
    print(assump.to_string())

    # ---- Direction / valuation calls -----------------------------------
    df["naive_call"]  = np.where(df["intrinsic_value_per_share"]
                                 > df["market_price"], "undervalued", "overvalued")
    df["llm_call"]    = np.where(df["llm_intrinsic_value_per_share"]
                                 > df["market_price"], "undervalued", "overvalued")
    print("\n" + "=" * 65)
    print("  VALUATION DIRECTION (undervalued / overvalued calls)")
    print("=" * 65)
    print(f"  Naive  -> undervalued: "
          f"{(df['naive_call']=='undervalued').sum()} / {n} "
          f"({(df['naive_call']=='undervalued').mean()*100:.1f}%)")
    print(f"  LLM    -> undervalued: "
          f"{(df['llm_call']=='undervalued').sum()} / {n} "
          f"({(df['llm_call']=='undervalued').mean()*100:.1f}%)")

    # ---- Save outputs --------------------------------------------------
    processed_dir.mkdir(parents=True, exist_ok=True)
    sample_audit = build_sample_audit(dcf, dcf_sample, llm, df)

    summary.to_csv(processed_dir / "benchmark_summary.csv")
    sector.to_csv(processed_dir  / "benchmark_by_sector.csv")
    tests_df.to_csv(processed_dir / "benchmark_tests.csv", index=False)
    assump.to_csv(processed_dir  / "benchmark_assumptions.csv")
    sample_audit.to_csv(processed_dir / SAMPLE_AUDIT_FILE, index=False)

    detail_cols = [
        "ticker", "fyear", "ffi48_desc",
        "market_price",
        "intrinsic_value_per_share",        "naive_ape",
        "llm_intrinsic_value_per_share",    "llm_ape",
        "sector_intrinsic_value_per_share", "sector_ape",
        "revenue_growth_3y", "llm_revenue_growth",
        "ebit_margin",       "llm_ebit_margin",
        "llm_terminal_growth", "llm_wacc_adjustment",
        "wacc", "beta",
        "llm_reasoning_growth", "llm_reasoning_risks",
    ]
    detail_cols = [c for c in detail_cols if c in df.columns]
    df[detail_cols].to_csv(processed_dir / "benchmark_detail.csv", index=False)

    LOGGER.info("Saved benchmark outputs to %s", processed_dir)
    print(f"\nBenchmark complete - {n} companies analysed.")
    print(
        "    Apples-to-apples sample: "
        f"{len(dcf_sample)} DCF company-years matched to {len(llm)} LLM company-years "
        f"({n} after quality filters)."
    )
    print(f"    Outputs saved to: {processed_dir}")


if __name__ == "__main__":
    run_benchmark()
