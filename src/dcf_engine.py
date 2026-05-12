"""DCF valuation engine built on the WRDS raw data extracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TAX_RATE = 0.21
EQUITY_RISK_PREMIUM = 0.055
TERMINAL_GROWTH = 0.025
FORECAST_YEARS = 5


def load_raw_data(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load raw parquet inputs needed for DCF valuation."""
    files = {
        "fundamentals": "compustat_annual_fundamentals.parquet",
        "ratios": "firm_ratios.parquet",
        "ff": "fama_french_3factor_monthly.parquet",
        "crsp": "crsp_monthly_returns.parquet",
    }
    data: dict[str, pd.DataFrame] = {}
    for name, filename in files.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing required raw input: {path}")
        data[name] = pd.read_parquet(path)
    return data


def prepare_fundamentals(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Calculate company-year FCF and historical operating metrics."""
    data = fundamentals.copy()
    data["datadate"] = pd.to_datetime(data["datadate"], errors="coerce")
    numeric_columns = [
        "permno",
        "fyear",
        "revenue",
        "ebit",
        "depreciation_amortization",
        "capex",
        "working_capital",
        "shares_outstanding",
        "debt_current",
        "debt_long_term",
    ]
    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce").astype(float)

    data = data.sort_values(["permno", "fyear", "datadate"])
    data["delta_wcap"] = data.groupby("permno")["working_capital"].diff()
    data["fcf"] = (
        data["ebit"] * (1 - TAX_RATE)
        + data["depreciation_amortization"]
        - data["capex"]
        - data["delta_wcap"]
    )
    data["revenue_lag_3y"] = data.groupby("permno")["revenue"].shift(3)
    valid_revenue_cagr = ((data["revenue"] > 0) & (data["revenue_lag_3y"] > 0)).fillna(False)
    data["revenue_growth_3y"] = np.nan
    data.loc[valid_revenue_cagr, "revenue_growth_3y"] = (
        (data.loc[valid_revenue_cagr, "revenue"] / data.loc[valid_revenue_cagr, "revenue_lag_3y"]) ** (1 / 3) - 1
    )

    valid_revenue = ((data["revenue"].notna()) & (data["revenue"] != 0)).fillna(False)
    data["ebit_margin"] = np.nan
    data["historical_fcf_margin"] = np.nan
    data.loc[valid_revenue, "ebit_margin"] = data.loc[valid_revenue, "ebit"] / data.loc[valid_revenue, "revenue"]
    data.loc[valid_revenue, "historical_fcf_margin"] = data.loc[valid_revenue, "fcf"] / data.loc[valid_revenue, "revenue"]
    data["total_debt"] = data[["debt_current", "debt_long_term"]].fillna(0).sum(axis=1)
    return data


def calculate_rolling_betas(crsp: pd.DataFrame, ff: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Calculate 36-month rolling CAPM betas and the average annual risk-free rate."""
    returns = crsp.copy()
    factors = ff.copy()
    returns["date"] = pd.to_datetime(returns["date"], errors="coerce")
    factors["date"] = pd.to_datetime(factors["date"], errors="coerce")
    returns["month"] = returns["date"].dt.to_period("M")
    factors["month"] = factors["date"].dt.to_period("M")

    for column in ["permno", "ret", "market_cap", "prc"]:
        returns[column] = pd.to_numeric(returns[column], errors="coerce")
    for column in ["mktrf", "rf"]:
        factors[column] = pd.to_numeric(factors[column], errors="coerce")

    merged = returns.merge(factors[["month", "mktrf", "rf"]], on="month", how="left")
    merged = merged.sort_values(["permno", "date"])
    merged["stock_excess_return"] = merged["ret"] - merged["rf"]

    beta_pieces: list[pd.DataFrame] = []
    for _, group in merged.groupby("permno", sort=False):
        group = group.copy()
        covariance = group["stock_excess_return"].rolling(36, min_periods=24).cov(group["mktrf"])
        market_variance = group["mktrf"].rolling(36, min_periods=24).var()
        group["beta"] = covariance / market_variance
        beta_pieces.append(group)

    betas = pd.concat(beta_pieces, ignore_index=True)
    betas = betas.rename(columns={"date": "crsp_date"})
    average_monthly_rf = factors["rf"].dropna().mean()
    annual_rf = (1 + average_monthly_rf) ** 12 - 1
    return betas[["permno", "crsp_date", "beta", "market_cap", "prc"]], float(annual_rf)


def latest_by_permno(left: pd.DataFrame, right: pd.DataFrame, left_date: str, right_date: str) -> pd.DataFrame:
    """As-of join by permno using the latest right-hand observation at or before left_date."""
    pieces: list[pd.DataFrame] = []
    right_groups = {permno: group.sort_values(right_date) for permno, group in right.groupby("permno")}

    for permno, left_group in left.groupby("permno", sort=False):
        right_group = right_groups.get(permno)
        if right_group is None or right_group.empty:
            pieces.append(left_group.copy())
            continue
        merged = pd.merge_asof(
            left_group.sort_values(left_date),
            right_group,
            left_on=left_date,
            right_on=right_date,
            direction="backward",
        )
        if "permno_x" in merged.columns:
            merged = merged.rename(columns={"permno_x": "permno"}).drop(columns=["permno_y"], errors="ignore")
        pieces.append(merged)

    return pd.concat(pieces, ignore_index=True) if pieces else left.copy()


def attach_market_and_ratio_data(
    fundamentals: pd.DataFrame,
    betas: pd.DataFrame,
    ratios: pd.DataFrame,
) -> pd.DataFrame:
    """Attach latest beta, market price, market cap, and debt ratio to company-years."""
    data = latest_by_permno(fundamentals, betas, "datadate", "crsp_date")

    ratio_data = ratios.copy()
    ratio_data["public_date"] = pd.to_datetime(ratio_data["public_date"], errors="coerce")
    for column in ["permno", "debt_at"]:
        ratio_data[column] = pd.to_numeric(ratio_data[column], errors="coerce")
    ratio_data = ratio_data[["permno", "public_date", "debt_at"]].dropna(subset=["permno", "public_date"])
    data = latest_by_permno(data, ratio_data, "datadate", "public_date")
    return data


def calculate_wacc(data: pd.DataFrame, annual_rf: float) -> pd.DataFrame:
    """Calculate cost of capital inputs and WACC for each company-year."""
    result = data.copy()
    for column in ["beta", "debt_at", "market_cap", "total_debt", "prc"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)

    result["beta"] = result["beta"].fillna(1.0).clip(lower=-1.0, upper=3.0)
    result["cost_of_equity"] = annual_rf + result["beta"] * EQUITY_RISK_PREMIUM
    result["debt_at"] = result["debt_at"].fillna(0).clip(lower=0)
    result["cost_of_debt"] = 0.04 + result["debt_at"] * 0.02

    equity_value = result["market_cap"] / 1000.0
    debt_value = result["total_debt"].clip(lower=0)
    firm_value = equity_value + debt_value
    equity_weight = np.where(firm_value > 0, equity_value / firm_value, np.nan)
    debt_weight = np.where(firm_value > 0, debt_value / firm_value, np.nan)

    result["wacc"] = (
        equity_weight * result["cost_of_equity"]
        + debt_weight * result["cost_of_debt"] * (1 - TAX_RATE)
    )
    return result


def run_dcf_projection(row: pd.Series) -> tuple[float, float]:
    """Run a 5-year DCF projection and return intrinsic value plus per-share value."""
    required = ["fcf", "revenue_growth_3y", "wacc", "shares_outstanding"]
    if row[required].isna().any():
        return np.nan, np.nan
    if row["wacc"] <= TERMINAL_GROWTH or row["shares_outstanding"] <= 0:
        return np.nan, np.nan

    growth = float(np.clip(row["revenue_growth_3y"], -0.20, 0.40))
    projected_fcfs = [row["fcf"] * ((1 + growth) ** year) for year in range(1, FORECAST_YEARS + 1)]
    discount_factors = [(1 + row["wacc"]) ** year for year in range(1, FORECAST_YEARS + 1)]
    pv_fcfs = sum(fcf / discount for fcf, discount in zip(projected_fcfs, discount_factors))
    terminal_value = projected_fcfs[-1] * (1 + TERMINAL_GROWTH) / (row["wacc"] - TERMINAL_GROWTH)
    pv_terminal = terminal_value / ((1 + row["wacc"]) ** FORECAST_YEARS)
    intrinsic_value = pv_fcfs + pv_terminal
    intrinsic_value_per_share = intrinsic_value / row["shares_outstanding"]
    return intrinsic_value, intrinsic_value_per_share


def build_dcf_results(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Build and save company-year DCF valuation results."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data(raw_dir)

    fundamentals = prepare_fundamentals(raw["fundamentals"])
    betas, annual_rf = calculate_rolling_betas(raw["crsp"], raw["ff"])
    enriched = attach_market_and_ratio_data(fundamentals, betas, raw["ratios"])
    valued = calculate_wacc(enriched, annual_rf)

    dcf_values = valued.apply(run_dcf_projection, axis=1, result_type="expand")
    valued[["intrinsic_value", "intrinsic_value_per_share"]] = dcf_values
    valued["market_price"] = valued["prc"].abs()
    valued["price_to_intrinsic"] = valued["market_price"] / valued["intrinsic_value_per_share"]

    output_columns = [
        "permno",
        "gvkey",
        "tic",
        "fyear",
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
    results = valued[output_columns].rename(columns={"tic": "ticker"})
    results = results.dropna(subset=["intrinsic_value_per_share", "market_price"])
    results.to_parquet(processed_dir / "dcf_results.parquet", index=False)
    print_summary(results)
    return results


def print_summary(results: pd.DataFrame) -> None:
    """Print a compact valuation summary."""
    companies_valued = results["permno"].nunique()
    median_wacc = results["wacc"].median()
    median_beta = results["beta"].median()
    undervalued_share = (results["intrinsic_value_per_share"] > results["market_price"]).mean()

    print("DCF valuation summary")
    print(f"- Companies valued: {companies_valued:,}")
    print(f"- Median WACC: {median_wacc:.2%}")
    print(f"- Median beta: {median_beta:.2f}")
    print(f"- Intrinsic > market price: {undervalued_share:.2%}")


def main() -> None:
    build_dcf_results()


if __name__ == "__main__":
    main()
