"""Monte Carlo uncertainty quantification for Naive and LLM DCF models."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

MAX_ABS_INTRINSIC = 5_000
MIN_MARKET_PRICE = 1.0
MIN_LLM_GROWTH = -0.30

TAX_RATE = 0.21
FORECAST_YEARS = 5
NAIVE_TERMINAL_GROWTH = 0.025
GROWTH_MARGIN_RHO = 0.30


@dataclass(frozen=True)
class MonteCarloConfig:
    n_sims: int = 10_000
    seed: int = 42
    processed_dir: Path = PROCESSED_DIR
    raw_dir: Path = RAW_DIR
    rho: float = GROWTH_MARGIN_RHO
    naive_sigma_floor: float = 0.03
    margin_sigma_floor: float = 0.02
    llm_sigma_scale: float = 0.60
    wacc_sigma: float = 0.01


def load_llm_results(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    path = processed_dir / "llm_dcf_results.parquet"
    if not path.exists():
        raise FileNotFoundError(f"LLM DCF results not found: {path}")
    return pd.read_parquet(path)


def prepare_fundamental_fallback(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Build fund_* columns from raw Compustat when older LLM outputs lack them."""
    path = raw_dir / "compustat_annual_fundamentals.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Compustat fundamentals not found for Monte Carlo fallback: {path}")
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
    for column in ["permno", "fyear", "revenue", "depreciation_amortization", "capex", "working_capital", "shares_outstanding"]:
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
    merge_keys = ["permno", "fyear"]
    existing_fund_cols = [column for column in required if column in df.columns]
    data = df.drop(columns=existing_fund_cols, errors="ignore")
    return data.merge(fallback, on=merge_keys, how="left")


def build_analysis_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same core quality filters used by benchmark.py."""
    data = df.copy()
    if "llm_error" in data.columns:
        data = data[data["llm_error"].isna()].copy()

    numeric_columns = [
        "market_price",
        "intrinsic_value_per_share",
        "llm_intrinsic_value_per_share",
        "llm_revenue_growth",
        "revenue_growth_3y",
        "llm_ebit_margin",
        "ebit_margin",
        "wacc",
        "fund_revenue",
        "fund_shares_outstanding",
        "fund_dna_to_revenue",
        "fund_capex_to_revenue",
        "fund_delta_wcap_to_revenue",
        "llm_terminal_growth",
        "llm_wacc_adjustment",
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
    required = [
        "fund_revenue",
        "fund_shares_outstanding",
        "revenue_growth_3y",
        "llm_revenue_growth",
        "ebit_margin",
        "llm_ebit_margin",
        "wacc",
    ]
    for column in required:
        mask &= data[column].notna()
    mask &= data["fund_shares_outstanding"] > 0
    return data[mask].copy()


def global_sigmas(df: pd.DataFrame, config: MonteCarloConfig) -> dict[str, float]:
    naive_growth_std = df["revenue_growth_3y"].std(skipna=True)
    margin_std = pd.concat([df["ebit_margin"], df["llm_ebit_margin"]], ignore_index=True).std(skipna=True)
    naive_growth_std = max(float(naive_growth_std), config.naive_sigma_floor)
    margin_std = max(float(margin_std), config.margin_sigma_floor)
    return {
        "naive_growth": naive_growth_std,
        "llm_growth": max(naive_growth_std * config.llm_sigma_scale, config.naive_sigma_floor / 2),
        "margin": margin_std,
    }


def correlated_draws(
    rng: np.random.Generator,
    n_sims: int,
    growth_mu: float,
    growth_sigma: float,
    margin_mu: float,
    margin_sigma: float,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    cov = np.array([[1.0, rho], [rho, 1.0]])
    chol = np.linalg.cholesky(cov)
    shocks = rng.standard_normal((2, n_sims))
    correlated = chol @ shocks
    growth = growth_mu + growth_sigma * correlated[0]
    margin = margin_mu + margin_sigma * correlated[1]
    return growth, margin


def simulate_dcf(
    row: pd.Series,
    rng: np.random.Generator,
    n_sims: int,
    growth_mu: float,
    growth_sigma: float,
    margin_mu: float,
    margin_sigma: float,
    terminal_growth: float,
    wacc_mu: float,
    wacc_sigma: float,
    rho: float,
) -> np.ndarray:
    growth, margin = correlated_draws(rng, n_sims, growth_mu, growth_sigma, margin_mu, margin_sigma, rho)
    growth = np.clip(growth, -0.30, 0.50)
    margin = np.clip(margin, -0.30, 0.70)
    terminal_growth = float(np.clip(terminal_growth, 0.01, 0.04))
    wacc = rng.normal(wacc_mu, wacc_sigma, n_sims)
    wacc = np.clip(wacc, terminal_growth + 0.005, 0.25)

    revenue = float(row["fund_revenue"])
    shares = float(row["fund_shares_outstanding"])
    dna_ratio = 0.0 if pd.isna(row.get("fund_dna_to_revenue")) else float(row["fund_dna_to_revenue"])
    capex_ratio = 0.0 if pd.isna(row.get("fund_capex_to_revenue")) else float(row["fund_capex_to_revenue"])
    wcap_ratio = 0.0 if pd.isna(row.get("fund_delta_wcap_to_revenue")) else float(row["fund_delta_wcap_to_revenue"])

    years = np.arange(1, FORECAST_YEARS + 1)
    revenue_paths = revenue * ((1 + growth[:, None]) ** years[None, :])
    fcf_paths = (
        revenue_paths * margin[:, None] * (1 - TAX_RATE)
        + revenue_paths * dna_ratio
        - revenue_paths * capex_ratio
        - revenue_paths * wcap_ratio
    )
    discount_factors = (1 + wacc[:, None]) ** years[None, :]
    pv_fcfs = (fcf_paths / discount_factors).sum(axis=1)
    terminal_values = fcf_paths[:, -1] * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal = terminal_values / ((1 + wacc) ** FORECAST_YEARS)
    return (pv_fcfs + pv_terminal) / shares


def summarize_distribution(values: np.ndarray, market_price: float) -> dict[str, float]:
    percentiles = np.percentile(values, [10, 25, 50, 75, 90])
    return {
        "p10": float(percentiles[0]),
        "p25": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p75": float(percentiles[3]),
        "p90": float(percentiles[4]),
        "p_undervalued": float((values > market_price).mean()),
        "simulation_std": float(np.std(values, ddof=1)),
    }


def simulate_company(row: pd.Series, rng: np.random.Generator, sigmas: dict[str, float], config: MonteCarloConfig) -> dict:
    naive_values = simulate_dcf(
        row=row,
        rng=rng,
        n_sims=config.n_sims,
        growth_mu=float(row["revenue_growth_3y"]),
        growth_sigma=sigmas["naive_growth"],
        margin_mu=float(row["ebit_margin"]),
        margin_sigma=sigmas["margin"],
        terminal_growth=NAIVE_TERMINAL_GROWTH,
        wacc_mu=float(row["wacc"]),
        wacc_sigma=config.wacc_sigma,
        rho=config.rho,
    )
    llm_wacc_mu = float(row["wacc"]) + (0.0 if pd.isna(row.get("llm_wacc_adjustment")) else float(row["llm_wacc_adjustment"]))
    llm_terminal_growth = row.get("llm_terminal_growth")
    if pd.isna(llm_terminal_growth):
        llm_terminal_growth = NAIVE_TERMINAL_GROWTH

    llm_values = simulate_dcf(
        row=row,
        rng=rng,
        n_sims=config.n_sims,
        growth_mu=float(row["llm_revenue_growth"]),
        growth_sigma=sigmas["llm_growth"],
        margin_mu=float(row["llm_ebit_margin"]),
        margin_sigma=sigmas["margin"],
        terminal_growth=float(llm_terminal_growth),
        wacc_mu=llm_wacc_mu,
        wacc_sigma=config.wacc_sigma,
        rho=config.rho,
    )

    market_price = float(row["market_price"])
    naive = summarize_distribution(naive_values, market_price)
    llm = summarize_distribution(llm_values, market_price)

    result = {
        "permno": row.get("permno"),
        "gvkey": row.get("gvkey"),
        "ticker": row.get("ticker"),
        "fyear": row.get("fyear"),
        "datadate": row.get("datadate"),
        "market_price": market_price,
        "naive_point_value": row.get("intrinsic_value_per_share"),
        "llm_point_value": row.get("llm_intrinsic_value_per_share"),
    }
    for key, value in naive.items():
        result[f"naive_{key}"] = value
    for key, value in llm.items():
        result[f"llm_{key}"] = value
    result["p_undervalued_shift_llm_vs_naive"] = result["llm_p_undervalued"] - result["naive_p_undervalued"]
    return result


def ape(predicted: pd.Series, actual: pd.Series) -> pd.Series:
    return ((predicted - actual).abs() / actual.abs()).replace([np.inf, -np.inf], np.nan)


def build_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, prefix, point_col in [
        ("Naive", "naive", "naive_point_value"),
        ("LLM", "llm", "llm_point_value"),
    ]:
        coverage = ((results["market_price"] >= results[f"{prefix}_p10"]) & (results["market_price"] <= results[f"{prefix}_p90"])).mean()
        median_sim_std = results[f"{prefix}_simulation_std"].median()
        p50_mdape = ape(results[f"{prefix}_p50"], results["market_price"]).median()
        point_mdape = ape(results[point_col], results["market_price"]).median()
        rows.append(
            {
                "model": label,
                "n_companies": len(results),
                "coverage_market_within_p10_p90": coverage,
                "median_simulation_std": median_sim_std,
                "median_p50_mdape": p50_mdape,
                "point_estimate_mdape": point_mdape,
                "median_p_undervalued": results[f"{prefix}_p_undervalued"].median(),
            }
        )
    return pd.DataFrame(rows)


def run_monte_carlo(
    n_sims: int = 10_000,
    seed: int = 42,
    processed_dir: Path = PROCESSED_DIR,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")
    config = MonteCarloConfig(n_sims=n_sims, seed=seed, processed_dir=processed_dir, raw_dir=raw_dir)
    rng = np.random.default_rng(config.seed)

    LOGGER.info("Loading LLM DCF results.")
    raw = load_llm_results(config.processed_dir)
    raw = ensure_fund_columns(raw, config.raw_dir)
    df = build_analysis_frame(raw)
    sigmas = global_sigmas(df, config)
    LOGGER.info("Clean Monte Carlo sample: %s companies", len(df))
    LOGGER.info("Simulation sigmas: %s", sigmas)

    rows = [
        simulate_company(row, rng, sigmas, config)
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Monte Carlo companies", unit="company")
    ]
    results = pd.DataFrame(rows)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(config.processed_dir / "monte_carlo_results.parquet", index=False)
    summary = build_summary(results)
    summary.to_csv(config.processed_dir / "monte_carlo_summary.csv", index=False)

    LOGGER.info("Saved Monte Carlo outputs to %s", config.processed_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Monte Carlo DCF uncertainty analysis.")
    parser.add_argument("--n-sims", type=int, default=10_000, help="Number of simulations per company.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    results = run_monte_carlo(n_sims=args.n_sims, seed=args.seed)
    print(f"Monte Carlo complete: {len(results):,} companies analysed.")
    print(f"Outputs saved to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
