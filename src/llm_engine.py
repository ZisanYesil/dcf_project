"""LLM-assisted DCF assumption generation with Gemini."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from google import genai
from tqdm.auto import tqdm


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env without requiring python-dotenv."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(PROJECT_ROOT / ".env")

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_OUTPUT_TOKENS = 1000
TEMPERATURE = 0.3
BATCH_SIZE = 10
BATCH_DELAY_SECONDS = 13
TAX_RATE = 0.21
FORECAST_YEARS = 5
LLM_RESULTS_FILE = "llm_dcf_results.parquet"
MAX_RATE_LIMIT_RETRIES = 3
MAX_PARSE_RETRIES = 1


SYSTEM_PROMPT = """You are a senior equity research analyst at a top-tier
investment bank. Your job is to estimate DCF assumptions for a company
based on its historical financial data.

You must respond with ONLY a valid JSON object, no explanation, no markdown.

Required JSON format:
{
  "revenue_growth_rate": <float, e.g. 0.08 for 8%>,
  "ebit_margin": <float, e.g. 0.15 for 15%>,
  "terminal_growth_rate": <float, between 0.01 and 0.04>,
  "wacc_adjustment": <float, adjustment to model WACC, e.g. 0.01>,
  "reasoning": {
    "growth": "<2-3 sentences justifying growth rate>",
    "margin": "<2-3 sentences justifying margin>",
    "risks": "<key risks that could invalidate these assumptions>"
  }
}"""

USER_PROMPT_TEMPLATE = """Analyze this company and provide DCF assumptions:

Company: {ticker} | Sector: {sector} | Year: {fyear}

HISTORICAL FINANCIALS (in millions USD):
- Revenue (last 3 years): {revenue_history}
- EBIT Margin (last 3 years): {ebit_margin_history}
- FCF (last 3 years): {fcf_history}
- Revenue Growth CAGR (3Y): {revenue_growth_3y:.1%}

BALANCE SHEET:
- Total Debt: {total_debt:.0f}M
- Debt/Assets: {debt_at:.2f}

MARKET DATA:
- Current Market Cap: {market_cap:.0f}M
- Beta: {beta:.2f}
- Model WACC: {wacc:.1%}

SECTOR BENCHMARKS:
- Sector Median Revenue Growth: {sector_median_growth:.1%}
- Sector Median EBIT Margin: {sector_median_margin:.1%}

Based on this data, what are your forward-looking DCF assumptions?"""

ASSUMPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "revenue_growth_rate": {"type": "number"},
        "ebit_margin": {"type": "number"},
        "terminal_growth_rate": {"type": "number"},
        "wacc_adjustment": {"type": "number"},
        "reasoning": {
            "type": "object",
            "properties": {
                "growth": {"type": "string"},
                "margin": {"type": "string"},
                "risks": {"type": "string"},
            },
            "required": ["growth", "margin", "risks"],
        },
    },
    "required": [
        "revenue_growth_rate",
        "ebit_margin",
        "terminal_growth_rate",
        "wacc_adjustment",
        "reasoning",
    ],
}


@dataclass(frozen=True)
class LLMContext:
    permno: float
    gvkey: str
    ticker: str
    fyear: int
    prompt: str
    latest_row: pd.Series


def load_inputs(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load DCF results and raw financial context files."""
    paths = {
        "dcf": processed_dir / "dcf_results.parquet",
        "fundamentals": raw_dir / "compustat_annual_fundamentals.parquet",
        "ratios": raw_dir / "firm_ratios.parquet",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required input files: {missing}")

    columns = {
        "dcf": None,
        "fundamentals": [
            "permno",
            "gvkey",
            "datadate",
            "fyear",
            "revenue",
            "ebit",
            "depreciation_amortization",
            "capex",
            "working_capital",
            "shares_outstanding",
            "debt_current",
            "debt_long_term",
        ],
        "ratios": [
            "permno",
            "public_date",
            "ffi48",
            "ffi48_desc",
            "npm",
            "debt_at",
        ],
    }
    return {name: pd.read_parquet(path, columns=columns[name]) for name, path in paths.items()}


def prepare_financial_history(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Recreate company-year FCF and margin fields used in LLM context."""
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
        data[column] = pd.to_numeric(data[column], errors="coerce").astype(float)

    data = data.sort_values(["permno", "fyear", "datadate"])
    data["delta_wcap"] = data.groupby("permno")["working_capital"].diff()
    data["fcf"] = (
        data["ebit"] * (1 - TAX_RATE)
        + data["depreciation_amortization"]
        - data["capex"]
        - data["delta_wcap"]
    )
    valid_revenue = ((data["revenue"].notna()) & (data["revenue"] != 0)).fillna(False)
    data["ebit_margin"] = np.nan
    data["fcf_margin"] = np.nan
    data.loc[valid_revenue, "ebit_margin"] = data.loc[valid_revenue, "ebit"] / data.loc[valid_revenue, "revenue"]
    data.loc[valid_revenue, "fcf_margin"] = data.loc[valid_revenue, "fcf"] / data.loc[valid_revenue, "revenue"]
    data["total_debt"] = data[["debt_current", "debt_long_term"]].fillna(0).sum(axis=1)
    data["dna_to_revenue"] = np.nan
    data["capex_to_revenue"] = np.nan
    data["delta_wcap_to_revenue"] = np.nan
    data.loc[valid_revenue, "dna_to_revenue"] = (
        data.loc[valid_revenue, "depreciation_amortization"] / data.loc[valid_revenue, "revenue"]
    )
    data.loc[valid_revenue, "capex_to_revenue"] = data.loc[valid_revenue, "capex"] / data.loc[valid_revenue, "revenue"]
    data.loc[valid_revenue, "delta_wcap_to_revenue"] = (
        data.loc[valid_revenue, "delta_wcap"] / data.loc[valid_revenue, "revenue"]
    )
    return data


def prepare_sector_medians(ratios: pd.DataFrame) -> pd.DataFrame:
    """Calculate sector medians by Fama-French 48 industry."""
    data = ratios.copy()
    for column in ["ffi48", "roe", "roa", "npm", "debt_at"]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["public_date"] = pd.to_datetime(data["public_date"], errors="coerce")
    medians = (
        data.groupby("ffi48", dropna=False)
        .agg(
            sector_median_margin=("npm", "median"),
            sector_median_debt_at=("debt_at", "median"),
            sector=("ffi48_desc", "first"),
        )
        .reset_index()
    )
    return medians


def latest_company_years(dcf: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest available valuation year for each company."""
    data = dcf.copy()
    data["datadate"] = pd.to_datetime(data["datadate"], errors="coerce")
    data["fyear"] = pd.to_numeric(data["fyear"], errors="coerce")
    return (
        data.sort_values(["permno", "fyear", "datadate"])
        .groupby("permno", as_index=False, group_keys=False)
        .tail(1)
        .reset_index(drop=True)
    )


def format_money_history(values: pd.Series) -> str:
    return ", ".join("NA" if pd.isna(value) else f"{value:,.0f}" for value in values)


def format_percent_history(values: pd.Series) -> str:
    return ", ".join("NA" if pd.isna(value) else f"{value:.1%}" for value in values)


def calculate_sector_growth(history: pd.DataFrame, sector_frame: pd.DataFrame) -> pd.DataFrame:
    """Estimate sector median 3-year growth from company histories."""
    latest_history = history.sort_values(["permno", "fyear"]).groupby("permno", as_index=False).tail(1)
    latest_history = latest_history[["permno", "revenue", "fyear"]].rename(columns={"revenue": "latest_revenue"})
    lagged = history.copy()
    lagged["target_fyear"] = lagged["fyear"] + 3
    latest_history = latest_history.merge(
        lagged[["permno", "target_fyear", "revenue"]],
        left_on=["permno", "fyear"],
        right_on=["permno", "target_fyear"],
        how="left",
    )
    latest_history["company_growth_3y"] = np.where(
        (latest_history["latest_revenue"] > 0) & (latest_history["revenue"] > 0),
        (latest_history["latest_revenue"] / latest_history["revenue"]) ** (1 / 3) - 1,
        np.nan,
    )
    return latest_history[["permno", "company_growth_3y"]].merge(sector_frame, on="permno", how="left")


def build_contexts(
    dcf_latest: pd.DataFrame,
    history: pd.DataFrame,
    ratios: pd.DataFrame,
    sector_medians: pd.DataFrame,
) -> list[LLMContext]:
    """Build per-company prompts for Gemini models."""
    latest_ratios = (
        ratios.assign(public_date=pd.to_datetime(ratios["public_date"], errors="coerce"))
        .sort_values(["permno", "public_date"])
        .groupby("permno", as_index=False, group_keys=False)
        .tail(1)
    )
    latest_ratios = latest_ratios.merge(sector_medians, on="ffi48", how="left")
    latest_rows = dcf_latest.merge(
        latest_ratios[["permno", "ffi48", "sector", "sector_median_margin", "sector_median_debt_at", "debt_at"]],
        on="permno",
        how="left",
    )

    contexts: list[LLMContext] = []
    history_groups = {permno: group.sort_values("fyear") for permno, group in history.groupby("permno")}
    sector_growth = calculate_sector_growth(history, latest_ratios[["permno", "ffi48"]])
    sector_growth_medians = (
        sector_growth.groupby("ffi48")["company_growth_3y"].median().rename("sector_median_growth").reset_index()
    )
    latest_rows = latest_rows.merge(sector_growth_medians, on="ffi48", how="left")

    for _, row in latest_rows.iterrows():
        company_history = history_groups.get(row["permno"])
        if company_history is None:
            continue
        company_history = company_history[company_history["fyear"] <= row["fyear"]].tail(3)
        if company_history.empty:
            continue

        latest_fundamental = company_history.tail(1).iloc[0]
        market_cap = row["market_price"] * latest_fundamental["shares_outstanding"]
        sector = row.get("sector")
        if pd.isna(sector):
            sector = f"FFI48 {row.get('ffi48', 'Unknown')}"

        context_values = {
            "ticker": row["ticker"],
            "sector": sector,
            "fyear": int(row["fyear"]),
            "revenue_history": format_money_history(company_history["revenue"]),
            "ebit_margin_history": format_percent_history(company_history["ebit_margin"]),
            "fcf_history": format_money_history(company_history["fcf"]),
            "revenue_growth_3y": row["revenue_growth_3y"] if pd.notna(row["revenue_growth_3y"]) else 0.0,
            "total_debt": latest_fundamental["total_debt"] if pd.notna(latest_fundamental["total_debt"]) else 0.0,
            "debt_at": row["debt_at"] if pd.notna(row["debt_at"]) else 0.0,
            "market_cap": market_cap if pd.notna(market_cap) else 0.0,
            "beta": row["beta"] if pd.notna(row["beta"]) else 1.0,
            "wacc": row["wacc"] if pd.notna(row["wacc"]) else 0.08,
            "sector_median_growth": row["sector_median_growth"] if pd.notna(row["sector_median_growth"]) else 0.0,
            "sector_median_margin": row["sector_median_margin"] if pd.notna(row["sector_median_margin"]) else 0.0,
        }
        prompt = USER_PROMPT_TEMPLATE.format(**context_values)
        latest_row = pd.concat([row, latest_fundamental.add_prefix("fund_")])
        contexts.append(
            LLMContext(
                permno=row["permno"],
                gvkey=row["gvkey"],
                ticker=row["ticker"],
                fyear=int(row["fyear"]),
                prompt=prompt,
                latest_row=latest_row,
            )
        )

    return contexts


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating accidental surrounding text."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def parsed_gemini_response(response: Any, ticker: str) -> dict[str, Any]:
    """Extract structured JSON from a Gemini response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, dict):
        return parsed
    if parsed is not None and hasattr(parsed, "model_dump"):
        return parsed.model_dump()

    text = getattr(response, "text", "") or ""
    try:
        return parse_json_object(text)
    except json.JSONDecodeError as exc:
        preview = text.replace("\n", " ")[:500]
        raise ValueError(f"Gemini returned invalid JSON for {ticker}: {preview!r}") from exc


def clip_assumption(assumptions: dict[str, Any], key: str, lower: float, upper: float, ticker: str) -> None:
    value = float(assumptions[key])
    clipped = float(np.clip(value, lower, upper))
    if clipped != value:
        LOGGER.warning(
            "Clipped %s for %s from %.4f to %.4f; allowed range is [%.4f, %.4f].",
            key,
            ticker,
            value,
            clipped,
            lower,
            upper,
        )
    assumptions[key] = clipped


def validate_assumptions(assumptions: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Clip LLM assumptions to defensible DCF bounds."""
    bounds = {
        "revenue_growth_rate": (-0.30, 0.50),
        "ebit_margin": (-0.30, 0.70),
        "terminal_growth_rate": (0.01, 0.04),
        "wacc_adjustment": (-0.03, 0.03),
    }
    for key, (lower, upper) in bounds.items():
        clip_assumption(assumptions, key, lower, upper, ticker)
    return assumptions


def call_gemini(client: genai.Client, prompt: str, ticker: str) -> dict[str, Any]:
    """Call Gemini and parse the structured JSON response."""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "temperature": TEMPERATURE,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": ASSUMPTION_SCHEMA,
        },
    )
    assumptions = parsed_gemini_response(response, ticker)
    return validate_assumptions(assumptions, ticker)


def llm_dcf_value(row: pd.Series, assumptions: dict[str, Any]) -> float:
    """Re-run a 5-year DCF using LLM growth, margin, terminal growth, and WACC adjustment."""
    revenue = row.get("fund_revenue")
    shares = row.get("fund_shares_outstanding")
    if pd.isna(revenue) or pd.isna(shares) or shares <= 0:
        return np.nan

    growth = float(np.clip(assumptions["revenue_growth_rate"], -0.20, 0.40))
    ebit_margin = float(np.clip(assumptions["ebit_margin"], -0.25, 0.60))
    terminal_growth = float(np.clip(assumptions["terminal_growth_rate"], 0.0, 0.05))
    wacc = float(row["wacc"]) + float(assumptions.get("wacc_adjustment", 0.0))
    wacc = max(wacc, terminal_growth + 0.005)

    dna_ratio = 0.0 if pd.isna(row.get("fund_dna_to_revenue")) else row["fund_dna_to_revenue"]
    capex_ratio = 0.0 if pd.isna(row.get("fund_capex_to_revenue")) else row["fund_capex_to_revenue"]
    wcap_ratio = 0.0 if pd.isna(row.get("fund_delta_wcap_to_revenue")) else row["fund_delta_wcap_to_revenue"]

    fcfs: list[float] = []
    projected_revenue = float(revenue)
    for _ in range(FORECAST_YEARS):
        projected_revenue *= 1 + growth
        fcf = (
            projected_revenue * ebit_margin * (1 - TAX_RATE)
            + projected_revenue * dna_ratio
            - projected_revenue * capex_ratio
            - projected_revenue * wcap_ratio
        )
        fcfs.append(fcf)

    pv_fcfs = sum(fcf / ((1 + wacc) ** year) for year, fcf in enumerate(fcfs, start=1))
    terminal_value = fcfs[-1] * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1 + wacc) ** FORECAST_YEARS)
    return (pv_fcfs + pv_terminal) / shares


def flatten_assumptions(assumptions: dict[str, Any]) -> dict[str, Any]:
    reasoning = assumptions.get("reasoning", {})
    return {
        "llm_revenue_growth": assumptions.get("revenue_growth_rate"),
        "llm_ebit_margin": assumptions.get("ebit_margin"),
        "llm_terminal_growth": assumptions.get("terminal_growth_rate"),
        "llm_wacc_adjustment": assumptions.get("wacc_adjustment"),
        "llm_reasoning_growth": reasoning.get("growth"),
        "llm_reasoning_margin": reasoning.get("margin"),
        "llm_reasoning_risks": reasoning.get("risks"),
    }


def llm_output_columns(dcf_columns: list[str]) -> list[str]:
    return dcf_columns + [
        "fund_revenue",
        "fund_shares_outstanding",
        "fund_dna_to_revenue",
        "fund_capex_to_revenue",
        "fund_delta_wcap_to_revenue",
        "llm_revenue_growth",
        "llm_ebit_margin",
        "llm_terminal_growth",
        "llm_wacc_adjustment",
        "llm_reasoning_growth",
        "llm_reasoning_margin",
        "llm_reasoning_risks",
        "llm_intrinsic_value_per_share",
        "llm_error",
    ]


def skipped_output(context: LLMContext, error: Exception) -> dict[str, Any]:
    output = context.latest_row.to_dict()
    output.update(
        {
            "llm_revenue_growth": np.nan,
            "llm_ebit_margin": np.nan,
            "llm_terminal_growth": np.nan,
            "llm_wacc_adjustment": np.nan,
            "llm_reasoning_growth": None,
            "llm_reasoning_margin": None,
            "llm_reasoning_risks": None,
            "llm_intrinsic_value_per_share": np.nan,
            "llm_error": str(error),
        }
    )
    return output


def save_llm_results(rows: list[dict[str, Any]], output_path: Path, output_columns: list[str]) -> pd.DataFrame:
    results = pd.DataFrame(rows)
    if results.empty:
        results = pd.DataFrame(columns=output_columns)
    else:
        for column in output_columns:
            if column not in results.columns:
                results[column] = pd.NA
        results = results[output_columns]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(output_path, index=False)
    return results


def is_quota_error(exc: Exception) -> bool:
    parts = [str(exc)]
    cause = getattr(exc, "__cause__", None)
    while cause is not None:
        parts.append(str(cause))
        cause = getattr(cause, "__cause__", None)
    text = " ".join(parts).lower()
    return (
        "quota" in text
        or "429" in text
        or "resource_exhausted" in text
        or "billing" in text
        or "payment required" in text
    )


def is_parse_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "invalid json" in text or isinstance(exc, json.JSONDecodeError)


def retry_delay_seconds(exc: Exception) -> int:
    text = str(exc)
    match = __import__("re").search(r"retry(?: in|Delay')?:?\s*'?(\d+(?:\.\d+)?)s", text, __import__("re").IGNORECASE)
    if match:
        return int(float(match.group(1))) + 2
    match = __import__("re").search(r"retryDelay': '(\d+)s", text)
    if match:
        return int(match.group(1)) + 2
    return 65


def run_llm_dcf(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    test: bool = False,
    limit: int | None = None,
) -> pd.DataFrame:
    """Generate LLM assumptions and save latest-year LLM DCF valuations."""
    inputs = load_inputs(raw_dir, processed_dir)
    output_path = processed_dir / LLM_RESULTS_FILE
    output_columns = llm_output_columns(list(inputs["dcf"].columns))
    dcf_latest = latest_company_years(inputs["dcf"])
    history = prepare_financial_history(inputs["fundamentals"])
    sector_medians = prepare_sector_medians(inputs["ratios"])
    contexts = build_contexts(dcf_latest, history, inputs["ratios"], sector_medians)
    if test:
        contexts = contexts[:5]
    if limit is not None:
        contexts = contexts[:limit]

    existing_rows: list[dict[str, Any]] = []
    completed_permnos: set[Any] = set()
    if output_path.exists():
        existing = pd.read_parquet(output_path)
        if not existing.empty and "permno" in existing.columns:
            if "llm_error" in existing.columns:
                retryable_errors = existing["llm_error"].notna()
                if retryable_errors.any():
                    LOGGER.info("Retrying %s companies with previous LLM errors.", int(retryable_errors.sum()))
                existing = existing[~retryable_errors].copy()
            existing_rows = existing.to_dict("records")
            completed_permnos = set(existing["permno"].dropna().tolist())
            contexts = [context for context in contexts if context.permno not in completed_permnos]
            LOGGER.info("Resuming from %s completed companies in %s.", len(completed_permnos), output_path)

    client = genai.Client()
    rows: list[dict[str, Any]] = existing_rows
    for start in tqdm(range(0, len(contexts), BATCH_SIZE), desc="LLM DCF batches", unit="batch"):
        batch = contexts[start : start + BATCH_SIZE]
        for context in tqdm(batch, desc="Companies", unit="company", leave=False):
            assumptions = None
            parse_attempts = 0
            for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
                try:
                    assumptions = call_gemini(client, context.prompt, context.ticker)
                    break
                except Exception as exc:
                    if is_parse_error(exc) and parse_attempts < MAX_PARSE_RETRIES:
                        parse_attempts += 1
                        LOGGER.warning(
                            "Gemini returned invalid JSON for %s. Retrying parse failure %s/%s.",
                            context.ticker,
                            parse_attempts,
                            MAX_PARSE_RETRIES,
                        )
                        time.sleep(2)
                        continue
                    if is_quota_error(exc):
                        delay = retry_delay_seconds(exc)
                        if attempt < MAX_RATE_LIMIT_RETRIES:
                            LOGGER.warning(
                                "Gemini rate/quota limit for %s. Waiting %s seconds before retry %s/%s.",
                                context.ticker,
                                delay,
                                attempt + 1,
                                MAX_RATE_LIMIT_RETRIES,
                            )
                            save_llm_results(rows, output_path, output_columns)
                            time.sleep(delay)
                            continue
                        save_llm_results(rows, output_path, output_columns)
                        raise RuntimeError(
                            f"Gemini quota/billing limit reached. Saved {len(rows)} partial results to {output_path}."
                        ) from exc
                    LOGGER.warning("Skipping %s after Gemini error: %s", context.ticker, exc)
                    rows.append(skipped_output(context, exc))
                    save_llm_results(rows, output_path, output_columns)
                    assumptions = None
                    break
            if assumptions is None:
                continue
            output = context.latest_row.to_dict()
            output.update(flatten_assumptions(assumptions))
            output["llm_intrinsic_value_per_share"] = llm_dcf_value(context.latest_row, assumptions)
            output["llm_error"] = None
            rows.append(output)
            save_llm_results(rows, output_path, output_columns)
        if start + BATCH_SIZE < len(contexts):
            time.sleep(BATCH_DELAY_SECONDS)

    return save_llm_results(rows, output_path, output_columns)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    parser = argparse.ArgumentParser(description="Run Gemini-assisted DCF valuations.")
    parser.add_argument("--test", action="store_true", help="Process only the first 5 companies.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N companies total.")
    args = parser.parse_args()

    results = run_llm_dcf(test=args.test, limit=args.limit)
    print(f"Saved LLM DCF results for {len(results):,} latest company-years.")


if __name__ == "__main__":
    main()
