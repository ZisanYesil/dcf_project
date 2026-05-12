# AI-Augmented DCF Valuation

This repository contains an independent research project on whether LLM-assisted DCF assumptions improve valuation accuracy relative to traditional trailing-data DCF assumptions.

The core question is:

> Do LLM-generated DCF assumptions add value beyond naive historical extrapolation and beyond simple mechanical shrinkage toward sector priors?

The project uses WRDS-style accounting, market, factor, and firm-ratio data to build a traditional DCF engine, generate LLM-assisted assumptions, run paired model benchmarks, test assumption behavior, and produce paper-ready figures.

## Key Findings

The latest benchmark is deliberately paired: traditional DCF observations are restricted to the same company-year keys covered by the LLM engine.

| Result | Value | Interpretation |
|---|---:|---|
| Full traditional DCF panel | 4,979 rows | Broad historical DCF panel before pairing |
| Traditional DCF companies | 620 | Full DCF universe |
| Raw LLM-covered sample | 129 company-years | Observations where LLM assumptions exist |
| Clean paired LLM benchmark sample | 123 company-years | Main LLM vs Naive benchmark |
| LLM beats Naive DCF | 68.3% | In the clean paired sample |
| Shrinkage benchmark sample | 107 company-years | Subset with usable sector priors |
| LLM beats Fixed 50/50 Shrinkage | 78.5% | In the sector-prior shrinkage sample |
| LLM beats LOO Optimized Shrinkage | 78.5% | In the sector-prior shrinkage sample |
| LLM vs Fixed Shrinkage Wilcoxon p-value | 1.35e-11 | Strong paired evidence |
| LLM vs LOO Optimized Shrinkage Wilcoxon p-value | 1.82e-11 | Strong paired evidence |

Important interpretation:

> LLM assumptions are partly explainable by naive company inputs and sector medians, but the LLM still materially outperforms both fixed and leave-one-out optimized shrinkage controls in the sector-prior sample. Therefore, the observed LLM gain is not fully explained by mechanical shrinkage.

## Methodology Overview

```text
Raw WRDS-style data
        |
        v
Data pipeline
        |
        +--> Compustat fundamentals
        +--> CRSP monthly returns
        +--> Fama-French factors
        +--> Firm ratios and sector labels
        |
        v
Traditional DCF engine
        |
        +--> Naive DCF values
        |
        v
LLM engine
        |
        +--> Gemini assumptions: growth, margin, terminal growth, WACC adjustment
        +--> LLM DCF values
        |
        v
Paired benchmark
        |
        +--> Restrict DCF sample to LLM-covered company-years
        +--> Compare Naive, LLM, Sector-Mean, and Shrinkage models
        |
        v
Assumption diagnostics
        |
        +--> Mean reversion tests
        +--> Crisis-window tests
        +--> LLM-vs-shrinkage replication tests
        +--> Reasoning quality audit
        |
        v
Notebook, dashboard, and paper figures
```

## Models Compared

| Model | Growth assumption | Margin assumption | Purpose |
|---|---|---|---|
| Naive DCF | Trailing 3-year revenue CAGR | Historical EBIT margin | Baseline historical extrapolation |
| LLM DCF | Gemini-generated forward growth | Gemini-generated EBIT margin | AI-assisted assumption model |
| Sector-Mean DCF | Sector median growth | Sector median margin | Simple sector benchmark |
| Fixed Shrinkage DCF | 50% naive + 50% sector median | 50% historical + 50% sector median | Transparent mechanical control |
| LOO Optimized Shrinkage DCF | Cross-validated convex blend | Cross-validated convex blend | Stronger mechanical control |

The optimized shrinkage model uses leave-one-out fitting: each held-out company-year is valued using shrinkage weights selected on all other observations.

## Repository Structure

```text
dcf_project/
  dashboard/
    app.py
  data/
    raw/
      .gitkeep
    processed/
      .gitkeep
      benchmark_*.csv
      shrinkage_*.csv
      assumption_analysis_*.csv
      *.parquet
  notebooks/
    analysis.ipynb
  paper/
    results.md
    figures/
      fig0_*.png ... fig17_*.png
  src/
    data_pipeline.py
    dcf_engine.py
    llm_engine.py
    benchmark.py
    assumption_analysis.py
    monte_carlo.py
    wacc_engine.py
  requirements.txt
```

## Main Output Files

| File | Description |
|---|---|
| `data/processed/dcf_results.parquet` | Full traditional DCF panel |
| `data/processed/llm_dcf_results.parquet` | LLM-covered DCF results and reasoning |
| `data/processed/dcf_results_llm_sample.parquet` | Traditional DCF restricted to LLM-covered keys |
| `data/processed/benchmark_sample_audit.csv` | Audit trail for paired sample construction |
| `data/processed/benchmark_summary.csv` | Naive, LLM, and Sector-Mean benchmark summary |
| `data/processed/benchmark_tests.csv` | Paired statistical tests |
| `data/processed/shrinkage_sample_audit.csv` | Audit trail for shrinkage sample construction |
| `data/processed/shrinkage_benchmark_summary.csv` | Naive, LLM, Sector, and Shrinkage horse race |
| `data/processed/shrinkage_benchmark_tests.csv` | LLM-vs-shrinkage paired tests |
| `data/processed/llm_shrinkage_replication.csv` | How well naive and sector priors replicate LLM assumptions |
| `data/processed/llm_residual_value_test.csv` | Whether LLM deviations from shrinkage explain incremental accuracy |
| `data/processed/reasoning_quality_audit.csv` | Automated first-pass reasoning quality audit |
| `paper/results.md` | Full academic paper draft with verified project results |
| `paper/figures/fig14_shrinkage_model_horse_race.png` | Shrinkage model comparison figure |
| `paper/figures/fig15_llm_vs_optimized_shrinkage_scatter.png` | Company-level LLM vs optimized shrinkage APE |
| `paper/figures/fig16_llm_assumption_replication.png` | LLM assumption replication figure |
| `paper/figures/fig17_reasoning_quality_win_rate.png` | Reasoning quality and win-rate figure |

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run commands from the `dcf_project/` directory.

Build the traditional DCF panel:

```bash
python src/dcf_engine.py
```

Generate LLM-assisted DCF assumptions:

```bash
python src/llm_engine.py
```

Run the paired benchmark:

```bash
python src/benchmark.py
```

Run assumption diagnostics, shrinkage tests, and reasoning audit:

```bash
python src/assumption_analysis.py
```

Run Monte Carlo uncertainty analysis:

```bash
python src/monte_carlo.py
```

Execute the research notebook and regenerate paper figures:

```bash
jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --inplace
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

## Configuration

The LLM engine uses Gemini through the `google-genai` client. The WRDS pipeline can read the WRDS username from the environment, while the WRDS package handles password storage or interactive login. The project reads environment variables from `.env` if present.

Example `.env`:

```text
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
WRDS_USERNAME=your_wrds_username
```

Do not commit API keys or credentials.

## Data Availability and Licensing

The raw data used by this project comes from licensed financial databases and is not included in the public repository.

Expected raw inputs:

```text
data/raw/compustat_annual_fundamentals.parquet
data/raw/crsp_monthly_returns.parquet
data/raw/fama_french_3factor_monthly.parquet
data/raw/firm_ratios.parquet
data/raw/sp500_universe.parquet
```

Because Compustat, CRSP, WRDS, and related datasets are license-restricted, users must obtain their own access and place compatible files in `data/raw/`.

Processed outputs and figures may also depend on licensed source data. If sharing publicly, verify that derived data files comply with the relevant data licenses.

## Paper Figures

The executed notebook writes paper-ready figures to:

```text
paper/figures/
```

Current figure set:

| Figure | Description |
|---|---|
| `fig0_fyear_distribution.png` | LLM sample fiscal-year distribution |
| `fig0_sector_counts.png` | LLM sample sector distribution |
| `fig1_mean_reversion.png` | Trailing vs realized growth |
| `fig2_mean_reversion_error_histogram.png` | Mean-reversion forecast error |
| `fig3_model_comparison_bars.png` | Naive, LLM, Sector error comparison |
| `fig4_naive_llm_ape_boxplot.png` | Naive vs LLM APE distribution |
| `fig5_naive_vs_llm_scatter.png` | Company-level Naive vs LLM APE |
| `fig6_growth_assumption_kde.png` | Growth assumption distribution |
| `fig7_margin_assumption_kde.png` | Margin assumption distribution |
| `fig8_growth_shift_vs_improvement.png` | Growth shift vs APE improvement |
| `fig9_sector_mdape_comparison.png` | Sector-level MdAPE comparison |
| `fig10_sector_growth_gap_improvement.png` | Sector growth gap and improvement |
| `fig11_crisis_distortion.png` | Crisis-window distortion |
| `fig12_monte_carlo_intervals.png` | Monte Carlo p10-p90 valuation intervals |
| `fig13_monte_carlo_std_scatter.png` | Monte Carlo dispersion |
| `fig14_shrinkage_model_horse_race.png` | LLM vs shrinkage model horse race |
| `fig15_llm_vs_optimized_shrinkage_scatter.png` | LLM vs optimized shrinkage company-level APE |
| `fig16_llm_assumption_replication.png` | Replication of LLM assumptions by numeric priors |
| `fig17_reasoning_quality_win_rate.png` | Reasoning quality category and LLM win rate |

## Dashboard

The Streamlit dashboard includes:

- model comparison;
- sector analysis;
- company explorer;
- assumption analysis;
- shrinkage audit.

Run it with:

```bash
streamlit run dashboard/app.py
```

## Limitations

- The LLM sample is small relative to the full DCF universe.
- The clean paired benchmark has 123 company-years.
- The shrinkage benchmark has 107 company-years because 16 observations lack usable sector priors.
- Most LLM observations are concentrated in fiscal year 2023.
- The reasoning quality audit is rule-based and should be manually reviewed before making strong claims about semantic reasoning.
- Market price is used as the realized benchmark, which is standard for this project but not equivalent to fundamental value.
