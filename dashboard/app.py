"""
dashboard/app.py
================
Streamlit dashboard for the AI-Augmented DCF Valuation project.

Run:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Augmented DCF Valuation",
    page_icon="📊",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED    = PROJECT_ROOT / "data" / "processed"
RAW          = PROJECT_ROOT / "data" / "raw"
ENV_FILE     = PROJECT_ROOT / ".env"

MAX_ABS_INTRINSIC = 5_000
MIN_MARKET_PRICE  = 1.0
MIN_LLM_GROWTH    = -0.30


def load_env_value(key: str, default: str) -> str:
    """Read a single KEY=VALUE from .env without adding a dashboard dependency."""
    if key in os.environ:
        return os.environ[key]
    if not ENV_FILE.exists():
        return default
    for raw_line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        env_key, env_value = line.split("=", 1)
        if env_key.strip() == key:
            return env_value.strip().strip('"').strip("'")
    return default


LLM_MODEL_NAME = load_env_value("GEMINI_MODEL", "gemini-2.5-flash")


def prepare_fundamental_fallback() -> pd.DataFrame:
    path = RAW / "compustat_annual_fundamentals.parquet"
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


def ensure_fund_columns(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "fund_revenue",
        "fund_shares_outstanding",
        "fund_dna_to_revenue",
        "fund_capex_to_revenue",
        "fund_delta_wcap_to_revenue",
    ]
    if all(column in df.columns for column in required):
        return df
    existing_fund_cols = [column for column in required if column in df.columns]
    return df.drop(columns=existing_fund_cols, errors="ignore").merge(
        prepare_fundamental_fallback(),
        on=["permno", "fyear"],
        how="left",
    )

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    llm    = pd.read_parquet(PROCESSED / "llm_dcf_results.parquet")
    llm    = ensure_fund_columns(llm)
    ratios = pd.read_parquet(RAW / "firm_ratios.parquet",
                             columns=["permno", "ffi48", "ffi48_desc"])
    ratios = ratios.drop_duplicates("permno")
    df = llm.merge(ratios, on="permno", how="left")
    detail_path = PROCESSED / "benchmark_detail.csv"
    if detail_path.exists():
        detail = pd.read_csv(
            detail_path,
            usecols=lambda column: column in {
                "ticker",
                "fyear",
                "sector_intrinsic_value_per_share",
                "sector_ape",
            },
        )
        df = df.merge(detail, on=["ticker", "fyear"], how="left")

    # filters
    mask = (
        (df["market_price"]                    >= MIN_MARKET_PRICE)
        & (df["intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (df["llm_intrinsic_value_per_share"].abs() <= MAX_ABS_INTRINSIC)
        & (df["llm_revenue_growth"]             >= MIN_LLM_GROWTH)
        & df["market_price"].notna()
        & df["intrinsic_value_per_share"].notna()
        & df["llm_intrinsic_value_per_share"].notna()
    )
    df = df[mask].copy()

    df["naive_ape"] = ((df["intrinsic_value_per_share"] - df["market_price"]).abs()
                       / df["market_price"])
    df["llm_ape"]   = ((df["llm_intrinsic_value_per_share"] - df["market_price"]).abs()
                       / df["market_price"])
    df["llm_better"]    = df["llm_ape"] < df["naive_ape"]
    if "sector_ape" in df.columns:
        df["sector_better"] = df["sector_ape"] < df["naive_ape"]
    df["naive_gap_pct"] = (df["intrinsic_value_per_share"] - df["market_price"]) / df["market_price"] * 100
    df["llm_gap_pct"]   = (df["llm_intrinsic_value_per_share"] - df["market_price"]) / df["market_price"] * 100
    return df


@st.cache_data
def load_monte_carlo() -> pd.DataFrame:
    path = PROCESSED / "monte_carlo_results.parquet"
    if not path.exists():
        return pd.DataFrame()
    mc = pd.read_parquet(path)
    ratios = pd.read_parquet(RAW / "firm_ratios.parquet",
                             columns=["permno", "ffi48_desc"])
    ratios = ratios.drop_duplicates("permno")
    return mc.merge(ratios, on="permno", how="left")


@st.cache_data
def load_shrinkage_outputs() -> dict[str, pd.DataFrame]:
    files = {
        "sample_audit": PROCESSED / "shrinkage_sample_audit.csv",
        "summary": PROCESSED / "shrinkage_benchmark_summary.csv",
        "tests": PROCESSED / "shrinkage_benchmark_tests.csv",
        "replication": PROCESSED / "llm_shrinkage_replication.csv",
        "residual": PROCESSED / "llm_residual_value_test.csv",
        "reasoning": PROCESSED / "reasoning_quality_audit.csv",
    }
    outputs: dict[str, pd.DataFrame] = {}
    for name, path in files.items():
        outputs[name] = pd.read_csv(path) if path.exists() else pd.DataFrame()
    return outputs


df = load_data()
mc_df = load_monte_carlo()
shrinkage_outputs = load_shrinkage_outputs()

# ---------------------------------------------------------------------------
# Sidebar — filters
# ---------------------------------------------------------------------------
st.sidebar.title("🔍 Filters")

sectors_available = sorted(df["ffi48_desc"].dropna().unique().tolist())
selected_sectors  = st.sidebar.multiselect(
    "Sector (Fama-French 48)",
    options=sectors_available,
    default=sectors_available,
)

filtered = df[df["ffi48_desc"].isin(selected_sectors)] if selected_sectors else df
mc_filtered = mc_df[mc_df["ffi48_desc"].isin(selected_sectors)] if selected_sectors and not mc_df.empty else mc_df

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 AI-Augmented DCF Valuation")
st.markdown(
    "**Independent Research Project**  \n"
    f"Comparing Naive DCF, LLM-Assisted DCF ({LLM_MODEL_NAME}), "
    "and sector benchmarks on the paired company-years with LLM coverage."
)
st.divider()

# ---------------------------------------------------------------------------
# KPI Row
# ---------------------------------------------------------------------------
n = len(filtered)
naive_mdape = filtered["naive_ape"].median() * 100
llm_mdape   = filtered["llm_ape"].median()   * 100
improvement = (naive_mdape - llm_mdape) / naive_mdape * 100
hit_rate    = filtered["llm_better"].mean() * 100

_, w_p = stats.wilcoxon(filtered["naive_ape"], filtered["llm_ape"])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Companies", f"{n}")
c2.metric("Naive MdAPE", f"{naive_mdape:.1f}%")
c3.metric("LLM MdAPE",   f"{llm_mdape:.1f}%", delta=f"−{improvement:.1f}% vs Naive", delta_color="normal")
c4.metric("LLM Win Rate", f"{hit_rate:.1f}%")
c5.metric("p-value (Wilcoxon)", f"{w_p:.2e}", help="H₀: models have equal accuracy")
st.caption(
    "Benchmark sample is apples-to-apples: traditional DCF observations are restricted "
    "to the same company-year keys covered by the LLM engine."
)

st.divider()

# ---------------------------------------------------------------------------
# Tab layout
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Model Comparison",
    "🏭 Sector Analysis",
    "🔍 Company Explorer",
    "⚙️ Assumption Analysis",
    "Shrinkage Audit",
])

# ============================================================
# TAB 1 — Model Comparison
# ============================================================
with tab1:
    st.subheader("Naive DCF vs LLM DCF — Absolute Percentage Error")

    col_l, col_r = st.columns(2)

    # ---- Box plot: APE distribution ----
    with col_l:
        model_series = [
            (filtered["naive_ape"] * 100, "Naive DCF"),
            (filtered["llm_ape"] * 100, "LLM DCF"),
        ]
        if "sector_ape" in filtered.columns and filtered["sector_ape"].notna().any():
            model_series.append((filtered["sector_ape"] * 100, "Sector-Mean DCF"))
        ape_plot = pd.DataFrame({
            "APE (%)": pd.concat([series for series, _ in model_series]),
            "Model": [label for series, label in model_series for _ in range(len(series))],
        })
        fig_box = px.box(
            ape_plot[ape_plot["APE (%)"] < 500],   # cap extreme outliers for display
            x="Model", y="APE (%)",
            color="Model",
            color_discrete_map={
                "Naive DCF": "#636EFA",
                "LLM DCF": "#EF553B",
                "Sector-Mean DCF": "#00A676",
            },
            title="APE Distribution (capped at 500% for display)",
            points="outliers",
        )
        fig_box.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_box, use_container_width=True)

    # ---- Scatter: predicted vs market price ----
    with col_r:
        value_vars = ["intrinsic_value_per_share", "llm_intrinsic_value_per_share"]
        model_labels = {
            "intrinsic_value_per_share":     "Naive DCF",
            "llm_intrinsic_value_per_share": "LLM DCF",
        }
        if "sector_intrinsic_value_per_share" in filtered.columns and filtered["sector_intrinsic_value_per_share"].notna().any():
            value_vars.append("sector_intrinsic_value_per_share")
            model_labels["sector_intrinsic_value_per_share"] = "Sector-Mean DCF"
        scatter_df = pd.melt(
            filtered[["ticker", "market_price", *value_vars]],
            id_vars=["ticker", "market_price"],
            value_vars=value_vars,
            var_name="Model", value_name="Predicted",
        )
        scatter_df["Model"] = scatter_df["Model"].map(model_labels)
        scatter_df = scatter_df[
            (scatter_df["market_price"] < 300) &
            (scatter_df["Predicted"].abs() < 600)
        ]
        fig_sc = px.scatter(
            scatter_df, x="market_price", y="Predicted",
            color="Model",
            color_discrete_map={
                "Naive DCF": "#636EFA",
                "LLM DCF": "#EF553B",
                "Sector-Mean DCF": "#00A676",
            },
            hover_name="ticker",
            opacity=0.65,
            title="Predicted vs Market Price ($/share, capped for display)",
            labels={"market_price": "Market Price ($)", "Predicted": "Model Price ($)"},
        )
        # 45-degree line
        max_val = scatter_df[["market_price","Predicted"]].max().max()
        fig_sc.add_trace(go.Scatter(
            x=[0, max_val], y=[0, max_val],
            mode="lines",
            line=dict(color="gray", dash="dash", width=1),
            name="Perfect Prediction",
        ))
        fig_sc.update_layout(height=380)
        st.plotly_chart(fig_sc, use_container_width=True)

    # ---- Summary table ----
    st.subheader("Summary Statistics")
    summary_rows = []
    for label, ape_col, pred_col in [
        ("Naive DCF (Model A)", "naive_ape", "intrinsic_value_per_share"),
        ("LLM DCF (Model B)",   "llm_ape",  "llm_intrinsic_value_per_share"),
        ("Sector-Mean DCF (Model C)", "sector_ape", "sector_intrinsic_value_per_share"),
    ]:
        if ape_col not in filtered.columns or pred_col not in filtered.columns:
            continue
        valid = filtered[[pred_col, "market_price", ape_col]].dropna()
        summary_rows.append({
            "Model":          label,
            "N":              len(valid),
            "MdAPE (%)":      f"{valid[ape_col].median()*100:.2f}",
            "MAPE (%)":       f"{valid[ape_col].mean()*100:.2f}",
            "MAE ($/share)":  f"{(valid[pred_col] - valid['market_price']).abs().mean():.2f}",
        })
    st.dataframe(pd.DataFrame(summary_rows).set_index("Model"), use_container_width=True)

    # ---- Statistical test results ----
    st.subheader("Statistical Tests  (H₀: Naive = model accuracy)")
    w_stat, w_p   = stats.wilcoxon(filtered["naive_ape"], filtered["llm_ape"])
    t_stat, t_p   = stats.ttest_rel(filtered["naive_ape"], filtered["llm_ape"])
    lt_stat, lt_p = stats.ttest_rel(np.log1p(filtered["naive_ape"]),
                                     np.log1p(filtered["llm_ape"]))
    test_rows = [
        {"Test": "Wilcoxon signed-rank (non-parametric)",
         "Statistic": f"{w_stat:.2f}", "p-value": f"{w_p:.2e}",
         "Significant (p<0.05)": "✅ Yes" if w_p < 0.05 else "❌ No"},
        {"Test": "Paired t-test (raw APE)",
         "Statistic": f"{t_stat:.4f}", "p-value": f"{t_p:.2e}",
         "Significant (p<0.05)": "✅ Yes" if t_p < 0.05 else "❌ No"},
        {"Test": "Paired t-test (log-APE)",
         "Statistic": f"{lt_stat:.4f}", "p-value": f"{lt_p:.2e}",
         "Significant (p<0.05)": "✅ Yes" if lt_p < 0.05 else "❌ No"},
    ]
    if "sector_ape" in filtered.columns and filtered["sector_ape"].notna().any():
        paired_sector = filtered[["naive_ape", "sector_ape"]].dropna()
        sw_stat, sw_p = stats.wilcoxon(paired_sector["naive_ape"], paired_sector["sector_ape"])
        st_stat, st_p = stats.ttest_rel(paired_sector["naive_ape"], paired_sector["sector_ape"])
        test_rows.extend([
            {"Test": "Sector Wilcoxon signed-rank",
             "Statistic": f"{sw_stat:.2f}", "p-value": f"{sw_p:.2e}",
             "Significant (p<0.05)": "✅ Yes" if sw_p < 0.05 else "❌ No"},
            {"Test": "Sector paired t-test",
             "Statistic": f"{st_stat:.4f}", "p-value": f"{st_p:.2e}",
             "Significant (p<0.05)": "✅ Yes" if st_p < 0.05 else "❌ No"},
        ])
    test_df = pd.DataFrame(test_rows)
    st.dataframe(test_df.set_index("Test"), use_container_width=True)

# ============================================================
# TAB 2 — Sector Analysis
# ============================================================
with tab2:
    st.subheader("Sector-Level Performance")

    sector_g = (filtered.groupby("ffi48_desc")
                .apply(lambda g: pd.Series({
                    "N":                  len(g),
                    "Naive MdAPE (%)":    round(g["naive_ape"].median()*100, 1),
                    "LLM MdAPE (%)":      round(g["llm_ape"].median()*100, 1),
                    "LLM Win Rate (%)":   round(g["llm_better"].mean()*100, 1),
                    "LLM Improvement (%)": round(
                        (g["naive_ape"].median() - g["llm_ape"].median())
                        / g["naive_ape"].median() * 100, 1),
                    "Naive Growth (%)":   round(g["revenue_growth_3y"].median()*100, 1),
                    "LLM Growth (%)":     round(g["llm_revenue_growth"].median()*100, 1),
                }), include_groups=False)
                .query("N >= 2")
                .sort_values("LLM Improvement (%)", ascending=False)
                .reset_index())

    col_l, col_r = st.columns(2)

    with col_l:
        fig_bar = px.bar(
            sector_g.sort_values("LLM Improvement (%)"),
            x="LLM Improvement (%)", y="ffi48_desc",
            orientation="h",
            color="LLM Improvement (%)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            title="LLM Improvement Over Naive by Sector (%)",
            labels={"ffi48_desc": "Sector"},
            text="LLM Improvement (%)",
        )
        fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_bar.update_layout(height=450, coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_r:
        fig_sc2 = px.scatter(
            sector_g,
            x="Naive MdAPE (%)", y="LLM MdAPE (%)",
            size="N", color="LLM Improvement (%)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0,
            hover_name="ffi48_desc",
            text="ffi48_desc",
            title="Naive vs LLM MdAPE by Sector (bubble = N)",
        )
        max_val = max(sector_g["Naive MdAPE (%)"].max(),
                      sector_g["LLM MdAPE (%)"].max()) * 1.05
        fig_sc2.add_trace(go.Scatter(
            x=[0, max_val], y=[0, max_val],
            mode="lines",
            line=dict(color="gray", dash="dash", width=1),
            name="Equal Performance",
            showlegend=True,
        ))
        fig_sc2.update_traces(textposition="top center", selector=dict(mode="markers+text"))
        fig_sc2.update_layout(height=450)
        st.plotly_chart(fig_sc2, use_container_width=True)

    st.subheader("Sector Detail Table")
    st.dataframe(
        sector_g.set_index("ffi48_desc").style.background_gradient(
            subset=["LLM Improvement (%)"], cmap="RdYlGn", vmin=-50, vmax=70
        ),
        use_container_width=True,
    )

    st.subheader("Monte Carlo by Sector")
    if mc_filtered.empty:
        st.info("Monte Carlo results are not available yet. Run src/monte_carlo.py to populate this view.")
    else:
        mc_sector = (
            mc_filtered.groupby("ffi48_desc")
            .apply(lambda g: pd.Series({
                "N": len(g),
                "Naive Median P(Undervalued)": g["naive_p_undervalued"].median(),
                "LLM Median P(Undervalued)": g["llm_p_undervalued"].median(),
                "Median Shift": g["p_undervalued_shift_llm_vs_naive"].median(),
                "Naive Median Simulation Std": g["naive_simulation_std"].median(),
                "LLM Median Simulation Std": g["llm_simulation_std"].median(),
            }), include_groups=False)
            .query("N >= 2")
            .reset_index()
            .sort_values("Median Shift", ascending=False)
        )

        mc_col_l, mc_col_r = st.columns(2)
        with mc_col_l:
            fig_mc_shift = px.bar(
                mc_sector.sort_values("Median Shift"),
                x="Median Shift",
                y="ffi48_desc",
                orientation="h",
                color="Median Shift",
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                title="LLM Shift in P(Undervalued) vs Naive",
                labels={"ffi48_desc": "Sector", "Median Shift": "Median probability shift"},
                text="Median Shift",
            )
            fig_mc_shift.update_traces(texttemplate="%{text:.1%}", textposition="outside")
            fig_mc_shift.update_layout(height=420, coloraxis_showscale=False)
            st.plotly_chart(fig_mc_shift, use_container_width=True)

        with mc_col_r:
            mc_std_plot = mc_sector.melt(
                id_vars=["ffi48_desc", "N"],
                value_vars=["Naive Median Simulation Std", "LLM Median Simulation Std"],
                var_name="Model",
                value_name="Median Simulation Std",
            )
            fig_mc_std = px.bar(
                mc_std_plot,
                x="Median Simulation Std",
                y="ffi48_desc",
                color="Model",
                barmode="group",
                orientation="h",
                title="Simulation Dispersion by Sector",
                labels={"ffi48_desc": "Sector"},
                color_discrete_map={
                    "Naive Median Simulation Std": "#636EFA",
                    "LLM Median Simulation Std": "#EF553B",
                },
            )
            fig_mc_std.update_layout(height=420)
            st.plotly_chart(fig_mc_std, use_container_width=True)

        st.dataframe(
            mc_sector.set_index("ffi48_desc").style.format({
                "Naive Median P(Undervalued)": "{:.1%}",
                "LLM Median P(Undervalued)": "{:.1%}",
                "Median Shift": "{:+.1%}",
                "Naive Median Simulation Std": "{:.2f}",
                "LLM Median Simulation Std": "{:.2f}",
            }),
            use_container_width=True,
        )

# ============================================================
# TAB 3 — Company Explorer
# ============================================================
with tab3:
    st.subheader("Individual Company Deep Dive")

    ticker_options = sorted(filtered["ticker"].unique().tolist())
    selected_ticker = st.selectbox("Select a company", ticker_options, index=0)

    row = filtered[filtered["ticker"] == selected_ticker].iloc[0]

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Market Price",   f"${row['market_price']:.2f}")
    col2.metric("Naive Intrinsic", f"${row['intrinsic_value_per_share']:.2f}",
                delta=f"{row['naive_gap_pct']:.1f}% vs market")
    col3.metric("LLM Intrinsic",   f"${row['llm_intrinsic_value_per_share']:.2f}",
                delta=f"{row['llm_gap_pct']:.1f}% vs market")
    if "sector_intrinsic_value_per_share" in filtered.columns and pd.notna(row.get("sector_intrinsic_value_per_share")):
        col4.metric("Sector Intrinsic", f"${row['sector_intrinsic_value_per_share']:.2f}")
    else:
        col4.metric("Sector Intrinsic", "N/A")
    col5.metric("Sector", str(row.get("ffi48_desc", "N/A")))

    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Model Assumptions Comparison")
        assump_df = pd.DataFrame({
            "Assumption": ["Revenue Growth", "EBIT Margin", "WACC", "Beta"],
            "Naive / Model": [
                f"{row['revenue_growth_3y']*100:.1f}%",
                f"{row['ebit_margin']*100:.1f}%",
                f"{row['wacc']*100:.2f}%",
                f"{row['beta']:.2f}",
            ],
            "LLM": [
                f"{row['llm_revenue_growth']*100:.1f}%",
                f"{row['llm_ebit_margin']*100:.1f}%",
                f"{(row['wacc'] + row['llm_wacc_adjustment'])*100:.2f}% (adj {row['llm_wacc_adjustment']*100:+.2f}%)",
                "—",
            ],
        })
        st.dataframe(assump_df.set_index("Assumption"), use_container_width=True)

        # Waterfall: value components
        naive_v  = row["intrinsic_value_per_share"]
        llm_v    = row["llm_intrinsic_value_per_share"]
        market_v = row["market_price"]

        bar_labels = ["Naive DCF", "LLM DCF", "Market Price"]
        bar_values = [naive_v, llm_v, market_v]
        bar_colors = ["#636EFA", "#EF553B", "#2CA02C"]
        if "sector_intrinsic_value_per_share" in filtered.columns and pd.notna(row.get("sector_intrinsic_value_per_share")):
            bar_labels.insert(2, "Sector-Mean DCF")
            bar_values.insert(2, row["sector_intrinsic_value_per_share"])
            bar_colors.insert(2, "#00A676")

        fig_wf = go.Figure(go.Bar(
            x=bar_labels,
            y=bar_values,
            marker_color=bar_colors,
            text=[f"${value:.2f}" for value in bar_values],
            textposition="outside",
        ))
        fig_wf.update_layout(
            title=f"{selected_ticker} — Valuation Comparison",
            yaxis_title="$/share", height=320,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_r:
        def reasoning_text(column: str) -> str:
            value = row.get(column, "N/A")
            return "N/A" if pd.isna(value) else str(value)

        st.markdown("#### LLM Analyst Reasoning")
        st.markdown("**📈 Growth Assumption**")
        st.info(reasoning_text("llm_reasoning_growth"))
        st.markdown("**📉 Margin Assumption**")
        st.info(reasoning_text("llm_reasoning_margin"))
        st.markdown("**⚠️ Key Risks**")
        st.warning(reasoning_text("llm_reasoning_risks"))

    st.subheader("All Companies — Full Table")
    display_cols = ["ticker", "ffi48_desc", "fyear", "market_price",
                    "intrinsic_value_per_share", "naive_ape",
                    "llm_intrinsic_value_per_share", "llm_ape",
                    "sector_intrinsic_value_per_share", "sector_ape",
                    "llm_better"]
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(
        filtered[display_cols]
        .rename(columns={
            "ffi48_desc":                   "Sector",
            "market_price":                 "Market ($)",
            "intrinsic_value_per_share":    "Naive ($)",
            "naive_ape":                    "Naive APE",
            "llm_intrinsic_value_per_share":"LLM ($)",
            "llm_ape":                      "LLM APE",
            "sector_intrinsic_value_per_share": "Sector ($)",
            "sector_ape":                    "Sector APE",
            "llm_better":                   "LLM Wins",
        })
        .sort_values("LLM APE")
        .style.format({
            "Market ($)": "${:.2f}",
            "Naive ($)":  "${:.2f}",
            "LLM ($)":    "${:.2f}",
            "Sector ($)": "${:.2f}",
            "Naive APE":  "{:.1%}",
            "LLM APE":    "{:.1%}",
            "Sector APE": "{:.1%}",
        })
        .background_gradient(subset=["LLM APE"], cmap="RdYlGn_r"),
        use_container_width=True,
        height=400,
    )

# ============================================================
# TAB 4 — Assumption Analysis
# ============================================================
with tab4:
    st.subheader("LLM vs Naive Assumption Distributions")

    col_l, col_r = st.columns(2)

    with col_l:
        growth_df = pd.DataFrame({
            "Growth (%)": pd.concat([
                filtered["revenue_growth_3y"] * 100,
                filtered["llm_revenue_growth"] * 100,
            ]),
            "Source": (["Naive (Trailing 3Y CAGR)"] * len(filtered)
                       + ["LLM Estimate"] * len(filtered)),
        })
        fig_g = px.histogram(
            growth_df, x="Growth (%)", color="Source",
            barmode="overlay", opacity=0.65, nbins=40,
            title="Revenue Growth Assumption Distribution",
            color_discrete_map={
                "Naive (Trailing 3Y CAGR)": "#636EFA",
                "LLM Estimate": "#EF553B",
            },
        )
        fig_g.update_layout(height=350)
        st.plotly_chart(fig_g, use_container_width=True)

    with col_r:
        margin_df = pd.DataFrame({
            "Margin (%)": pd.concat([
                filtered["ebit_margin"] * 100,
                filtered["llm_ebit_margin"] * 100,
            ]),
            "Source": (["Naive (Historical)"] * len(filtered)
                       + ["LLM Estimate"] * len(filtered)),
        })
        fig_m = px.histogram(
            margin_df, x="Margin (%)", color="Source",
            barmode="overlay", opacity=0.65, nbins=40,
            title="EBIT Margin Assumption Distribution",
            color_discrete_map={
                "Naive (Historical)": "#636EFA",
                "LLM Estimate": "#EF553B",
            },
        )
        fig_m.update_layout(height=350)
        st.plotly_chart(fig_m, use_container_width=True)

    st.subheader("Growth Mean Reversion — LLM Systematically Corrects Naive")
    fig_mr = px.scatter(
        filtered,
        x="revenue_growth_3y", y="llm_revenue_growth",
        color="ffi48_desc",
        hover_name="ticker",
        labels={
            "revenue_growth_3y":  "Naive Growth (Trailing 3Y CAGR)",
            "llm_revenue_growth": "LLM Growth Estimate",
            "ffi48_desc":         "Sector",
        },
        title="Mean Reversion: LLM adjusts extreme naive growth rates toward sector norms",
        opacity=0.75,
    )
    max_g = max(filtered["revenue_growth_3y"].abs().max(),
                filtered["llm_revenue_growth"].abs().max())
    fig_mr.add_trace(go.Scatter(
        x=[-max_g, max_g], y=[-max_g, max_g],
        mode="lines",
        line=dict(color="gray", dash="dash", width=1),
        name="No Adjustment",
    ))
    fig_mr.update_layout(height=420)
    st.plotly_chart(fig_mr, use_container_width=True)

    st.caption(
        "Points below the diagonal → LLM lowered the growth assumption. "
        "LLM median growth: **6.0%** vs Naive median: **9.2%**, consistent with "
        "a mean-reversion prior toward long-run GDP growth rates."
    )

# ============================================================
# TAB 5 - Shrinkage Audit
# ============================================================
with tab5:
    st.subheader("LLM vs Mechanical Shrinkage")

    summary = shrinkage_outputs["summary"]
    tests = shrinkage_outputs["tests"]
    replication = shrinkage_outputs["replication"]
    sample_audit = shrinkage_outputs["sample_audit"]
    reasoning = shrinkage_outputs["reasoning"]

    if summary.empty:
        st.info("Shrinkage outputs are not available yet. Run src/assumption_analysis.py to populate this view.")
    else:
        st.markdown(
            "This section tests whether the LLM beats transparent shrinkage rules that blend "
            "company trailing assumptions with sector medians."
        )

        if not sample_audit.empty:
            st.markdown("#### Sample Audit")
            st.dataframe(sample_audit.set_index("stage"), use_container_width=True)

        st.markdown("#### Horse Race Summary")
        st.dataframe(summary.set_index("Model"), use_container_width=True)

        plot_summary = summary.copy()
        if "MdAPE (%)" in plot_summary.columns:
            fig_shrink = px.bar(
                plot_summary.sort_values("MdAPE (%)"),
                x="MdAPE (%)",
                y="Model",
                orientation="h",
                color="MdAPE (%)",
                color_continuous_scale="RdYlGn_r",
                title="Model MdAPE: LLM vs Shrinkage Controls",
            )
            fig_shrink.update_layout(height=360, coloraxis_showscale=False)
            st.plotly_chart(fig_shrink, use_container_width=True)

        if not tests.empty:
            st.markdown("#### Paired Tests")
            st.dataframe(tests.set_index("comparison"), use_container_width=True)

        if not replication.empty:
            st.markdown("#### LLM Assumption Replication")
            st.dataframe(replication.set_index("assumption"), use_container_width=True)

        if not reasoning.empty:
            st.markdown("#### Reasoning Quality Audit")
            category = (
                reasoning.groupby("reasoning_quality_category")
                .agg(
                    N=("ticker", "size"),
                    llm_win_rate_vs_optimized=("llm_beats_optimized_shrinkage", "mean"),
                    median_word_count=("reasoning_word_count", "median"),
                    median_numeric_echo_count=("numeric_echo_count", "median"),
                )
                .reset_index()
                .sort_values("llm_win_rate_vs_optimized", ascending=False)
            )
            st.dataframe(
                category.style.format({"llm_win_rate_vs_optimized": "{:.1%}"}),
                use_container_width=True,
            )

            fig_reasoning = px.bar(
                category,
                x="llm_win_rate_vs_optimized",
                y="reasoning_quality_category",
                orientation="h",
                text="N",
                title="LLM Win Rate vs Optimized Shrinkage by Reasoning Category",
                labels={
                    "llm_win_rate_vs_optimized": "LLM win rate",
                    "reasoning_quality_category": "Reasoning category",
                },
            )
            fig_reasoning.update_traces(texttemplate="n=%{text}", textposition="outside")
            fig_reasoning.update_layout(height=320, xaxis_tickformat=".0%")
            st.plotly_chart(fig_reasoning, use_container_width=True)
