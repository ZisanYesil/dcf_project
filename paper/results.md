# AI Augmented DCF Valuation

## Abstract

This paper studies whether large language model generated DCF assumptions improve equity valuation accuracy relative to transparent rule based alternatives. The project starts from a conventional discounted cash flow engine that values 620 public companies over a historical panel of 4,959 unique company year observations. The LLM engine is available for 129 company year observations, of which 98 belong to fiscal year 2023. Because the LLM coverage is much smaller than the full DCF panel, the benchmark is deliberately reconstructed as a paired comparison. The traditional DCF sample is restricted to the exact same 129 company year keys covered by the LLM engine, and the final clean benchmark contains 123 paired observations after common quality filters.

On this paired sample, the naive DCF has a median absolute percentage error of 204.06 percent and a mean absolute percentage error of 534.79 percent. The LLM DCF has a lower median absolute percentage error of 118.17 percent and a lower mean absolute percentage error of 311.53 percent. The LLM model beats the naive DCF in 68.3 percent of paired observations. A sector mean DCF benchmark is available for 107 observations and performs worse than the naive DCF, with a median absolute percentage error of 285.94 percent.

The main contribution of the revised analysis is that it does not stop at the statement that the LLM model beats the naive DCF. It asks whether the LLM is doing anything more than a simple shrinkage rule that pulls company assumptions toward sector medians. Two transparent shrinkage benchmarks are therefore added. The first uses a fixed 50 percent company and 50 percent sector blend. The second selects company and sector weights by leave one out optimization. On the 107 observation shrinkage sample, the LLM DCF has a median absolute percentage error of 168.60 percent, compared with 225.29 percent for fixed shrinkage and 235.31 percent for leave one out optimized shrinkage. The LLM beats both shrinkage benchmarks in 78.5 percent of observations. The evidence therefore supports a narrower and more defensible conclusion: within the LLM covered sample, the LLM assumptions improve valuation accuracy relative to naive trailing assumptions and also outperform the simple shrinkage baselines implemented in this project. The result remains limited by sample concentration, especially the dominance of fiscal year 2023 observations.

## 1. Introduction

Discounted cash flow valuation is conceptually simple but empirically fragile. A DCF model translates assumptions about future growth, profitability, reinvestment, terminal growth, and discount rates into an intrinsic value estimate. Small changes in those assumptions can move valuation estimates substantially, especially when the terminal value is a large share of enterprise value. This creates a natural opening for judgment. The central question in this project is whether a large language model can provide useful judgment when constructing DCF assumptions from historical financial data and sector context.

The first version of the project compared a full traditional DCF panel with a much smaller LLM panel. That comparison created a sample problem. The DCF engine valued 620 companies and produced 4,959 unique company year observations, while the LLM engine produced only 129 company year observations. In addition, the LLM sample is strongly concentrated in one period: 98 of the 129 LLM observations are fiscal year 2023, while only 31 observations come from fiscal years 2011 through 2022 combined. A statement such as "the LLM beats naive DCF" would therefore be misleading if it implicitly compared a broad historical DCF panel against a narrow LLM subset.

The revised benchmark fixes this issue by forcing an apples to apples comparison. The traditional DCF output is restricted to the exact company year keys covered by the LLM output. The raw LLM output contains 129 company year observations, and the restricted traditional DCF sample also contains 129 company year observations. After the common benchmark filters are applied, the final paired sample contains 123 observations. All headline results in this paper use that paired benchmark unless explicitly stated otherwise.

The second major issue concerns interpretation. If the LLM lowers revenue growth from an unusually high historical compound annual growth rate toward a sector median, the resulting improvement may not reflect deep reasoning. It may reflect a mechanical shrinkage operation. For example, the LLM reasoning for ORCL in fiscal year 2022 states that revenue growth is adjusted from a historical rate of 8.5 percent to 6.0 percent while referring to a sector median of 10.3 percent and a more conservative outlook. That kind of explanation raises an identification problem. Is the LLM adding firm specific information, or is it simply regressing the provided numerical inputs toward a central benchmark?

The revised project therefore adds a shrinkage audit. The audit compares the LLM DCF against two transparent alternatives that use only simple numerical priors. The fixed shrinkage model averages the company historical assumption and the sector median assumption with equal weights. The optimized shrinkage model selects the company and sector weights by leave one out grid search. If the LLM merely implements shrinkage, it should not consistently beat these benchmarks. If it does beat them, the result does not prove understanding, but it does show that the LLM output contains valuation relevant variation beyond the particular shrinkage controls implemented here.

This paper reports the full revised design. It explains the data, sample construction, model definitions, evaluation metrics, assumption diagnostics, shrinkage tests, reasoning audit, Monte Carlo uncertainty analysis, and limitations. All numerical claims are taken from the project outputs in `data/processed` and the figures in `paper/figures`.

## 2. Research Question

The project asks three connected questions.

First, does an LLM adjusted DCF model produce lower valuation errors than a naive DCF model that projects historical free cash flow using trailing three year revenue growth?

Second, are any improvements explained by well known mean reversion in historical growth rates? If trailing growth is a noisy predictor of future growth, then simply moderating high historical growth rates may improve valuation accuracy without requiring complex reasoning.

Third, does the LLM do more than transparent shrinkage toward sector medians? This question is crucial because the prompt provides the LLM with company historical metrics and sector context. A model that mostly averages or moderates the provided numbers could look impressive against a naive DCF while still adding little beyond a simple statistical prior.

The project is not framed as a claim that LLM generated valuations are intrinsically correct. It is a controlled benchmark of valuation errors against observed market prices, using a specific set of DCF engines and a specific LLM output sample.

## 3. Data

The project uses four raw data sources stored locally under `data/raw`. These files are not included in the repository because the underlying data are licensed. The raw inputs are Compustat annual fundamentals, CRSP monthly returns, Fama French monthly factor data, and WRDS firm ratios. The processed outputs are stored under `data/processed`.

The traditional DCF engine produces `dcf_results.parquet`. This file contains 4,979 rows, 4,959 unique company year observations, and 620 unique companies. The fiscal year distribution is broad but uneven. The file contains 3 observations for fiscal year 2011, 6 for 2012, 428 for 2013, 449 for 2014, 450 for 2015, 428 for 2016, 430 for 2017, 446 for 2018, 460 for 2019, 472 for 2020, 480 for 2021, 487 for 2022, and 440 for 2023.

The LLM engine produces `llm_dcf_results.parquet`. This file contains 129 rows, 129 unique company year observations, and 129 unique companies. Its fiscal year distribution is much more concentrated. It contains 2 observations for fiscal year 2013, 3 for 2014, 2 for 2015, 3 for 2016, 1 for 2018, 2 for 2019, 2 for 2020, 5 for 2021, 11 for 2022, and 98 for 2023. There are no LLM observations for fiscal years 2011, 2012, or 2017 in the current output.

The paired benchmark is built by matching on `permno` and `fyear`. The sample audit records four stages. The full traditional DCF panel has 4,979 rows, 4,959 company year observations, and 620 companies. The traditional DCF restricted to LLM keys has 129 rows, 129 company year observations, and 129 companies. The raw LLM output also has 129 rows, 129 company year observations, and 129 companies. The final clean paired benchmark has 123 rows, 123 company year observations, and 123 companies.

This restriction is the main sample correction in the project. It means the benchmark no longer compares a broad 620 company DCF panel with a smaller 129 company LLM panel. It compares the models only where both models exist for the same company and fiscal year.

## 4. Valuation Models

### 4.1 Naive DCF

The naive DCF is the baseline traditional valuation engine. It starts from Compustat accounting fundamentals, computes free cash flow, attaches market data and risk inputs, calculates WACC, and projects cash flows for five years.

Free cash flow is computed as EBIT after tax plus depreciation and amortization, less capital expenditure, less the change in working capital. The tax rate is 21 percent. The revenue growth assumption is the trailing three year revenue compound annual growth rate, calculated only when current revenue and revenue three years earlier are positive. The DCF projection clips revenue growth between negative 20 percent and positive 40 percent. The terminal growth rate is fixed at 2.5 percent. A valuation is excluded when WACC is less than or equal to terminal growth or when shares outstanding are not positive.

The cost of equity is calculated from a CAPM style expression using the annual risk free rate and an equity risk premium of 5.5 percent. Betas are estimated from 36 month rolling regressions of stock excess returns on the market factor, with at least 24 monthly observations required. Betas are filled with 1.0 when missing and clipped between negative 1.0 and 3.0. The cost of debt is modeled as 4.0 percent plus 2.0 percent times the debt to assets ratio. WACC combines the cost of equity and after tax cost of debt using market equity value and total debt.

The naive DCF is intentionally simple. It is not meant to be a best possible valuation model. It is a transparent benchmark that tests the consequences of relying directly on trailing historical growth.

### 4.2 LLM DCF

The LLM DCF uses the same general DCF logic but replaces key assumptions with LLM generated values. The LLM produces revenue growth, EBIT margin, terminal growth, and WACC adjustment assumptions. It also produces reasoning text for growth, margin, and risks. The benchmark uses the LLM intrinsic value per share already stored in `llm_dcf_results.parquet`.

The LLM assumptions are evaluated on the same market price target as the naive DCF. The output is filtered using the same core quality rules used in the benchmark: market price must be at least 1 dollar per share, absolute intrinsic value per share must not exceed 5,000 dollars for either the naive or LLM model, and LLM revenue growth must be at least negative 30 percent. These rules are intended to remove penny stock style observations, extreme valuation artifacts, and clear encoding or assumption failures.

### 4.3 Sector Mean DCF

The sector mean DCF is a transparent benchmark that uses sector median assumptions. Sector labels come from the 48 industry classification in the firm ratios file. For each LLM covered observation, the model uses the sector median revenue growth and sector median EBIT margin computed from the available benchmark frame. It then reruns a five year DCF with a 2.5 percent terminal growth rate and no WACC adjustment.

The sector mean DCF is available for 107 observations because some observations do not have usable sector priors. It is not intended to be a strong model. It is a diagnostic benchmark that asks whether simple sector substitution is enough to explain the LLM result.

### 4.4 Fixed Shrinkage DCF

The fixed shrinkage DCF addresses the strongest version of the mechanical reasoning critique. Rather than using the company trailing assumption alone or the sector median alone, it blends the two. The growth assumption is 50 percent company trailing revenue growth and 50 percent sector median revenue growth. The margin assumption is 50 percent company historical EBIT margin and 50 percent sector median EBIT margin. The model then reruns the same five year DCF engine used for the sector and shrinkage analyses.

This model is deliberately simple and transparent. If the LLM is mostly averaging company history and sector medians, fixed shrinkage should be competitive.

### 4.5 Leave One Out Optimized Shrinkage DCF

The leave one out optimized shrinkage DCF is a more flexible shrinkage benchmark. For each target observation, the model removes that observation from the training sample and searches over a grid of convex company and sector weights from 0.0 to 1.0 in steps of 0.05. The selected weights are the pair that minimize median absolute percentage error on the remaining observations. The selected weights are then applied to the held out target observation.

This design prevents the target observation from choosing its own weights. It is still a small sample exercise, but it is more disciplined than fitting the shrinkage rule on the same observation being evaluated.

## 5. Evaluation Design

The primary valuation error metric is absolute percentage error. It is the absolute difference between intrinsic value per share and observed market price, divided by the absolute market price. The benchmark reports median absolute percentage error, mean absolute percentage error, and mean absolute error in dollars per share. Median error is emphasized because DCF outputs can be highly skewed.

The benchmark also reports win rates. A model beats another model when its absolute percentage error is lower for the same company year observation. The LLM beat rate against naive DCF is the fraction of paired observations for which LLM error is lower than naive error.

Paired statistical tests are used because all model comparisons are made on the same company year observations. The benchmark reports Wilcoxon signed rank tests, paired t tests on raw absolute percentage errors, and paired t tests on log transformed absolute percentage errors. The Wilcoxon test is especially useful because valuation errors are skewed and may contain outliers.

The project also includes several diagnostics beyond the headline model comparison. A mean reversion test estimates the relationship between trailing three year revenue growth and realized forward three year revenue growth. A crisis distortion test compares errors when the trailing window includes fiscal years around 2020 with errors outside that window. A regression analysis relates LLM improvement to growth and margin assumption adjustments, WACC, and beta. The shrinkage audit compares LLM valuation accuracy against fixed and optimized shrinkage. A reasoning audit classifies LLM explanation text into categories using rule based flags. Finally, Monte Carlo valuation analysis studies how uncertainty intervals differ between the naive and LLM models.

## 6. Results

### 6.1 Sample Audit

The initial full DCF output and the LLM output are not comparable without restriction. The full DCF panel has 620 companies and 4,959 unique company year observations. The LLM panel has 129 companies and 129 company year observations. The final benchmark therefore restricts the DCF panel to the LLM keys and then applies common filters. This produces 123 paired observations.

The LLM sample remains concentrated even after the correction. In the raw LLM output, 98 of 129 observations are from fiscal year 2023. The final benchmark contains 94 observations from fiscal year 2023 out of 123. This concentration matters for interpretation. The headline results are best read as evidence from the LLM covered sample, not as a claim about all companies in all years.

The paper figures reflect this sample issue directly. `fig0_fyear_distribution.png` shows the fiscal year imbalance between the full DCF panel and the LLM sample. `fig0_sector_counts.png` shows the sector coverage of the clean benchmark sample.

### 6.2 Overall Benchmark

The main paired benchmark contains 123 observations. The naive DCF has a median absolute percentage error of 204.06 percent, a mean absolute percentage error of 534.79 percent, and a mean absolute error of 464.44 dollars per share. The LLM DCF has a median absolute percentage error of 118.17 percent, a mean absolute percentage error of 311.53 percent, and a mean absolute error of 274.22 dollars per share. The LLM beats the naive DCF in 68.3 percent of paired observations.

The difference is statistically strong in paired tests. The Naive versus LLM Wilcoxon signed rank test uses 123 observations and reports a statistic of 1,401 with a p value smaller than 0.000001. The paired t test on raw absolute percentage errors has a statistic of 5.0462 and a p value of 0.000002. The paired t test on log transformed absolute percentage errors has a statistic of 5.7246 with a p value smaller than 0.000001.

The sector mean DCF benchmark is available for 107 observations. It has a median absolute percentage error of 285.94 percent, a mean absolute percentage error of 651.61 percent, and a mean absolute error of 544.71 dollars per share. It beats the naive DCF in only 38.3 percent of observations. The sector mean benchmark therefore does not explain the LLM improvement.

These results are shown in `fig3_model_comparison_bars.png`, `fig4_naive_llm_ape_boxplot.png`, and `fig5_naive_vs_llm_scatter.png`.

### 6.3 Sector Results

Sector level results are reported only for sectors with at least three observations. The LLM improvement is not uniform across sectors.

The strongest win rates occur in Autos, Utilities, Food, Oil, Household, Drugs, and Chemicals. Autos has 3 observations and the LLM beats naive DCF in 100.0 percent of them. Utilities has 8 observations and an LLM beat rate of 87.5 percent. Food and Oil each have 7 observations, and both have LLM beat rates of 71.4 percent. Household, Drugs, and Chemicals have LLM beat rates of 66.7 percent.

Some sectors show weaker results. Computers has 7 observations and a 57.1 percent LLM beat rate, with median errors almost unchanged at 170.93 percent for naive DCF and 170.60 percent for LLM DCF. Business Services has 19 observations and a 52.6 percent LLM beat rate, but its median error is slightly worse for the LLM at 84.72 percent compared with 81.17 percent for naive DCF. Retail has 6 observations and a 50.0 percent LLM beat rate, but the LLM median error is 420.25 percent compared with 184.03 percent for naive DCF. Chips has 6 observations and the LLM beats naive DCF in only 33.3 percent of observations, with median error increasing from 89.49 percent to 97.71 percent.

The sector evidence suggests that the LLM improvement is not simply a universal uplift. It appears to help most where the naive trailing growth assumption is especially distorted, but it can underperform in sectors where company specific dynamics are not well captured by the generated assumptions.

### 6.4 Assumption Shifts

The LLM changes the distribution of assumptions. In the clean 123 observation benchmark, naive revenue growth has a median of 9.17 percent, a mean of 12.63 percent, and a standard deviation of 17.27 percent. LLM revenue growth has a lower median of 6.00 percent, a lower mean of 5.60 percent, and a lower standard deviation of 8.68 percent.

For EBIT margin, the shift is smaller. The naive historical EBIT margin has a median of 16.58 percent, a mean of 18.08 percent, and a standard deviation of 13.25 percent. The LLM EBIT margin has a median of 15.20 percent, a mean of 18.12 percent, and a standard deviation of 11.53 percent. LLM terminal growth has a median of 2.00 percent and a mean of 2.40 percent. LLM WACC adjustment has a median of 0.00 percent and a mean of 0.32 percent.

These numbers support the idea that the largest systematic LLM change is on revenue growth. The LLM distribution is lower and less dispersed than the trailing historical growth distribution. This is consistent with the mean reversion motivation, but it also makes the shrinkage audit necessary.

The growth and margin distributions are visualized in `fig6_growth_assumption_kde.png` and `fig7_margin_assumption_kde.png`.

### 6.5 Mean Reversion in Revenue Growth

The mean reversion test uses 4,924 company year observations with both trailing three year revenue growth and realized forward three year revenue growth. The correlation between trailing growth and realized forward growth is 0.213. The OLS slope of realized growth on trailing growth is 0.234, with a p value far below conventional significance levels. The model R squared is 0.045. The mean absolute forecast error from using trailing growth is 10.659 percentage points. The implied mean reversion coefficient is 0.766.

The economic interpretation is clear. Trailing growth contains information, but the relationship with future growth is weak. A one percentage point increase in trailing growth is associated with only about 0.234 percentage points of realized forward growth. Most of the trailing growth shock mean reverts. This finding directly explains why a naive DCF based on trailing growth can perform poorly.

The mean reversion result also makes the LLM benchmark more demanding. If the LLM improves performance by lowering high historical growth assumptions, that is a plausible correction. But it is not automatically evidence of sophisticated reasoning, because a simple shrinkage rule could do the same. This is why the shrinkage audit is part of the core design rather than an optional robustness check.

The mean reversion plots are shown in `fig1_mean_reversion.png` and `fig2_mean_reversion_error_histogram.png`.

### 6.6 Crisis Window Analysis

The crisis distortion analysis compares observations whose fiscal years are 2020, 2021, or 2022 with the remaining clean LLM benchmark observations. For naive DCF, the crisis group contains 17 observations and the non crisis group contains 106 observations. The crisis median absolute percentage error is 259.04 percent, compared with 189.45 percent outside the crisis group. The difference is 69.59 percentage points. The Mann Whitney p value is 0.590143.

For LLM DCF, the crisis group again contains 17 observations and the non crisis group contains 106 observations. The crisis median absolute percentage error is 172.75 percent, compared with 112.87 percent outside the crisis group. The difference is 59.88 percentage points. The Mann Whitney p value is 0.668138.

The point estimates are consistent with higher errors in crisis related windows, but the differences are not statistically significant in this sample. The sample size is small, so the result should be read as descriptive rather than decisive.

The crisis comparison appears in `fig11_crisis_distortion.png`.

### 6.7 What Explains LLM Improvement

The project regresses the improvement in absolute percentage error on assumption changes and controls. Improvement is defined as naive absolute percentage error minus LLM absolute percentage error. A positive value means the LLM is more accurate. The regression uses 123 observations and includes the growth assumption gap, the margin assumption gap, WACC, and beta. The model R squared is 0.267 and the adjusted R squared is 0.242.

The growth assumption gap coefficient is negative 9.8568 with a p value of 0.002279. Since the gap is defined as LLM growth minus naive trailing growth, this means that downward growth adjustments are associated with larger LLM improvements. The margin gap coefficient is negative 4.1322 with a p value of 0.355952, so the margin adjustment is not statistically significant in this specification. WACC has a coefficient of negative 155.4628 with a p value of 0.000930. Beta has a coefficient of 1.0717 with a p value of 0.545217.

The high growth segment reinforces the importance of growth moderation. Among observations with naive trailing growth above 15 percent, there are 36 observations. The LLM win rate is 69.44 percent, the naive median absolute percentage error is 217.63 percent, and the LLM median absolute percentage error is 103.18 percent. In the remaining 87 observations, the LLM win rate is 67.82 percent, the naive median absolute percentage error is 204.06 percent, and the LLM median absolute percentage error is 168.60 percent.

The pattern is economically intuitive. The LLM is most helpful when the naive DCF extrapolates high historical growth. This supports the mean reversion story, but again it does not by itself prove that the LLM adds more than shrinkage.

`fig8_growth_shift_vs_improvement.png` and `fig10_sector_growth_gap_improvement.png` visualize these relationships.

### 6.8 Shrinkage Horse Race

The shrinkage audit uses 107 observations. The clean paired benchmark has 123 observations before sector priors are required. Sixteen observations are missing usable sector priors, leaving 107 observations in the final shrinkage sample.

On this 107 observation sample, the naive DCF has a median absolute percentage error of 219.15 percent, a mean absolute percentage error of 587.20 percent, and a mean absolute error of 516.34 dollars per share. The LLM DCF has a median absolute percentage error of 168.60 percent, a mean absolute percentage error of 339.52 percent, and a mean absolute error of 304.05 dollars per share. The sector mean DCF has a median absolute percentage error of 285.94 percent, a mean absolute percentage error of 651.61 percent, and a mean absolute error of 544.71 dollars per share.

The fixed shrinkage DCF has a median absolute percentage error of 225.29 percent, a mean absolute percentage error of 589.27 percent, and a mean absolute error of 505.85 dollars per share. The leave one out optimized shrinkage DCF has a median absolute percentage error of 235.31 percent, a mean absolute percentage error of 587.68 percent, and a mean absolute error of 505.68 dollars per share.

The LLM beats fixed shrinkage in 78.5 percent of observations and beats optimized shrinkage in 78.5 percent of observations. It also beats naive DCF in 65.4 percent of observations on this smaller shrinkage sample. Fixed shrinkage beats naive DCF in 40.2 percent of observations, and optimized shrinkage beats naive DCF in 42.1 percent of observations.

The paired tests confirm that the LLM outperforms the shrinkage controls in this sample. Against fixed shrinkage, the LLM win rate is 78.5 percent, the median difference in absolute percentage error is negative 0.9240 when computed as LLM error minus fixed shrinkage error, and the Wilcoxon p value is smaller than 0.000001. Against leave one out optimized shrinkage, the LLM win rate is again 78.5 percent, the median difference is negative 0.7622, and the Wilcoxon p value is smaller than 0.000001. By contrast, fixed shrinkage does not significantly beat naive DCF. Its Wilcoxon p value against naive DCF is 0.076184. Optimized shrinkage also does not significantly beat naive DCF, with a Wilcoxon p value of 0.142339.

This is one of the most important results in the paper. The LLM result is not explained by the two transparent shrinkage baselines implemented here. The conclusion should still be careful. The result does not prove that the LLM understands firm fundamentals in a human sense. It shows that the generated assumptions contain valuation relevant variation beyond fixed company sector averaging and beyond the leave one out optimized shrinkage rule used in this project.

The shrinkage horse race is shown in `fig14_shrinkage_model_horse_race.png`, and the LLM versus optimized shrinkage comparison appears in `fig15_llm_vs_optimized_shrinkage_scatter.png`.

### 6.9 Can Simple Priors Replicate LLM Assumptions

The project directly tests whether LLM assumptions can be replicated from simple numerical inputs. For LLM revenue growth, the replication model uses company trailing three year revenue growth and sector median revenue growth as predictors. The model uses 107 observations and has an R squared of 0.522. The fitted values have a correlation of 0.722 with the LLM revenue growth assumptions. The median absolute residual is 1.854 percentage points. The coefficient on company trailing revenue growth is 0.175 with a p value of 0.000116. The coefficient on sector median growth is 0.394 with a p value smaller than 0.000001.

For LLM EBIT margin, the replication model uses company historical EBIT margin and sector median EBIT margin. It has an R squared of 0.513. The fitted values have a correlation of 0.716 with the LLM margin assumptions. The median absolute residual is 2.592 percentage points. The coefficient on company historical EBIT margin is 0.525 with a p value smaller than 0.000001. The coefficient on sector median margin is 0.308 with a p value of 0.007210.

These replication results are nuanced. Simple company and sector priors explain about half of the variation in LLM growth and margin assumptions. That is a substantial share. It means the LLM is strongly anchored on the numeric information it receives. At the same time, about half of the variation is not explained by these simple priors, and the valuation horse race shows that the full LLM DCF beats the shrinkage controls. The correct interpretation is therefore not that the LLM is either fully mechanical or fully discretionary. The evidence points to a hybrid pattern: the LLM is heavily anchored on supplied historical and sector numbers, but the residual variation is empirically relevant in this sample.

The replication results are shown in `fig16_llm_assumption_replication.png`.

### 6.10 Residual Value Beyond Optimized Shrinkage

The residual value test asks whether the LLM deviations from optimized shrinkage explain incremental accuracy. The dependent variable is optimized shrinkage absolute percentage error minus LLM absolute percentage error. A positive value means the LLM is more accurate than optimized shrinkage.

The regression uses 107 observations and has an R squared of 0.345 and an adjusted R squared of 0.319. The LLM growth residual versus optimized shrinkage has a coefficient of negative 14.1171 with a p value of 0.000041. The LLM margin residual versus optimized shrinkage has a coefficient of negative 6.4151 with a p value of 0.157689. WACC has a coefficient of negative 218.2829 with a p value of 0.000017. Beta has a coefficient of 4.1576 with a p value of 0.040355.

The growth residual result means that growth deviations from optimized shrinkage are strongly related to the LLM advantage over optimized shrinkage. The negative sign must be interpreted with the variable definitions in mind. The dependent variable increases when the LLM is more accurate. The residual is LLM growth minus optimized shrinkage growth. A negative coefficient means that lower LLM growth relative to optimized shrinkage is associated with greater LLM improvement. This is consistent with the broader finding that disciplined growth moderation is central to the LLM result.

### 6.11 Reasoning Quality Audit

The reasoning quality audit is a first pass automated classification of the LLM explanation text. It uses rule based flags, not manual human grading. It counts references to mechanical terms such as historical growth, sector medians, conservative outlook, moderation, and mean reversion. It also counts generic business language and firm specific references such as product, industry, technology, commodity, regulatory, or company related terms.

The audit classifies 72 observations as firm specific reasoning, 19 as mechanical shrinkage, 15 as generic business language, and 1 as inconsistent or weak reasoning. The LLM beats optimized shrinkage in 81.94 percent of firm specific reasoning observations, 73.33 percent of generic business language observations, and 68.42 percent of mechanical shrinkage observations. The single inconsistent or weak reasoning observation has a 100.0 percent win rate, but that category has only one observation and should not be interpreted.

This audit supports two conclusions. First, not all LLM explanations are equally informative. A meaningful minority of observations are classified as mechanical shrinkage, which confirms the original concern. Second, the LLM still beats optimized shrinkage even among observations classified as mechanical shrinkage, though the win rate is lower than in the firm specific reasoning category. The evidence is consistent with the idea that more firm specific explanations are associated with stronger incremental performance, but the audit is not a substitute for manual qualitative review.

The reasoning quality results are shown in `fig17_reasoning_quality_win_rate.png`.

### 6.12 Monte Carlo Valuation Uncertainty

The Monte Carlo analysis evaluates uncertainty around the DCF estimates. It is available for the 123 company clean benchmark. For the naive model, the market price falls within the simulated p10 to p90 interval in 82.93 percent of observations. The median simulation standard deviation is 546.28 dollars per share. The median p50 absolute percentage error is 176.48 percent, while the point estimate median absolute percentage error is 204.06 percent. The median probability that intrinsic value exceeds market price is 63.46 percent.

For the LLM model, the market price falls within the p10 to p90 interval in 74.80 percent of observations. The median simulation standard deviation is lower at 331.18 dollars per share. The median p50 absolute percentage error is 110.62 percent, and the point estimate median absolute percentage error is 118.17 percent. The median probability that intrinsic value exceeds market price is 59.22 percent.

The Monte Carlo outputs suggest that the LLM model generates less dispersed valuation distributions and lower median simulation error. The lower interval coverage for the LLM should be interpreted carefully. It can reflect tighter uncertainty intervals rather than uniformly worse calibration. The relevant takeaway is that the LLM point and median simulated valuations are less noisy than the naive version in this sample, but calibration remains imperfect.

The Monte Carlo figures are `fig12_monte_carlo_intervals.png` and `fig13_monte_carlo_std_scatter.png`.

## 7. Discussion

The revised project supports a more precise claim than the original benchmark. The LLM DCF is more accurate than the naive DCF on the paired LLM covered sample. The result is statistically strong and economically meaningful in median error terms. The LLM reduces the median absolute percentage error from 204.06 percent to 118.17 percent in the 123 observation clean benchmark. It also reduces mean absolute percentage error and dollar mean absolute error.

However, the reason for the improvement is not simply that the LLM has superior general intelligence. The assumption diagnostics show that trailing revenue growth is a weak predictor of future revenue growth. The OLS slope of realized forward growth on trailing growth is only 0.234, and the mean reversion coefficient is 0.766. Since the naive DCF directly extrapolates trailing growth, it is vulnerable to overvaluation when historical growth is temporarily high. The LLM often lowers growth assumptions, and that growth moderation is strongly associated with improvement.

This is why the shrinkage tests are essential. A model can improve on naive DCF simply by shrinking extreme trailing assumptions. The sector mean DCF, fixed shrinkage DCF, and optimized shrinkage DCF test that explanation directly. In the current outputs, those transparent alternatives do not match the LLM performance. The LLM beats fixed shrinkage and optimized shrinkage in 78.5 percent of observations on the 107 observation shrinkage sample. This does not prove that the LLM is reasoning like an analyst, but it weakens the claim that the result is only mechanical shrinkage.

The replication tests show the other side of the story. Company historical metrics and sector medians explain 52.2 percent of the variation in LLM revenue growth and 51.3 percent of the variation in LLM EBIT margin. This is too large to ignore. The LLM is clearly anchored on the numerical context provided in the prompt. The value added comes from the residual variation and the way the combined assumptions interact inside the DCF engine, not from a complete departure from the supplied data.

The strongest defensible conclusion is therefore conditional. Within the current LLM covered sample, the LLM generated assumptions produce lower valuation errors than naive trailing assumptions and outperform the transparent shrinkage baselines implemented in this project. The evidence also shows that a large part of the LLM assumption formation process can be explained by historical and sector priors. Future work should enlarge the LLM sample across years, add stronger out of sample tests, and manually evaluate reasoning quality.

## 8. Limitations

The first limitation is sample coverage. The LLM output contains 129 company year observations, and the final clean benchmark contains 123. The sample is heavily concentrated in fiscal year 2023. Therefore, the results cannot be presented as a broad historical fact about all public companies from 2011 through 2023. They are evidence from the LLM covered sample.

The second limitation is benchmark target. The models are evaluated against observed market price. Market price is not the same as fundamental value. A model can be closer to market price because it captures consensus expectations, because it embeds market biases, or because the DCF assumptions happen to offset other model errors. The benchmark measures pricing accuracy relative to market prices, not true intrinsic value.

The third limitation is DCF specification. The naive DCF is intentionally simple. It uses trailing revenue growth to project free cash flow and does not include analyst forecasts, detailed segment modeling, explicit reinvestment schedules, or balance sheet normalization beyond the implemented accounting inputs. The LLM DCF is evaluated within this same simplified environment. The results do not imply that the LLM would beat a professional analyst model.

The fourth limitation is sector prior construction. Sector medians are computed from the available benchmark frame. With only 107 observations in the shrinkage sample, some sector medians are based on small groups. This can weaken the sector and shrinkage benchmarks. The leave one out optimized shrinkage model reduces direct overfitting to the target observation, but it remains limited by the small sample.

The fifth limitation is reasoning audit quality. The current reasoning audit is rule based. It can identify mechanical language, generic business language, and firm specific references, but it cannot fully judge whether the explanation is factually correct or analytically deep. A future version should include manual coding, inter rater agreement, and examples of strong and weak reasoning.

The sixth limitation is LLM reproducibility. LLM outputs can depend on prompt wording, model version, temperature, and API behavior. The current paper reports the outputs saved in the project files. It does not claim that every future rerun will produce identical assumptions unless the model, prompt, seed behavior, and output parsing are controlled.

## 9. Conclusion

The revised project fixes the original sample mismatch by restricting the traditional DCF benchmark to the exact LLM covered company year observations. After filtering, the headline comparison is based on 123 paired observations, not a 620 versus 129 comparison. On that corrected sample, the LLM DCF outperforms the naive DCF. The LLM reduces median absolute percentage error from 204.06 percent to 118.17 percent and beats the naive model in 68.3 percent of observations.

The project also addresses the reasoning quality critique by adding shrinkage baselines. The key concern was that the LLM might simply pull historical assumptions toward sector medians. The evidence shows that simple shrinkage explains part of the LLM behavior but not all of the valuation result. On the 107 observation shrinkage sample, the LLM has a median absolute percentage error of 168.60 percent, compared with 225.29 percent for fixed shrinkage and 235.31 percent for leave one out optimized shrinkage. It beats both shrinkage models in 78.5 percent of observations.

The final interpretation is deliberately cautious. The LLM appears useful in this project because it moderates unstable historical growth assumptions and adds residual assumption variation that improves valuation accuracy relative to the tested baselines. The evidence does not prove general analyst level understanding, and it does not remove the need for broader samples and manual reasoning review. It does show that the LLM contribution is stronger than the original naive benchmark alone could establish, because it survives direct comparison with transparent shrinkage controls.

## Appendix A. Output Files Used

The sample audit comes from `data/processed/benchmark_sample_audit.csv`. The main model comparison comes from `data/processed/benchmark_summary.csv`. Paired benchmark tests come from `data/processed/benchmark_tests.csv`. Sector results come from `data/processed/benchmark_by_sector.csv`. Assumption descriptives come from `data/processed/benchmark_assumptions.csv`. Mean reversion results come from `data/processed/assumption_analysis_mean_reversion.csv`. Crisis results come from `data/processed/assumption_analysis_crisis.csv`. LLM improvement regression results come from `data/processed/assumption_analysis_regression.csv`. Shrinkage sample construction comes from `data/processed/shrinkage_sample_audit.csv`. Shrinkage benchmark results come from `data/processed/shrinkage_benchmark_summary.csv` and `data/processed/shrinkage_benchmark_tests.csv`. LLM replication results come from `data/processed/llm_shrinkage_replication.csv`. Residual value tests come from `data/processed/llm_residual_value_test.csv`. Reasoning quality results come from `data/processed/reasoning_quality_audit.csv`. Monte Carlo results come from `data/processed/monte_carlo_summary.csv`.

## Appendix B. Figure Index

`fig0_fyear_distribution.png` reports fiscal year coverage. `fig0_sector_counts.png` reports sector coverage. `fig1_mean_reversion.png` and `fig2_mean_reversion_error_histogram.png` report the mean reversion diagnostics. `fig3_model_comparison_bars.png`, `fig4_naive_llm_ape_boxplot.png`, and `fig5_naive_vs_llm_scatter.png` report the main benchmark. `fig6_growth_assumption_kde.png` and `fig7_margin_assumption_kde.png` report assumption distributions. `fig8_growth_shift_vs_improvement.png`, `fig9_sector_mdape_comparison.png`, and `fig10_sector_growth_gap_improvement.png` report sector and assumption improvement patterns. `fig11_crisis_distortion.png` reports the crisis window comparison. `fig12_monte_carlo_intervals.png` and `fig13_monte_carlo_std_scatter.png` report Monte Carlo uncertainty. `fig14_shrinkage_model_horse_race.png`, `fig15_llm_vs_optimized_shrinkage_scatter.png`, `fig16_llm_assumption_replication.png`, and `fig17_reasoning_quality_win_rate.png` report the shrinkage and reasoning quality audit.
