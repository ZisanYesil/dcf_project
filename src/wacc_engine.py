"""WACC and factor-model cost-of-equity estimation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CapitalStructure:
    market_value_equity: float
    market_value_debt: float
    cost_of_debt: float
    tax_rate: float


def compute_wacc(cost_of_equity: float, capital: CapitalStructure) -> float:
    """Compute weighted average cost of capital."""
    total_value = capital.market_value_equity + capital.market_value_debt
    if total_value <= 0:
        raise ValueError("Total firm value must be positive.")

    equity_weight = capital.market_value_equity / total_value
    debt_weight = capital.market_value_debt / total_value
    after_tax_debt = capital.cost_of_debt * (1 - capital.tax_rate)
    return equity_weight * cost_of_equity + debt_weight * after_tax_debt


def fama_french_expected_return(risk_free_rate: float, betas: dict[str, float], premia: dict[str, float]) -> float:
    """Estimate expected return from Fama-French style factor exposures."""
    return risk_free_rate + sum(betas.get(factor, 0.0) * premium for factor, premium in premia.items())
