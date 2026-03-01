"""Brier score calculation and calibration analysis."""

from __future__ import annotations

from pydantic import BaseModel, Field

from quantsim.providers.base import ResolvedMarket


class CalibrationBucket(BaseModel):
    """A single bucket in a calibration analysis."""

    bin_start: float
    bin_end: float
    mean_predicted: float
    mean_realized: float
    count: int


class BrierResult(BaseModel):
    """Result of a Brier score evaluation."""

    score: float = Field(description="Brier score (lower is better, 0 = perfect)")
    n_contracts: int
    calibration: list[CalibrationBucket]


def brier_score(predicted: list[float], realized: list[bool]) -> float:
    """Compute the Brier score: mean squared error between predictions and outcomes.

    Score ranges from 0 (perfect) to 1 (worst).
    A naive predictor using base rate 0.5 scores 0.25.
    """
    if len(predicted) != len(realized):
        raise ValueError("predicted and realized must have the same length")
    if not predicted:
        return 0.0

    n = len(predicted)
    return sum((p - float(r)) ** 2 for p, r in zip(predicted, realized)) / n


def calibration_buckets(
    predicted: list[float],
    realized: list[bool],
    n_bins: int = 10,
) -> list[CalibrationBucket]:
    """Compute calibration buckets.

    Groups predictions into bins and compares mean predicted probability
    to actual resolution rate.
    """
    if len(predicted) != len(realized):
        raise ValueError("predicted and realized must have the same length")

    bins: list[CalibrationBucket] = []
    bin_width = 1.0 / n_bins

    for i in range(n_bins):
        lo = i * bin_width
        hi = (i + 1) * bin_width

        indices = [
            j
            for j, p in enumerate(predicted)
            if (lo <= p < hi) or (i == n_bins - 1 and p == hi)
        ]

        if not indices:
            bins.append(
                CalibrationBucket(
                    bin_start=lo,
                    bin_end=hi,
                    mean_predicted=lo + bin_width / 2,
                    mean_realized=0.0,
                    count=0,
                )
            )
            continue

        mean_pred = sum(predicted[j] for j in indices) / len(indices)
        mean_real = sum(float(realized[j]) for j in indices) / len(indices)

        bins.append(
            CalibrationBucket(
                bin_start=lo,
                bin_end=hi,
                mean_predicted=round(mean_pred, 4),
                mean_realized=round(mean_real, 4),
                count=len(indices),
            )
        )

    return bins


def evaluate_brier(markets: list[ResolvedMarket]) -> BrierResult:
    """Evaluate Brier score across a set of resolved markets.

    Uses each market's final_price as the predicted probability and
    resolution as the realized outcome.
    """
    predicted = [m.final_price for m in markets]
    realized = [m.resolution for m in markets]

    score = brier_score(predicted, realized)
    buckets = calibration_buckets(predicted, realized)

    return BrierResult(
        score=round(score, 6),
        n_contracts=len(markets),
        calibration=buckets,
    )
