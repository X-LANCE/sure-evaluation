"""Opt-in RIR scoring revisions. Shared report builders live in metrics.py."""

from __future__ import annotations

import numpy as np

from sure_eval.evaluation.base import MetricResult
from sure_eval.evaluation.tasks.rir import metrics
from sure_eval.evaluation.tasks.rir.types import RIRSample


def rir_npm(samples: list[RIRSample]) -> MetricResult:
    return metrics._npm(samples, union=True)


def _edc(signal: np.ndarray) -> np.ndarray:
    energy = np.cumsum(np.square(signal[::-1]))[::-1]
    return 10 * np.log10(np.maximum(energy / max(float(energy[0]), 1e-12), 1e-12))


def _fit(curve: np.ndarray, rate: int, lower: float) -> float:
    # A partial decay cannot establish the requested range. Exclude samples
    # beyond the lower bound so a final drop to the floor cannot skew the fit.
    if curve[-1] > lower:
        return float("nan")
    indices = np.flatnonzero((curve <= -5.0) & (curve >= lower))
    if len(indices) < 2 or curve[indices[0]] == curve[indices[-1]]:
        return float("nan")
    slope, _ = np.polyfit(indices / rate, curve[indices], 1)
    return float(-60.0 / slope) if slope < 0 else float("nan")


def _t30(x: np.ndarray, rate: int) -> float:
    return _fit(_edc(x), rate, -35.0)


def _rt60(x: np.ndarray, rate: int) -> float:
    curve = _edc(x)
    value = _fit(curve, rate, -35.0)
    return value if np.isfinite(value) else _fit(curve, rate, -25.0)


def rt30_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._decay_metric(samples, metric_name="rt30_mae", field_name="rt30", estimator=_t30)


def rt60_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._rt60_mae(samples, estimator=_rt60)


def rir_edc_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._edc_mae(samples, curve=_edc)


def _energies(x: np.ndarray, start: int, split: int) -> tuple[float, float]:
    early = float(np.sum(x[start:split] ** 2))
    late = float(np.sum(x[split:] ** 2))
    if min(early, late) <= 1e-12:
        return float("nan"), float("nan")
    return early, late


def _direct(x: np.ndarray, rate: int, window_ms: float) -> tuple[float, float]:
    peak = int(np.argmax(np.abs(x)))
    width = round(rate * window_ms / 1000)
    return _energies(x, max(0, peak - width), peak + width + 1)


def _clarity(x: np.ndarray, rate: int, window_ms: float) -> tuple[float, float]:
    peak = int(np.argmax(np.abs(x)))
    return _energies(x, peak, peak + round(rate * window_ms / 1000))


def rir_drr_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._drr_mae(samples, energies=_direct)


def rir_c50_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._clarity_mae(samples, 50.0, energies=_clarity)


def rir_c80_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._clarity_mae(samples, 80.0, energies=_clarity)


def _overlap_correlation(
    left: np.ndarray, right: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize each lag on its overlap. Positive lag means chN follows ch0."""
    length = min(len(left), len(right))
    limit = min(round(rate / 1000), length - 2)
    lags, values = [], []
    for lag in range(-limit, limit + 1):
        start, stop = max(0, -lag), min(length, length - lag)
        x, y = left[start:stop], right[start + lag : stop + lag]
        x, y = x - x.mean(), y - y.mean()
        norm = np.sqrt(np.sum(x * x) * np.sum(y * y))
        if norm > 1e-12:
            lags.append(lag)
            values.append(np.sum(x * y) / norm)
    if not values:
        raise ValueError("cross-correlation requires nonzero centered energy in both channels")
    return np.asarray(lags), np.asarray(values)


def rir_iacc_full_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._rir_iacc_mae(
        samples, "full", "rir_iacc_full_mae", correlate=_overlap_correlation
    )


def rir_iacc_early_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._rir_iacc_mae(
        samples, "early", "rir_iacc_early_mae", correlate=_overlap_correlation
    )


def rir_iacc_late_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._rir_iacc_mae(
        samples, "late", "rir_iacc_late_mae", correlate=_overlap_correlation
    )


def rir_itd_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._itd_mae(samples, correlate=_overlap_correlation)


def rir_doa_mae(samples: list[RIRSample]) -> MetricResult:
    return metrics._doa_mae(samples, correlate=_overlap_correlation)
