"""RIR early decay and per-parameter JND comparisons (ISO 3382-1, Annex A)."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from sure_eval.evaluation.base import MetricResult
from sure_eval.evaluation.tasks.rir.metrics import _mean, _pair
from sure_eval.evaluation.tasks.rir.types import RIRSample

_BANDS = (500, 1000)
_JND = {
    "edt": (0.05, "seconds", "5% relative to reference EDT"),
    "c80": (1.0, "dB", "1 dB"),
    "d50": (0.05, "ratio", "0.05"),
    "ts": (10.0, "ms", "10 ms"),
}


@lru_cache(maxsize=8)
def _filters(rate: int) -> tuple[np.ndarray, ...]:
    from scipy.signal import butter

    if rate / 2 <= max(_BANDS) * sqrt(2):
        raise ValueError("sample rate too low for the 1 kHz octave band")
    return tuple(
        butter(6, (f / sqrt(2), f * sqrt(2)), btype="bandpass", fs=rate, output="sos")
        for f in _BANDS
    )


def _parameter(x: np.ndarray, rate: int, parameter: str) -> float:
    """Measure one parameter on the signal starting at direct onset."""
    energy = np.square(x, dtype=np.float64)
    total = float(energy.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("insufficient energy")
    if parameter == "d50":
        return float(energy[: round(0.050 * rate)].sum() / total)
    if parameter == "c80":
        split = round(0.080 * rate)
        early, late = energy[:split].sum(), energy[split:].sum()
        if early <= 0 or late <= 0:
            raise ValueError("C80 requires energy before and after 80 ms")
        return float(10 * np.log10(early / late))
    if parameter == "ts":
        return float(1000 * np.dot(np.arange(len(x)) / rate, energy) / total)
    if parameter != "edt":
        raise ValueError(f"unknown RIR parameter {parameter}")

    curve = np.cumsum(energy[::-1])[::-1] / total
    crossings = np.flatnonzero(curve <= 0.1)
    if not crossings.size or crossings[0] < 4:
        raise ValueError("insufficient decay for EDT")
    end = int(crossings[0]) + 1
    edc = 10 * np.log10(np.maximum(curve[:end], 1e-12))
    slope, _ = np.polyfit(np.arange(end) / rate, edc, 1)
    if slope >= 0 or not np.isfinite(slope):
        raise ValueError("invalid EDT slope")
    return float(-60 / slope)


def _measure(signal: np.ndarray, rate: int, parameter: str, broadband: bool) -> list[float]:
    # Prediction and reference have independent onsets. Channels share one
    # time origin within each RIR, including when the direct arrivals differ.
    envelope = np.max(np.abs(signal), axis=1)
    peak = float(envelope.max())
    if peak == 0:
        raise ValueError("silent RIR")
    onset = int(np.flatnonzero(envelope >= 0.1 * peak)[0])
    if broadband:
        bands = [signal[onset:]]
    else:
        try:
            from scipy.signal import sosfiltfilt
        except ImportError as exc:
            raise RuntimeError("Octave-band RIR scoring requires sure-evaluation[audio]") from exc
        bands = [sosfiltfilt(sos, signal, axis=0)[onset:] for sos in _filters(rate)]

    values = []
    for channel in range(signal.shape[1]):
        try:
            values.append(_mean([_parameter(b[:, channel], rate, parameter) for b in bands]))
        except ValueError as exc:
            raise ValueError(f"channel {channel}: {exc}") from exc
    return values


def _score(
    samples: list[RIRSample],
    name: str,
    parameter: str,
    *,
    jnd: bool = False,
    broadband: bool = False,
) -> MetricResult:
    divisor, unit, description = _JND[parameter]
    frequencies = [] if broadband else list(_BANDS)
    rows = []
    for sample in samples:
        prediction, reference, rate = _pair(sample)
        try:
            predicted = _measure(prediction, rate, parameter, broadband)
            targets = _measure(reference, rate, parameter, broadband)
        except ValueError as exc:
            raise ValueError(
                f"{name} could not be estimated for {sample.sample_id}: {exc}"
            ) from exc

        channels = []
        for index, (value, target) in enumerate(zip(predicted, targets, strict=True)):
            error = abs(value - target)
            if not np.isfinite(error):
                raise ValueError(f"undefined {parameter} for {sample.sample_id}, channel {index}")
            if jnd:
                threshold = divisor * target if parameter == "edt" else divisor
                channels.append(
                    {
                        "channel": index,
                        "prediction": value,
                        "reference": target,
                        "absolute_error": error,
                        "threshold": threshold,
                        "unit": unit,
                        "jnd_error": error / threshold,
                        "within_one_jnd": error <= threshold,
                    }
                )
            else:
                channels.append(
                    {
                        "channel": index,
                        "prediction_edt": value,
                        "reference_edt": target,
                        "score": error,
                        "unit": unit,
                    }
                )
        row = {"sample_id": sample.sample_id, "channels": channels}
        if jnd:
            score = _mean([ch["jnd_error"] for ch in channels])
            row.update(
                score=score,
                jnd_error=score,
                absolute_error=_mean([ch["absolute_error"] for ch in channels]),
                within_one_jnd=all(ch["within_one_jnd"] for ch in channels),
            )
        else:
            row.update(
                score=_mean([ch["score"] for ch in channels]),
                unit=unit,
                frequency_bands_hz=frequencies,
            )
        rows.append(row)

    score = _mean([row["score"] for row in rows])
    details = {
        "per_sample": rows,
        "higher_is_better": False,
        "unit": "x_jnd" if jnd else unit,
        "frequency_bands_hz": frequencies,
        "frequency_averaging": "broadband" if broadband else "arithmetic_mean_per_channel",
    }
    if jnd:
        passed = sum(row["within_one_jnd"] for row in rows)
        details.update(
            jnd_parameter=parameter,
            jnd_threshold=description,
            jnd_threshold_value=divisor,
            absolute_mae=_mean([row["absolute_error"] for row in rows]),
            absolute_unit=unit,
            mean_jnd=score,
            within_one_jnd_percent=100 * passed / len(rows),
            passed_samples=passed,
            valid_samples=len(rows),
            total_samples=len(samples),
            channel_aggregation="arithmetic_mean; all channels required for within-one-JND pass",
        )
    return MetricResult(name, score, details)


def rir_edt_m_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_edt_m_mae", "edt")


def rir_edt_broadband_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_edt_broadband_mae", "edt", broadband=True)


def rir_edt_jnd_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_edt_jnd_mae", "edt", jnd=True)


def rir_c80_jnd_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_c80_jnd_mae", "c80", jnd=True)


def rir_d50_jnd_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_d50_jnd_mae", "d50", jnd=True)


def rir_ts_jnd_mae(samples: list[RIRSample]) -> MetricResult:
    return _score(samples, "rir_ts_jnd_mae", "ts", jnd=True)
