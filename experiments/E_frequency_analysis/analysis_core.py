"""Independent 1D spectral analysis.

All FFT energy calculations use orthogonal normalization.
This module neither trains models nor modifies the shared Trainer.
"""

from numbers import Real

import numpy as np


def _signal_vector(values, name):
    """Accept a real [N] or [N, 1] signal."""

    array = np.asarray(values)

    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")

    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric")

    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]

    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must have shape [N] or [N,1]")

    array = array.astype(np.float64, copy=False)

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")

    return array


def _positive_real(value, name):

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive real")

    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive real")

    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")

    return value


def target_frequency_bins(n, sample_rate_hz, frequencies_hz):
    """Map on-grid positive frequencies to DFT bin pairs.

    DC and Nyquist are excluded from sinusoidal phase analysis.
    Returns positive bins and the complete two-sided target mask.
    """

    if isinstance(n, (bool, np.bool_)):
        raise ValueError("n must be an integer >= 2")

    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be an integer >= 2")

    fs = _positive_real(sample_rate_hz, "sample_rate_hz")

    frequencies = tuple(
        _positive_real(f, "target frequency")
        for f in frequencies_hz
    )

    if not frequencies:
        raise ValueError("At least one target frequency is required")

    positive_bins = []

    for f in frequencies:

        if f >= fs / 2:
            raise ValueError("Target frequency must be below Nyquist")

        fractional_bin = f * n / fs

        k = int(round(fractional_bin))

        if not np.isclose(
            fractional_bin,
            k,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"Frequency {f} Hz is not on the DFT grid"
            )

        if not 0 < k < (n + 1) // 2:
            raise ValueError(f"Unsupported positive-frequency bin: {k}")

        positive_bins.append(k)

    if len(set(positive_bins)) != len(positive_bins):
        raise ValueError("Duplicate target-frequency bins")

    mask = np.zeros(n, dtype=bool)

    for k in positive_bins:
        mask[k] = True
        mask[(-k) % n] = True

    return positive_bins, mask


def wrapped_phase_difference(predicted_phase, target_phase):
    """Return signed phase error in the principal interval."""

    delta = predicted_phase - target_phase

    return float(
        np.arctan2(
            np.sin(delta),
            np.cos(delta),
        )
    )


def analyze_signal(
    prediction,
    target,
    *,
    sample_rate_hz,
    target_frequencies_hz,
    phase_min_relative_amplitude,
):
    """Analyze a real full-grid prediction against its target.

    phase_min_relative_amplitude is an explicit threshold
    relative to the corresponding target amplitude.
    A prediction below that threshold has undefined phase error.

    No official phase threshold is selected by this function.
    """

    pred = _signal_vector(prediction, "prediction")
    truth = _signal_vector(target, "target")

    if pred.shape != truth.shape:
        raise ValueError("Prediction and target shapes differ")

    phase_tol = _positive_real(
        phase_min_relative_amplitude,
        "phase_min_relative_amplitude",
    )

    if phase_tol > 1:
        raise ValueError("Relative phase threshold must be <= 1")

    n = truth.size

    fs = _positive_real(sample_rate_hz, "sample_rate_hz")

    frequencies = tuple(target_frequencies_hz)

    bins, target_mask = target_frequency_bins(
        n,
        fs,
        frequencies,
    )

    with np.errstate(over="raise", invalid="raise"):

        residual = pred - truth

        x = np.fft.fft(truth, norm="ortho")
        y = np.fft.fft(pred, norm="ortho")
        e = np.fft.fft(residual, norm="ortho")

        mse = float(np.mean(residual ** 2))

        target_mean_square = float(np.mean(truth ** 2))

        prediction_mean_square = float(np.mean(pred ** 2))

        if target_mean_square <= 0:
            raise ValueError("Target mean square must be positive")

        nmse = mse / target_mean_square

        power_e = np.abs(e) ** 2
        power_x = np.abs(x) ** 2
        power_y = np.abs(y) ** 2

        non_target_mask = ~target_mask

        frequency_mse = float(np.sum(power_e) / n)

        target_contribution = float(
            np.sum(power_e[target_mask]) / n
        )

        off_target_contribution = float(
            np.sum(power_e[non_target_mask]) / n
        )

        off_target_prediction_ms = float(
            np.sum(power_y[non_target_mask]) / n
        )

        off_target_target_ms = float(
            np.sum(power_x[non_target_mask]) / n
        )

    recovery = []

    for f, k in zip(frequencies, bins):

        target_amplitude = float(
            2.0 * np.abs(x[k]) / np.sqrt(n)
        )

        predicted_amplitude = float(
            2.0 * np.abs(y[k]) / np.sqrt(n)
        )

        if target_amplitude <= 0:
            raise ValueError(
                f"Target coefficient is zero at {f} Hz"
            )

        amplitude_ratio = (
            predicted_amplitude / target_amplitude
        )

        amplitude_relative_error = (
            abs(predicted_amplitude - target_amplitude)
            / target_amplitude
        )

        target_phase = float(np.angle(1j * x[k]))

        phase_valid = bool(
            predicted_amplitude > 0
            and amplitude_ratio >= phase_tol
        )

        if phase_valid:

            predicted_phase = float(np.angle(1j * y[k]))

            signed_phase_error = wrapped_phase_difference(
                predicted_phase,
                target_phase,
            )

            phase_error = abs(signed_phase_error)

        else:

            predicted_phase = None
            signed_phase_error = None
            phase_error = None

        complex_relative_error = float(
            np.abs(y[k] - x[k]) / np.abs(x[k])
        )

        recovery.append({
            "frequency_hz": float(f),
            "positive_bin": k,
            "negative_bin": (-k) % n,
            "target_amplitude": target_amplitude,
            "predicted_amplitude": predicted_amplitude,
            "amplitude_ratio": amplitude_ratio,
            "amplitude_relative_error": amplitude_relative_error,
            "target_phase_rad": target_phase,
            "predicted_phase_rad": predicted_phase,
            "phase_valid": phase_valid,
            "signed_phase_error_rad": signed_phase_error,
            "phase_error_rad": phase_error,
            "phase_error_deg": (
                None if phase_error is None
                else float(np.degrees(phase_error))
            ),
            "complex_relative_error": complex_relative_error,
        })

    return {
        "n": int(n),
        "sample_rate_hz": fs,
        "frequency_resolution_hz": fs / n,
        "fft_norm": "ortho",
        "phase_min_relative_amplitude": phase_tol,
        "mse": mse,
        "nmse": nmse,
        "target_mean_square": target_mean_square,
        "prediction_mean_square": prediction_mean_square,
        "frequency_mse": frequency_mse,
        "parseval_error": abs(mse - frequency_mse),
        "target_bin_count": int(target_mask.sum()),
        "off_target_bin_count": int(non_target_mask.sum()),
        "target_frequency_mse_contribution": target_contribution,
        "off_target_mse_contribution": off_target_contribution,
        "off_target_prediction_mean_square": off_target_prediction_ms,
        "off_target_target_mean_square": off_target_target_ms,
        "decomposition_error": abs(
            target_contribution
            + off_target_contribution
            - mse
        ),
        "target_frequency_recovery": recovery,
    }
