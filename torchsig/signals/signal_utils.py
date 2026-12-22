"""Utility functions for dealing with the Signal type"""

from __future__ import annotations

import numpy as np
import scipy.signal as sp

from torchsig.utils.dsp import (
    TorchSigComplexDataType,
    low_pass_iterative_design,
    multistage_polyphase_resampler,
    pad_head_tail_to_length,
    slice_head_tail_to_length,
    slice_tail_to_length,
)

__all__ = ["check_signal_class", "random_limiting_filter_design"]


def check_signal_class(name: str, possible_names: list[str]) -> bool:
    """Check if the provided signal name matches any of the possible signal names.

    This function performs a substring match against each possible name.

    Args:
        name: The signal name to check.
        possible_names: A list of possible signal names to compare against.

    Returns:
        bool: True if the signal name matches any of the possible names, otherwise False.

    Examples:
        >>> check_signal_class("4fsk", ["fsk", "msk"])
        True
        >>> check_signal_class("am-dsb", ["am-"])
        True
        >>> check_signal_class("ofdm-64", ["ofdm"])
        True
    """
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    if not isinstance(possible_names, list) or not all(isinstance(n, str) for n in possible_names):
        raise TypeError("possible_names must be a list of strings")

    return any(n in name for n in possible_names)


def _validate_modulator_parameters(
    bandwidth: float,
    sample_rate: float,
    num_samples: int | None = None,
) -> None:
    """Validate shared bandwidth-resampled modulator arguments."""
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if bandwidth > sample_rate / 2:
        raise ValueError("bandwidth must be less than sample_rate/2")
    if num_samples is not None and num_samples <= 0:
        raise ValueError("num_samples must be positive")


def _validate_baseband_parameters(
    max_num_samples: int,
    oversampling_rate_nominal: int,
) -> None:
    """Validate shared baseband output-size arguments."""
    if max_num_samples <= 0:
        raise ValueError("max_num_samples must be positive")
    if oversampling_rate_nominal <= 0:
        raise ValueError("oversampling_rate_nominal must be positive")


def _ensure_rng(rng: np.random.Generator | None) -> np.random.Generator:
    """Return the supplied random generator or create the usual default."""
    return np.random.default_rng() if rng is None else rng


def _get_resampling_parameters(
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    oversampling_rate_nominal: int = 4,
    *,
    round_up: bool = False,
    minimum_baseband_samples: int | None = None,
) -> tuple[float, int]:
    """Return the ideal resampling rate and required baseband sample count.

    By default, the baseband count is at least the nominal oversampling rate.
    Set ``minimum_baseband_samples`` to zero to preserve a zero-sample result.
    """
    oversampling_rate = sample_rate / bandwidth
    resample_rate_ideal = oversampling_rate / oversampling_rate_nominal
    baseband_sample_count = num_samples / resample_rate_ideal
    baseband_sample_count = int(np.ceil(baseband_sample_count)) if round_up else int(np.floor(baseband_sample_count))
    minimum_samples = oversampling_rate_nominal if minimum_baseband_samples is None else minimum_baseband_samples
    baseband_sample_count = max(minimum_samples, baseband_sample_count)
    return resample_rate_ideal, baseband_sample_count


def _prepare_modulator_resampling(
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    rng: np.random.Generator | None,
    *,
    oversampling_rate_nominal: int = 4,
    validate: bool = True,
    round_up: bool = False,
    minimum_baseband_samples: int | None = None,
) -> tuple[np.random.Generator, int, float, int]:
    """Validate shared arguments and prepare RNG and resampling dimensions.

    ``validate=False`` is reserved for modulators that perform an additional
    modulation-specific validation between common argument validation and RNG
    initialization. ``round_up`` and ``minimum_baseband_samples`` preserve
    modulation-specific sample-count policies.
    """
    if validate:
        _validate_modulator_parameters(bandwidth, sample_rate, num_samples)
    rng = _ensure_rng(rng)
    resample_rate_ideal, max_num_samples = _get_resampling_parameters(
        bandwidth,
        sample_rate,
        num_samples,
        oversampling_rate_nominal,
        round_up=round_up,
        minimum_baseband_samples=minimum_baseband_samples,
    )
    return rng, oversampling_rate_nominal, resample_rate_ideal, max_num_samples


def _fit_baseband_length(signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Match baseband output length, preserving the existing tail-slice rule."""
    if len(signal) > num_samples:
        return slice_tail_to_length(signal, num_samples)
    if len(signal) < num_samples:
        return pad_head_tail_to_length(signal, num_samples)
    return signal


def _gaussian_frequency_pulse_shape(
    samples_per_symbol: int,
    bandwidth_time_product: float,
    span: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the rectangular symbol pulse and convolved Gaussian frequency pulse."""
    rectangular_pulse = np.ones(samples_per_symbol)
    sample_indices = np.arange(-span * samples_per_symbol, span * samples_per_symbol + 1)
    gaussian_pulse = np.exp(-2 * np.pi**2 * bandwidth_time_product**2 / np.log(2) * (sample_indices / samples_per_symbol) ** 2)
    gaussian_pulse /= np.sum(gaussian_pulse)
    return rectangular_pulse, sp.convolve(gaussian_pulse, rectangular_pulse)


def _continuous_phase_modulation(
    symbols: np.ndarray,
    pulse_shape: np.ndarray,
    samples_per_symbol: int,
    phase_scale: float,
    num_samples: int,
) -> np.ndarray:
    """Pulse-shape frequency symbols, integrate phase, and fit baseband length."""
    frequency = sp.upfirdn(pulse_shape, symbols, up=samples_per_symbol, down=1)
    phase = np.cumsum(frequency) * phase_scale
    modulated = np.exp(1j * phase)
    return _fit_baseband_length(modulated, num_samples)


def _fit_resampled_length(signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Match resampled output length using the existing centered crop/pad rule."""
    return slice_head_tail_to_length(signal, num_samples) if len(signal) > num_samples else pad_head_tail_to_length(signal, num_samples)


def _resample_and_fit(
    baseband: np.ndarray,
    resample_rate_ideal: float,
    num_samples: int,
    *,
    scale_amplitude: bool = True,
) -> np.ndarray:
    """Resample, optionally compensate amplitude, fit length, and return complex IQ."""
    resampled = multistage_polyphase_resampler(baseband, resample_rate_ideal)
    if scale_amplitude:
        resampled *= 1 / resample_rate_ideal
    resampled = _fit_resampled_length(resampled, num_samples)
    return resampled.astype(TorchSigComplexDataType)


def random_limiting_filter_design(bandwidth: float, sample_rate: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Design a coarse bandwidth limiting filter with randomized parameters.

    Uses TorchSig's iterative designer function to create a low-pass filter
    with randomized cutoff and transition bandwidth parameters.

    Args:
        bandwidth: Occupied bandwidth for signal (Hz).
        sample_rate: Signal sampling rate (Hz).
        rng: Random number generator. If None, creates a new default generator.

    Returns:
        np.ndarray: Filter taps of designed low-pass filter.

    Raises:
        ValueError: If bandwidth or sample_rate are not positive.
        ValueError: If bandwidth is greater than sample_rate/2.

    Examples:
        >>> rng = np.random.default_rng(42)
        >>> lpf = random_limiting_filter_design(1000, 10000, rng)
        >>> lpf.shape
        (101,)
    """
    # Input validation
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if bandwidth > sample_rate / 2:
        raise ValueError("bandwidth must be less than sample_rate/2")

    # Create random number generator if not provided
    if rng is None:
        rng = np.random.default_rng()

    # Randomize the cutoff (80-95% of Nyquist frequency)
    cutoff = rng.uniform(0.8 * bandwidth / 2, 0.95 * sample_rate / 2)

    # Calculate maximum transition bandwidth
    max_transition_bandwidth = sample_rate / 2 - cutoff

    # Transition bandwidth is randomized value (50-150% of max)
    transition_bandwidth = rng.uniform(0.5, 1.5) * max_transition_bandwidth

    # Design bandwidth-limiting filter
    return low_pass_iterative_design(
        cutoff=cutoff,
        transition_bandwidth=transition_bandwidth,
        sample_rate=sample_rate,
    )
