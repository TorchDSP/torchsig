"""Chirp Spread Spectrum Signal Generator Module"""

from __future__ import annotations

import numpy as np

from torchsig.signals.builder import BaseSignalGenerator, _draw_signal_params, _sweep_modulator_kwargs
from torchsig.signals.builders.chirp import chirp, draw_samples_per_symbol
from torchsig.signals.signal_types import Signal
from torchsig.signals.signal_utils import (
    _ensure_rng,
    _get_resampling_parameters,
    _resample_and_fit,
    _validate_baseband_parameters,
    _validate_modulator_parameters,
    random_limiting_filter_design,
)
from torchsig.utils.dsp import (
    TorchSigComplexDataType,
    convolve,
)

__all__ = ["ChirpSSSignalGenerator", "chirpss_modulator", "chirpss_modulator_baseband", "get_symbol_map"]


def get_symbol_map() -> np.ndarray:
    """Generates the symbol mapping for ChirpSS.

    Returns:
        np.ndarray: Array of 128 symbols (0 to 127).
    """
    return np.linspace(0, 2**7 - 1, 2**7)


def chirpss_modulator_baseband(
    max_num_samples: int,
    oversampling_rate_nominal: int,
    rng: np.random.Generator | None = None,
    *,
    samples_per_symbol_min: int | None = None,
    samples_per_symbol_max: int | None = None,
) -> np.ndarray:
    """Chirp Spread Spectrum modulator at baseband.

    Args:
        max_num_samples: Maximum number of samples to be produced.
        oversampling_rate_nominal: The amount of oversampling (sampling_rate/bandwidth).
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        samples_per_symbol_min: Inclusive minimum sweep length in baseband samples.
        samples_per_symbol_max: Inclusive maximum sweep length in baseband samples.

    Returns:
        np.ndarray: Chirp SS modulated signal at baseband.

    Raises:
        ValueError: If max_num_samples or oversampling_rate_nominal are not positive.
        ValueError: If sweep bounds are incomplete, unordered, or outside [1, max_num_samples].
    """
    # Input validation
    _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)

    # Create random number generator if not provided
    rng = _ensure_rng(rng)

    # Modulator has implied sampling rate of 1.0
    sample_rate = 1.0
    bandwidth = sample_rate / oversampling_rate_nominal

    # Get symbol mapping
    const = get_symbol_map()

    # Choose the sweep length (randomized unless the bounds are equal)
    samples_per_symbol = draw_samples_per_symbol(max_num_samples, rng, samples_per_symbol_min, samples_per_symbol_max)

    # Generate symbols
    symbol_nums = rng.integers(0, len(const), int(np.ceil(max_num_samples / samples_per_symbol)))
    symbols = const[symbol_nums]

    # Create chirp template
    upchirp = chirp(-bandwidth, bandwidth, samples_per_symbol)
    double_upchirp = np.concatenate((upchirp, upchirp), axis=0)

    # Pre-allocate memory for output
    modulated = np.zeros((max_num_samples,), dtype=TorchSigComplexDataType)

    # Generate modulated signal
    sym_start_index = 0
    m = const.size
    for s in symbols:
        # Calculate output time for symbol
        output_time = np.arange(sym_start_index, sym_start_index + samples_per_symbol)

        # Handle case where output exceeds available space
        if output_time[-1] >= len(modulated):
            output_time = output_time[np.where(output_time < len(modulated))[0]]

        # Calculate chirp start index
        chirp_start_index = int((s / m) * samples_per_symbol)
        input_time = np.arange(chirp_start_index, chirp_start_index + len(output_time))

        # Insert symbol into output
        modulated[output_time] = double_upchirp[input_time]
        sym_start_index += samples_per_symbol

    # Randomly apply bandwidth-limiting filter (50% chance)
    bandwidth_limit_filter_probability = 0.50
    if rng.uniform(0, 1) < bandwidth_limit_filter_probability:
        lpf = random_limiting_filter_design(bandwidth, sample_rate, rng)
        modulated = convolve(modulated, lpf)

    return modulated


def chirpss_modulator(
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    rng: np.random.Generator | None = None,
    *,
    samples_per_symbol_min: int | None = None,
    samples_per_symbol_max: int | None = None,
) -> np.ndarray:
    """Chirp Spread Spectrum modulator.

    Args:
        bandwidth: Desired 3 dB bandwidth of the signal (Hz).
        sample_rate: Sampling rate for the IQ signal (Hz).
        num_samples: Number of IQ samples to produce.
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        samples_per_symbol_min: Inclusive minimum sweep length in baseband samples.
        samples_per_symbol_max: Inclusive maximum sweep length in baseband samples.

    Returns:
        np.ndarray: Chirp SS modulated signal at the appropriate bandwidth.

    Raises:
        ValueError: If bandwidth or sample_rate are not positive.
        ValueError: If bandwidth exceeds sample_rate/2.
        ValueError: If num_samples is not positive.
        ValueError: If sweep bounds are invalid for the baseband output length.
    """
    # Input validation
    _validate_modulator_parameters(bandwidth, sample_rate, num_samples)

    # Create random number generator if not provided
    rng = _ensure_rng(rng)

    # Baseband modulation parameters
    oversampling_rate_baseband = 4
    resample_rate_ideal, num_samples_baseband = _get_resampling_parameters(
        bandwidth,
        sample_rate,
        num_samples,
        oversampling_rate_baseband,
        minimum_baseband_samples=0,
    )

    # Generate baseband signal
    if samples_per_symbol_min is None and samples_per_symbol_max is None:
        chirpss_signal_baseband = chirpss_modulator_baseband(num_samples_baseband, oversampling_rate_baseband, rng)
    else:
        chirpss_signal_baseband = chirpss_modulator_baseband(
            num_samples_baseband,
            oversampling_rate_baseband,
            rng,
            samples_per_symbol_min=samples_per_symbol_min,
            samples_per_symbol_max=samples_per_symbol_max,
        )

    return _resample_and_fit(
        chirpss_signal_baseband,
        resample_rate_ideal,
        num_samples,
        scale_amplitude=False,
    )


class ChirpSSSignalGenerator(BaseSignalGenerator):
    """Chirp Spread Spectrum Signal Generator.

    Implements ChirpSS signals with configurable parameters.
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes ChirpSS Signal Generator.

        Args:
            **kwargs: Metadata parameters including:
                - sample_rate: Sampling rate (Hz)
                - bandwidth_min: Minimum bandwidth (Hz)
                - bandwidth_max: Maximum bandwidth (Hz)
                - signal_duration_in_samples_min: Minimum signal duration (samples)
                - signal_duration_in_samples_max: Maximum signal duration (samples)
                - samples_per_symbol_min: Optional inclusive minimum sweep length (baseband samples)
                - samples_per_symbol_max: Optional inclusive maximum sweep length (baseband samples)

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        super().__init__(**kwargs)
        self.set_required_metadata_fields()
        self.set_default_class_name("chirpss")

    def generate(self) -> Signal:
        """Generates a ChirpSS signal based on the configured parameters.

        Returns:
            Signal: Generated ChirpSS signal with metadata.

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        # Get parameters from metadata
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)

        # Generate signal
        modulator_kwargs = _sweep_modulator_kwargs(self)
        signal_data = chirpss_modulator(bandwidth, sample_rate, num_iq_samples_signal, self.random_generator, **modulator_kwargs)

        return Signal(data=signal_data, class_name="chirpss", center_freq=0, bandwidth=bandwidth)
