"""LFM Signal Builder and Modulator Module"""

from __future__ import annotations

from collections import OrderedDict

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

__all__ = ["LFMSignalGenerator", "get_symbol_map", "lfm_modulator", "lfm_modulator_baseband"]


def get_symbol_map() -> OrderedDict[str, np.ndarray]:
    """Generates symbol maps for LFM signals.

    Returns:
        OrderedDict[str, np.ndarray]: Dictionary containing symbol maps for different LFM types.
    """
    return OrderedDict(
        {
            "data": np.array([-1.0, 1.0]),
            "radar": np.array([1.0]),
        }
    )


def lfm_modulator_baseband(
    lfm_type: str,
    max_num_samples: int,
    oversampling_rate_nominal: int,
    rng: np.random.Generator | None = None,
    *,
    samples_per_symbol_min: int | None = None,
    samples_per_symbol_max: int | None = None,
) -> np.ndarray:
    """LFM modulator at baseband.

    Args:
        lfm_type: Type of LFM signal ('data' or 'radar').
        max_num_samples: Maximum number of samples to produce.
        oversampling_rate_nominal: Oversampling rate (sampling_rate/bandwidth).
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        samples_per_symbol_min: Inclusive minimum sweep length in baseband samples.
        samples_per_symbol_max: Inclusive maximum sweep length in baseband samples.

    Returns:
        np.ndarray: LFM modulated signal at baseband.

    Raises:
        ValueError: If max_num_samples or oversampling_rate_nominal are not positive.
        ValueError: If lfm_type is not one of the supported types.
        ValueError: If sweep bounds are incomplete, unordered, or outside [1, max_num_samples].
    """
    # Input validation
    _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)

    rng = _ensure_rng(rng)

    # Modulator has implied sampling rate of 1.0
    sample_rate = 1.0
    bandwidth = sample_rate / oversampling_rate_nominal

    # Calculate chirp bounds
    f0 = -bandwidth / 2
    f1 = bandwidth / 2

    # Get symbol map
    symbol_map = get_symbol_map()
    if lfm_type not in symbol_map:
        raise ValueError(f"Unsupported LFM type: {lfm_type}. Must be one of: {list(symbol_map.keys())}")

    const = symbol_map[lfm_type]

    # Choose the sweep length (randomized unless the bounds are equal)
    samples_per_symbol = draw_samples_per_symbol(max_num_samples, rng, samples_per_symbol_min, samples_per_symbol_max)

    # Generate symbols
    symbol_nums = rng.integers(0, len(const), int(np.ceil(max_num_samples / samples_per_symbol)))
    symbols = const[symbol_nums]

    # Create chirp templates
    upchirp = chirp(f0, f1, samples_per_symbol)
    downchirp = chirp(f1, f0, samples_per_symbol)

    # Pre-allocate memory for output
    modulated = np.zeros((max_num_samples,), dtype=TorchSigComplexDataType)

    # Generate modulated signal
    sym_start_index = 0
    for s in symbols:
        # Calculate time indexing
        time_index = np.arange(sym_start_index, sym_start_index + samples_per_symbol)

        # Handle case where output exceeds available space
        if time_index[-1] >= len(modulated):
            time_index = time_index[np.where(time_index < len(modulated))[0]]

        # Store symbols
        if s > 0:
            modulated[time_index] = upchirp[0 : len(time_index)]
        else:
            modulated[time_index] = downchirp[0 : len(time_index)]

        sym_start_index += samples_per_symbol

    # Randomly apply bandwidth-limiting filter (50% chance)
    bandwidth_limiting_filter_probability = 0.50
    if rng.uniform(0, 1) < bandwidth_limiting_filter_probability:
        filter_taps = random_limiting_filter_design(bandwidth, sample_rate, rng)
        modulated = convolve(modulated, filter_taps)

    return modulated


def lfm_modulator(
    lfm_type: str,
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    rng: np.random.Generator | None = None,
    *,
    samples_per_symbol_min: int | None = None,
    samples_per_symbol_max: int | None = None,
) -> np.ndarray:
    """LFM modulator.

    Args:
        lfm_type: Type of LFM signal ('data' or 'radar').
        bandwidth: Desired 3 dB bandwidth of the signal (Hz).
        sample_rate: Sampling rate for the IQ signal (Hz).
        num_samples: Number of IQ samples to produce.
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        samples_per_symbol_min: Inclusive minimum sweep length in baseband samples.
        samples_per_symbol_max: Inclusive maximum sweep length in baseband samples.

    Returns:
        np.ndarray: LFM modulated signal at the appropriate bandwidth.

    Raises:
        ValueError: If bandwidth or sample_rate are not positive.
        ValueError: If bandwidth exceeds sample_rate/2.
        ValueError: If num_samples is not positive.
        ValueError: If lfm_type is not supported.
        ValueError: If sweep bounds are invalid for the baseband output length.
    """
    # Input validation
    _validate_modulator_parameters(bandwidth, sample_rate, num_samples)

    rng = _ensure_rng(rng)

    # Baseband modulation parameters
    oversampling_rate_nominal = 4
    resample_rate_ideal, num_samples_baseband = _get_resampling_parameters(
        bandwidth,
        sample_rate,
        num_samples,
        oversampling_rate_nominal,
        round_up=True,
        minimum_baseband_samples=1,
    )

    # Generate and resample signal
    if samples_per_symbol_min is None and samples_per_symbol_max is None:
        lfm_signal_baseband = lfm_modulator_baseband(lfm_type, num_samples_baseband, oversampling_rate_nominal, rng)
    else:
        lfm_signal_baseband = lfm_modulator_baseband(
            lfm_type,
            num_samples_baseband,
            oversampling_rate_nominal,
            rng,
            samples_per_symbol_min=samples_per_symbol_min,
            samples_per_symbol_max=samples_per_symbol_max,
        )

    return _resample_and_fit(
        lfm_signal_baseband,
        resample_rate_ideal,
        num_samples,
        scale_amplitude=False,
    )


class LFMSignalGenerator(BaseSignalGenerator):
    """LFM Signal Generator.

    Implements linear frequency modulation (LFM) waveforms with configurable parameters.
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes LFM Signal Generator.

        Args:
            **kwargs: Metadata parameters including:
                - sample_rate: Sampling rate (Hz)
                - bandwidth_min: Minimum bandwidth (Hz)
                - bandwidth_max: Maximum bandwidth (Hz)
                - lfm_type: Type of LFM ('data' or 'radar')
                - signal_duration_in_samples_min: Minimum signal duration (samples)
                - signal_duration_in_samples_max: Maximum signal duration (samples)
                - samples_per_symbol_min: Optional inclusive minimum sweep length (baseband samples)
                - samples_per_symbol_max: Optional inclusive maximum sweep length (baseband samples)

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        super().__init__(**kwargs)
        self.set_required_metadata_fields(
            [
                "sample_rate",
                "bandwidth_min",
                "bandwidth_max",
                "lfm_type",
                "signal_duration_in_samples_min",
                "signal_duration_in_samples_max",
            ]
        )
        self.set_default_class_name(f"lfm-{self['lfm_type']}")

    def generate(self) -> Signal:
        """Generates an LFM signal based on the configured parameters.

        Returns:
            Signal: Generated LFM signal with metadata.

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        # Get parameters from metadata
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)
        lfm_type = self["lfm_type"]

        # Generate signal
        modulator_kwargs = _sweep_modulator_kwargs(self)
        signal_data = lfm_modulator(
            lfm_type,
            bandwidth,
            sample_rate,
            num_iq_samples_signal,
            self.random_generator,
            **modulator_kwargs,
        )

        return Signal(data=signal_data, center_freq=0, bandwidth=bandwidth)
