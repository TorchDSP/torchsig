"""OFDM Signal Builder and Modulator Module"""

from __future__ import annotations

from numbers import Integral
from typing import Literal

import numpy as np

from torchsig.signals.builder import BaseSignalGenerator, _draw_signal_params
from torchsig.signals.builders.constellation_maps import all_symbol_maps
from torchsig.signals.signal_lists import TorchSigSignalLists
from torchsig.signals.signal_types import Signal
from torchsig.signals.signal_utils import _ensure_rng, _prepare_modulator_resampling, _resample_and_fit
from torchsig.utils.dsp import TorchSigComplexDataType, slice_tail_to_length

__all__ = ["OFDMSignalGenerator", "OFDMWindowingMode", "ofdm_modulator", "ofdm_modulator_baseband"]

_CYCLIC_PREFIX_PROBABILITY = 0.5
MIN_NUM_SUBCARRIERS = 4
MAX_NUM_SUBCARRIERS = 8192
_MIN_SUBCARRIERS_FOR_TWO_SAMPLE_CP = 6


def _validate_num_subcarriers(num_subcarriers: int) -> int:
    """Validate and normalize an OFDM subcarrier count."""
    if isinstance(num_subcarriers, bool) or not isinstance(num_subcarriers, Integral):
        raise TypeError("num_subcarriers must be an integer")
    if not MIN_NUM_SUBCARRIERS <= num_subcarriers <= MAX_NUM_SUBCARRIERS:
        raise ValueError(f"num_subcarriers must be between {MIN_NUM_SUBCARRIERS} and {MAX_NUM_SUBCARRIERS}, inclusive")
    return int(num_subcarriers)


def _cyclic_prefix_bounds(num_subcarriers: int) -> tuple[int, int]:
    """Return valid RNG bounds for automatic cyclic-prefix selection."""
    minimum = 2 if num_subcarriers >= _MIN_SUBCARRIERS_FOR_TWO_SAMPLE_CP else 1
    maximum = max(minimum + 1, int(num_subcarriers / 2))
    return minimum, maximum


OFDMWindowingMode = Literal["blackman_overlap_add", "cola", "none"]


def _serialize_windowed_symbols(
    modulated_grid: np.ndarray,
    modulated_with_cp_grid: np.ndarray,
    cp_len_oversampled: int,
    mode: OFDMWindowingMode,
    transition_len_oversampled: int | None,
) -> np.ndarray:
    """Serialize OFDM symbols using the selected boundary treatment."""
    if not cp_len_oversampled or mode == "none":
        return np.ravel(np.transpose(modulated_with_cp_grid))

    if mode == "blackman_overlap_add":
        transition_len = cp_len_oversampled
        window = np.blackman(2 * transition_len)
        fade_in = window[:transition_len]
        fade_out = window[transition_len:]
        normalize_edges = False
    else:
        transition_len = transition_len_oversampled
        if transition_len is None:
            transition_len = max(1, cp_len_oversampled // 4)
        phase = (np.arange(transition_len) + 0.5) * np.pi / (2 * transition_len)
        fade_in = np.sin(phase) ** 2
        fade_out = np.cos(phase) ** 2
        normalize_edges = True

    cyclic_suffix_grid = modulated_grid[:transition_len, :]
    windowed_grid = np.concatenate((modulated_with_cp_grid, cyclic_suffix_grid), axis=0)
    windowed_grid[:transition_len, :] *= fade_in[:, None]
    windowed_grid[-transition_len:, :] *= fade_out[:, None]

    symbol_stride = modulated_with_cp_grid.shape[0]
    output_length = symbol_stride * modulated_grid.shape[1] + transition_len
    ofdm_signal = np.zeros(output_length, dtype=windowed_grid.dtype)
    window_weight = np.zeros(output_length, dtype=np.float64) if normalize_edges else None
    symbol_window = np.ones(windowed_grid.shape[0], dtype=np.float64)
    symbol_window[:transition_len] = fade_in
    symbol_window[-transition_len:] = fade_out
    for symbol_index in range(modulated_grid.shape[1]):
        start = symbol_index * symbol_stride
        stop = start + windowed_grid.shape[0]
        ofdm_signal[start:stop] += windowed_grid[:, symbol_index]
        if window_weight is not None:
            window_weight[start:stop] += symbol_window

    if window_weight is not None:
        np.divide(ofdm_signal, window_weight, out=ofdm_signal, where=window_weight > np.finfo(window_weight.dtype).eps)
    return ofdm_signal[:-transition_len]


def ofdm_modulator_baseband(
    num_subcarriers: int,
    max_num_samples: int,
    oversampling_rate_nominal: int,
    rng: np.random.Generator | None = None,
    cyclic_prefix_len: int | None = None,
    windowing: OFDMWindowingMode = "blackman_overlap_add",
    window_transition_len: int | None = None,
) -> np.ndarray:
    """Modulates OFDM signal at baseband.

    Args:
        num_subcarriers: Number of subcarriers to use.
        max_num_samples: Maximum number of samples to produce.
        oversampling_rate_nominal: Oversampling rate (sampling_rate/bandwidth).
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        cyclic_prefix_len: Cyclic prefix length, before oversampling. If None,
            randomly selects whether to add a cyclic prefix and its length.
        windowing: Cyclic-boundary treatment. ``"blackman_overlap_add"`` preserves the
            TorchSig 0.6.1 Blackman behavior, ``"cola"`` uses complementary
            raised-cosine overlap-add, and ``"none"`` disables windowing.
        window_transition_len: COLA transition length before oversampling. If
            None, uses one quarter of the cyclic prefix (at least one sample).

    Returns:
        np.ndarray: OFDM modulated signal at baseband.

    Raises:
        TypeError: If num_subcarriers is not an integer.
        ValueError: If num_subcarriers is outside 4 through 8192, or if
            max_num_samples or oversampling_rate_nominal are not positive.
    """
    # Input validation
    num_subcarriers = _validate_num_subcarriers(num_subcarriers)
    if max_num_samples <= 0:
        raise ValueError("max_num_samples must be positive")
    if oversampling_rate_nominal <= 0:
        raise ValueError("oversampling_rate_nominal must be positive")
    if cyclic_prefix_len is not None and not 0 <= cyclic_prefix_len < num_subcarriers:
        raise ValueError("cyclic_prefix_len must be between 0 and num_subcarriers")
    if windowing not in {"blackman_overlap_add", "cola", "none"}:
        raise ValueError("windowing must be 'blackman_overlap_add', 'cola', or 'none'")
    if window_transition_len is not None and window_transition_len <= 0:
        raise ValueError("window_transition_len must be positive")
    if windowing != "cola" and window_transition_len is not None:
        raise ValueError("window_transition_len is only supported with windowing='cola'")

    rng = _ensure_rng(rng)

    # Define oversampling rate for OFDM signal
    oversampling_rate_nominal = 4
    ifft_size = int(oversampling_rate_nominal * num_subcarriers)

    # Randomize cyclic prefix
    cyclic_prefix_probability = 0.50
    cp_len = cyclic_prefix_len
    if cp_len is None:
        if rng.uniform(0, 1) < cyclic_prefix_probability:
            cp_len = 0
        else:
            minimum_cyclic_prefix_len, maximum_cyclic_prefix_len = _cyclic_prefix_bounds(num_subcarriers)
            cp_len = rng.integers(minimum_cyclic_prefix_len, maximum_cyclic_prefix_len)
    cp_len_oversampled = cp_len * oversampling_rate_nominal
    if window_transition_len is not None and window_transition_len > cp_len:
        raise ValueError("window_transition_len cannot exceed cyclic_prefix_len")
    transition_len_oversampled = None if window_transition_len is None else window_transition_len * oversampling_rate_nominal

    # Calculate OFDM symbol lengths
    ofdm_symbol_length = num_subcarriers + cp_len
    ofdm_symbol_length_oversampled = ofdm_symbol_length * oversampling_rate_nominal

    # Determine number of OFDM symbols
    num_ofdm_symbols = int(np.ceil(max_num_samples / ofdm_symbol_length_oversampled))

    # Randomize subcarrier modulation
    potential_subcarrier_modulations = TorchSigSignalLists.ofdm_subcarrier_modulations
    random_index = rng.integers(0, len(potential_subcarrier_modulations))
    constellation_name = potential_subcarrier_modulations[random_index]

    # Get and normalize symbol map
    symbol_map = all_symbol_maps[constellation_name]
    symbol_map = symbol_map / np.sqrt(np.mean(np.abs(symbol_map) ** 2))

    # Generate symbols for active subcarriers
    map_index_grid = rng.integers(0, len(symbol_map), (num_subcarriers, num_ofdm_symbols))
    symbol_grid = symbol_map[map_index_grid]

    # Create time/frequency grid
    time_frequency_grid = np.zeros((ifft_size, num_ofdm_symbols), dtype=TorchSigComplexDataType)
    num_positive_subcarriers = (num_subcarriers + 1) // 2
    num_negative_subcarriers = num_subcarriers - num_positive_subcarriers
    time_frequency_grid[1 : num_positive_subcarriers + 1, :] = symbol_grid[:num_positive_subcarriers, :]
    time_frequency_grid[ifft_size - num_negative_subcarriers :, :] = symbol_grid[num_positive_subcarriers:, :]

    # Perform IFFT
    modulated_grid = np.fft.ifft(time_frequency_grid, axis=0)

    # Add cyclic prefix
    cp_grid = modulated_grid[ifft_size - cp_len_oversampled :, :]
    modulated_with_cp_grid = np.concatenate((cp_grid, modulated_grid), axis=0)

    ofdm_signal = _serialize_windowed_symbols(
        modulated_grid,
        modulated_with_cp_grid,
        cp_len_oversampled,
        windowing,
        transition_len_oversampled,
    )

    # Enforce proper length
    return slice_tail_to_length(ofdm_signal, max_num_samples)


def ofdm_modulator(
    num_subcarriers: int,
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    *,
    rng: np.random.Generator | None = None,
    cyclic_prefix_len: int | None = None,
    windowing: OFDMWindowingMode = "blackman_overlap_add",
    window_transition_len: int | None = None,
) -> np.ndarray:
    """Modulator for OFDM signals.

    Args:
        num_subcarriers: Number of subcarriers to use.
        bandwidth: Desired 3 dB bandwidth of the signal (Hz).
        sample_rate: Sampling rate for the IQ signal (Hz).
        num_samples: Number of IQ samples to produce.
        rng: Random number generator for reproducibility. If None, creates a new default generator.
        cyclic_prefix_len: Cyclic prefix length, before oversampling. If None,
            randomly selects whether to add a cyclic prefix and its length.
        windowing: Windowing compatibility mode passed to the baseband modulator.
        window_transition_len: Optional COLA transition length before oversampling.

    Returns:
        np.ndarray: OFDM modulated signal at the appropriate bandwidth.

    Raises:
        TypeError: If num_subcarriers is not an integer.
        ValueError: If num_subcarriers is outside 4 through 8192.
        ValueError: If bandwidth or sample_rate are not positive.
        ValueError: If bandwidth exceeds sample_rate/2.
        ValueError: If num_samples is not positive.
    """
    # Input validation
    rng, oversampling_rate_baseband, resample_rate_ideal, num_samples_baseband = _prepare_modulator_resampling(
        bandwidth,
        sample_rate,
        num_samples,
        rng,
        round_up=True,
        minimum_baseband_samples=0,
    )

    # Generate and resample signal
    if cyclic_prefix_len is None and windowing == "blackman_overlap_add" and window_transition_len is None:
        ofdm_signal_baseband = ofdm_modulator_baseband(
            num_subcarriers,
            max_num_samples=num_samples_baseband,
            oversampling_rate_nominal=oversampling_rate_baseband,
            rng=rng,
        )
    else:
        ofdm_signal_baseband = ofdm_modulator_baseband(
            num_subcarriers,
            max_num_samples=num_samples_baseband,
            oversampling_rate_nominal=oversampling_rate_baseband,
            rng=rng,
            cyclic_prefix_len=cyclic_prefix_len,
            windowing=windowing,
            window_transition_len=window_transition_len,
        )

    return _resample_and_fit(ofdm_signal_baseband, resample_rate_ideal, num_samples, scale_amplitude=False)


class OFDMSignalGenerator(BaseSignalGenerator):
    """OFDM Signal Generator.

    Implements OFDM waveforms with configurable parameters.
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes OFDM Signal Generator.

        Args:
            **kwargs: Metadata parameters including:
                - sample_rate: Sampling rate (Hz)
                - bandwidth_min: Minimum bandwidth (Hz)
                - bandwidth_max: Maximum bandwidth (Hz)
                - num_subcarriers: Number of subcarriers
                - signal_duration_in_samples_min: Minimum signal duration (samples)
                - signal_duration_in_samples_max: Maximum signal duration (samples)

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        super().__init__(**kwargs)
        num_subcarriers = _validate_num_subcarriers(self["num_subcarriers"])
        self.set_required_metadata_fields(
            [
                "sample_rate",
                "bandwidth_min",
                "bandwidth_max",
                "num_subcarriers",
                "signal_duration_in_samples_min",
                "signal_duration_in_samples_max",
            ]
        )
        self.set_default_class_name(f"ofdm-{num_subcarriers}")

    def generate(self) -> Signal:
        """Generates an OFDM signal based on the configured parameters.

        Returns:
            Signal: Generated OFDM signal with metadata.

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        # Get parameters from metadata
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)
        num_subcarriers = self["num_subcarriers"]

        has_cyclic_prefix = bool(self.random_generator.uniform(0, 1) >= _CYCLIC_PREFIX_PROBABILITY)
        if has_cyclic_prefix:
            minimum_cyclic_prefix_len, maximum_cyclic_prefix_len = _cyclic_prefix_bounds(num_subcarriers)
            cyclic_prefix_len = int(self.random_generator.integers(minimum_cyclic_prefix_len, maximum_cyclic_prefix_len))
        else:
            cyclic_prefix_len = 0

        # Generate signal
        signal_data = ofdm_modulator(
            num_subcarriers,
            bandwidth=bandwidth,
            sample_rate=sample_rate,
            num_samples=num_iq_samples_signal,
            rng=self.random_generator,
            cyclic_prefix_len=cyclic_prefix_len,
        )

        return Signal(
            data=signal_data,
            center_freq=0,
            bandwidth=bandwidth,
            has_cyclic_prefix=has_cyclic_prefix,
            cyclic_prefix_len=cyclic_prefix_len,
        )
