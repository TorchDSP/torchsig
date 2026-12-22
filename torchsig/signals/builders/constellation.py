"""Constellation Signal Builder and Modulator Module"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.signal as sp

from torchsig.signals.builder import BaseSignalGenerator, _draw_signal_params
from torchsig.signals.builders.constellation_maps import all_symbol_maps
from torchsig.signals.signal_types import Signal
from torchsig.signals.signal_utils import (
    _ensure_rng,
    _fit_baseband_length,
    _prepare_modulator_resampling,
    _resample_and_fit,
    _validate_baseband_parameters,
)
from torchsig.utils.dsp import (
    TorchSigComplexDataType,
    estimate_filter_length,
    srrc_taps,
)

__all__ = ["ConstellationSignalGenerator", "constellation_modulator", "constellation_modulator_baseband"]


def constellation_modulator_baseband(
    constellation_name: str,
    pulse_shape_name: str,
    *,
    max_num_samples: int,
    oversampling_rate_nominal: int,
    alpha_rolloff: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Modulates constellation based signals (QAM/PSK/ASK/OOK) at complex baseband.

    Args:
        constellation_name: Name of the signal to modulate (e.g., 'qpsk').
        pulse_shape_name: Pulse shaping filter selection ('rectangular' or 'srrc').
        max_num_samples: Maximum number of samples to be produced.
        oversampling_rate_nominal: The amount of oversampling (sampling_rate/bandwidth).
        alpha_rolloff: The alpha-rolloff value for the SRRC filter (0 < alpha_rolloff < 1).
        rng: Random number generator for reproducibility. If None, creates a new default generator.

    Returns:
        np.ndarray: IQ samples of the constellation-modulated complex baseband signal.

    Raises:
        ValueError: If pulse_shape_name is neither 'rectangular' or 'srrc'.
        ValueError: If alpha_rolloff is not defined when selecting 'srrc'.
        ValueError: If max_num_samples or oversampling_rate_nominal are not positive.
    """
    # Input validation
    _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)

    # Create random number generator if not provided
    rng = _ensure_rng(rng)

    # Get symbol map and normalize to unit power
    symbol_map = all_symbol_maps[constellation_name]
    symbol_map = symbol_map / np.sqrt(np.mean(np.abs(symbol_map) ** 2))

    # Pulse shaping
    samples_per_symbol = oversampling_rate_nominal

    if pulse_shape_name == "rectangular":
        pulse_shape = np.ones(samples_per_symbol)
        pulse_shape_filter_span = 0
    elif pulse_shape_name == "srrc":
        if alpha_rolloff is None:
            raise ValueError("must define an alpha rolloff for SRRC filter")
        if not 0 < alpha_rolloff < 1:
            raise ValueError("alpha_rolloff must be between 0 and 1")

        attenuation_db = 120
        pulse_shape_filter_length = estimate_filter_length(alpha_rolloff, attenuation_db, 1)
        pulse_shape_filter_span = int(np.ceil((pulse_shape_filter_length - 1) / (2 * samples_per_symbol)))
        pulse_shape = srrc_taps(samples_per_symbol, pulse_shape_filter_span, alpha_rolloff)
    else:
        raise ValueError(f"pulse shape {pulse_shape_name} not supported")

    # Calculate number of symbols to generate
    subtract_off_symbols = 2 * pulse_shape_filter_span
    num_symbols = int(np.floor(max_num_samples / samples_per_symbol)) - subtract_off_symbols
    num_symbols = max(num_symbols, 1)

    # Generate symbols (handle OOK case where symbols might be zero)
    symbols = np.zeros(1)
    while np.equal(np.sum(np.abs(symbols)), 0):
        map_index = rng.integers(low=0, high=len(symbol_map), size=num_symbols)
        symbols = symbol_map[map_index]

    # Apply pulse shaping
    constellation_signal_baseband = sp.upfirdn(pulse_shape, symbols, up=samples_per_symbol, down=1)

    # Adjust signal length
    constellation_signal_baseband = _fit_baseband_length(constellation_signal_baseband, max_num_samples)

    return constellation_signal_baseband.astype(TorchSigComplexDataType)


def constellation_modulator(
    constellation_name: str,
    pulse_shape_name: str,
    *,
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    alpha_rolloff: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Modulator for constellation-based signals (QAM/PSK/ASK/OOK).

    Args:
        constellation_name: The modulation to create (e.g., 'qpsk').
        pulse_shape_name: Pulse shaping filter selection ('rectangular' or 'srrc').
        bandwidth: Desired 3 dB bandwidth of the signal (Hz).
        sample_rate: Sampling rate for the IQ signal (Hz).
        num_samples: Number of IQ samples to produce.
        alpha_rolloff: The alpha-rolloff value for the SRRC filter (0 < alpha_rolloff < 1).
        rng: Random number generator for reproducibility. If None, creates a new default generator.

    Returns:
        np.ndarray: Constellation-modulated IQ samples at the appropriate bandwidth.

    Raises:
        ValueError: If bandwidth or sample_rate are not positive.
        ValueError: If bandwidth exceeds sample_rate/2.
        ValueError: If num_samples is not positive.
        ValueError: If the number of samples produced is incorrect.
    """
    # Input validation
    # Create random number generator if not provided
    rng, oversampling_rate_baseband, resample_rate_ideal, num_samples_baseband = _prepare_modulator_resampling(
        bandwidth,
        sample_rate,
        num_samples,
        rng,
    )

    # Generate baseband signal
    constellation_signal_baseband = constellation_modulator_baseband(
        constellation_name,
        pulse_shape_name,
        max_num_samples=num_samples_baseband,
        oversampling_rate_nominal=oversampling_rate_baseband,
        alpha_rolloff=alpha_rolloff,
        rng=rng,
    )

    constellation_mod_signal = _resample_and_fit(
        constellation_signal_baseband,
        resample_rate_ideal,
        num_samples,
        scale_amplitude=False,
    )

    # Validate output length
    if len(constellation_mod_signal) != num_samples:
        raise ValueError(f"constellation mod producing incorrect number of samples: {len(constellation_mod_signal)} but requested: {num_samples}")

    return constellation_mod_signal.astype(TorchSigComplexDataType)


class ConstellationSignalGenerator(BaseSignalGenerator):
    """Constellation Signal Generator.

    Implements multiple constellation based waveforms (QAM/PSK/ASK/OOK).
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes Constellation Signal Generator.

        Args:
            **kwargs: Metadata parameters including:

                - constellation_name: Name of the constellation (e.g., 'qpsk')
                - sample_rate: Sampling rate (Hz)
                - bandwidth_min: Minimum bandwidth (Hz)
                - bandwidth_max: Maximum bandwidth (Hz)
                - signal_duration_in_samples_min: Minimum signal duration (samples)
                - signal_duration_in_samples_max: Maximum signal duration (samples)
                - pulse_shape_name: (optional) Fixed pulse shape (``"srrc"`` or
                  ``"rectangular"``). If absent, a shape is selected randomly.
                - alpha_rolloff: (optional) Fixed SRRC rolloff in the open
                  interval (0, 1). If absent for SRRC, a value is selected
                  randomly. ``alpha`` is accepted as a backwards-compatible
                  alias.

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        super().__init__(**kwargs)
        self.set_required_metadata_fields(
            [
                "constellation_name",
                "sample_rate",
                "bandwidth_min",
                "bandwidth_max",
                "signal_duration_in_samples_min",
                "signal_duration_in_samples_max",
            ]
        )
        self.set_default_class_name(str(self["constellation_name"]))

    def _optional_parameter(self, name: str) -> str | float | None:
        """Return an optional generator parameter, including inherited values."""
        try:
            return self[name]
        except (AttributeError, KeyError):
            return None

    def generate(self) -> Signal:
        """Generates a constellation signal based on the configured parameters.

        Returns:
            Signal: Generated constellation signal with metadata.

        Raises:
            ValueError: If required metadata fields are missing or invalid.
        """
        # Get parameters from metadata
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)
        constellation_name = self["constellation_name"]

        configured_pulse_shape = ConstellationSignalGenerator._optional_parameter(self, "pulse_shape_name")
        configured_alpha = ConstellationSignalGenerator._optional_parameter(self, "alpha_rolloff")
        legacy_alpha = ConstellationSignalGenerator._optional_parameter(self, "alpha")
        if configured_alpha is not None and legacy_alpha is not None and configured_alpha != legacy_alpha:
            raise ValueError("alpha_rolloff and alpha must match when both are configured")
        if configured_alpha is None:
            configured_alpha = legacy_alpha
            if legacy_alpha is not None:
                warnings.warn(
                    "the 'alpha' generator parameter is deprecated; use 'alpha_rolloff'",
                    DeprecationWarning,
                    stacklevel=2,
                )

        if configured_pulse_shape is None:
            pulse_shape_name = "srrc" if configured_alpha is not None or self.random_generator.integers(0, 2) == 0 else "rectangular"
        elif configured_pulse_shape in {"srrc", "rectangular"}:
            pulse_shape_name = configured_pulse_shape
        else:
            raise ValueError("pulse_shape_name must be 'srrc' or 'rectangular'")

        if pulse_shape_name == "rectangular":
            if configured_alpha is not None:
                raise ValueError("alpha_rolloff can only be configured with SRRC pulse shaping")
            alpha_rolloff = None
        elif configured_alpha is None:
            alpha_rolloff = self.random_generator.uniform(0.1, 0.5)
        else:
            alpha_rolloff = float(configured_alpha)
            if not 0 < alpha_rolloff < 1:
                raise ValueError("alpha_rolloff must be between 0 and 1")

        # Generate signal
        signal_data = constellation_modulator(
            constellation_name,
            pulse_shape_name,
            bandwidth=bandwidth,
            sample_rate=sample_rate,
            num_samples=num_iq_samples_signal,
            alpha_rolloff=alpha_rolloff,
            rng=self.random_generator,
        )

        return Signal(
            data=signal_data,
            center_freq=0,
            bandwidth=bandwidth,
            pulse_shape_name=pulse_shape_name,
            alpha_rolloff=alpha_rolloff,
            pulse_shape_index=int(pulse_shape_name == "srrc"),
            alpha_rolloff_target=(float(alpha_rolloff) if alpha_rolloff is not None else 0.0),
        )
