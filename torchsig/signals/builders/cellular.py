"""Cellular signal builders.

The GSM builder models the recognizable structure of a 2G normal burst using
GMSK (BT=0.3, modulation index 0.5) at 270833.333 symbols/s and 200 kHz
channel bandwidth. Each burst has 148 active bits arranged as 3 tail, 57
data, 1 stealing, 26 Training Sequence Code (TSC), 1 stealing, 57 data, and
3 tail bits, followed by an 8.25-bit guard interval. A selected standard
26-bit TSC provides the known sequence within the burst. The toy waveform
uses random data, zero-valued guard samples, and repeated bursts; it omits
encryption, FEC, and frequency hopping. The physical layer is specified by
ETSI TS 45.001 and TS 45.002.
"""

from __future__ import annotations

import numpy as np

from torchsig.signals.builder import BaseSignalGenerator, _draw_signal_params
from torchsig.signals.signal_types import Signal
from torchsig.signals.signal_utils import (
    _continuous_phase_modulation,
    _ensure_rng,
    _gaussian_frequency_pulse_shape,
    _prepare_modulator_resampling,
    _resample_and_fit,
    _validate_baseband_parameters,
)

# --------------------------------------------------------------------------- #
# GSM (Global System for Mobile)
# --------------------------------------------------------------------------- #
# Eight standard Training Sequence Codes (ETSI TS 45.002, Table 5.2.3a)
GSM_TSC: tuple[tuple[int, ...], ...] = (
    (0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1),
    (0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1),
    (0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0),
    (0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0),
    (0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1),
    (0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0),
    (1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1),
    (1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0),
)

_GSM_TAIL: np.ndarray = np.zeros(3, dtype=np.float64)
_GSM_GUARD: np.ndarray = np.zeros(9, dtype=np.float64)  # 8.25 guard → 9 zeros


def build_gsm_burst(tsc_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Builds one 157-bit GSM Normal Burst (148 active + 9 guard bits).

    Args:
        tsc_idx: Index 0-7 selecting the Training Sequence Code.
        rng: Random number generator.

    Returns:
        np.ndarray: Bipolar {-1, +1} bit stream, length 157.
    """
    data_pre = rng.integers(0, 2, 57).astype(np.float64)
    data_post = rng.integers(0, 2, 57).astype(np.float64)
    steal_pre = rng.integers(0, 2, 1).astype(np.float64)
    steal_post = rng.integers(0, 2, 1).astype(np.float64)
    tsc = np.array(GSM_TSC[tsc_idx], dtype=np.float64)

    bits = np.concatenate([_GSM_TAIL, data_pre, steal_pre, tsc, steal_post, data_post, _GSM_TAIL, _GSM_GUARD])
    return 2.0 * bits - 1.0  # {0,1} → {-1,+1}


def build_gsm_bit_stream(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Builds a continuous stream of GSM Normal Bursts.

    Args:
        num_bits: Total bipolar symbols to produce.
        rng: Random number generator.

    Returns:
        np.ndarray: Bipolar {-1, +1} stream, length num_bits.

    Raises:
        ValueError: If num_bits is not positive.
    """
    if num_bits <= 0:
        raise ValueError("num_bits must be positive")

    burst_len = 157  # 148 active + 9 guard
    num_bursts = int(np.ceil(num_bits / burst_len))
    bursts = [build_gsm_burst(int(rng.integers(0, 8)), rng) for _ in range(num_bursts)]
    return np.concatenate(bursts)[:num_bits]


def gsm_modulator_baseband(
    max_num_samples: int,
    oversampling_rate_nominal: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """GSM GMSK modulator at complex baseband.

    Args:
        max_num_samples: Maximum output samples.
        oversampling_rate_nominal: Samples per bit at baseband.
        rng: Random number generator.

    Returns:
        np.ndarray: Baseband GSM signal, exactly max_num_samples long.

    Raises:
        ValueError: If max_num_samples or oversampling_rate_nominal are not positive.
    """
    _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)

    rng = _ensure_rng(rng)

    sps = oversampling_rate_nominal
    rect, pulse_shape = _gaussian_frequency_pulse_shape(sps, 0.3, span=3)

    max_minus_filter = max_num_samples - len(pulse_shape) + 1
    num_bits = max(1, int(np.floor(max_minus_filter / sps)))

    symbols = build_gsm_bit_stream(num_bits, rng)
    # h=0.5 MSK: scale so one symbol-period of rectangular freq = pi/2 phase
    return _continuous_phase_modulation(
        symbols,
        pulse_shape,
        sps,
        np.pi * 0.5 / np.sum(rect),
        max_num_samples,
    )


def gsm_modulator(
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """GSM GMSK modulator: builds burst stream and resamples to target bandwidth.

    Args:
        bandwidth: Desired signal bandwidth (Hz).
        sample_rate: Capture sampling rate (Hz).
        num_samples: Number of IQ samples to produce.
        rng: Random number generator.

    Returns:
        np.ndarray: GSM IQ at the requested bandwidth, length num_samples.

    Raises:
        ValueError: If bandwidth or sample_rate are not positive, bandwidth > sample_rate/2,
            or num_samples is not positive.
    """
    rng, oversampling_rate_nominal, resample_rate_ideal, max_num_samples = _prepare_modulator_resampling(
        bandwidth,
        sample_rate,
        num_samples,
        rng,
    )

    baseband = gsm_modulator_baseband(max_num_samples, oversampling_rate_nominal, rng)
    return _resample_and_fit(baseband, resample_rate_ideal, num_samples)


class GSMSignalGenerator(BaseSignalGenerator):
    """GSM Signal Generator.

    Builds a structured GSM GMSK waveform: Normal Bursts with standard
    Training Sequence Codes interleaved with random data bits.
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes the GSM Signal Generator.

        Args:
            **kwargs: Metadata parameters including:
                - sample_rate: Sampling rate (Hz)
                - bandwidth_min: Minimum bandwidth (Hz)
                - bandwidth_max: Maximum bandwidth (Hz)
                - signal_duration_in_samples_min: Minimum signal duration (samples)
                - signal_duration_in_samples_max: Maximum signal duration (samples)
        """
        super().__init__(**kwargs)
        self.set_required_metadata_fields()
        self.set_default_class_name("gsm")

    def generate(self) -> Signal:
        """Generates a GSM signal.

        Returns:
            Signal: Generated GSM signal with metadata.
        """
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)
        signal_data = gsm_modulator(bandwidth, sample_rate, num_iq_samples_signal, self.random_generator)
        return Signal(data=signal_data, center_freq=0, bandwidth=bandwidth)
