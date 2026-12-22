"""Bluetooth Low Energy (BLE) Signal Builder.

BLE uses GFSK (BT=0.5, h=0.5) at 1 Msymbol/s. The distinctive structural
feature is a fixed 4-byte Access Address — 0x8E89BED6 for advertising — that
follows a short preamble, making BLE packets immediately identifiable by their
autocorrelation with the known access address sequence.

Physical layer (Bluetooth Core Spec 5.x, Vol 6, Part B):
    * Modulation   : GFSK, BT = 0.5, modulation index h = 0.5
    * Symbol rate  : 1 Msymbol/s
    * Occupied BW  : ~1 MHz

Advertising packet structure:
    8-bit preamble (0xAA) | 32-bit access address | PDU (2-39 bytes) | 24-bit CRC

Toy simplifications:
    * Access address fixed to the advertising channel value (0x8E89BED6).
    * PDU type, payload, and CRC are random bits.
    * Packets are concatenated without inter-frame gaps.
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

# Advertising channel access address (Bluetooth Core Spec 5.x, §2.1.2)
BTLE_ACCESS_ADDRESS: int = 0x8E89BED6

_PREAMBLE_BITS: np.ndarray = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float64)  # 0xAA, MSB first

_AA_BITS: np.ndarray = np.unpackbits(np.array([0x8E, 0x89, 0xBE, 0xD6], dtype=np.uint8)).astype(np.float64)

_BLE_GFSK_BT: float = 0.5
_BLE_MOD_INDEX: float = 0.5


def build_btle_bit_stream(num_bits: int, rng: np.random.Generator) -> np.ndarray:
    """Builds a stream of BLE advertising packets as bipolar symbols.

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

    bits = []
    while sum(len(b) for b in bits) < num_bits:
        # PDU: 2-byte header + random 0-37 byte payload
        pdu_payload_bytes = int(rng.integers(0, 38))
        pdu_bytes = 2 + pdu_payload_bytes
        pdu_bits = np.unpackbits(rng.integers(0, 256, pdu_bytes, dtype=np.uint8)).astype(np.float64)
        crc_bits = np.unpackbits(rng.integers(0, 256, 3, dtype=np.uint8)).astype(np.float64)
        packet = np.concatenate([_PREAMBLE_BITS, _AA_BITS, pdu_bits, crc_bits])
        bits.append(packet)

    stream = np.concatenate(bits)[:num_bits]
    return 2.0 * stream - 1.0  # {0,1} → {-1,+1}


def btle_modulator_baseband(
    max_num_samples: int,
    oversampling_rate_nominal: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """BLE GFSK modulator at complex baseband.

    Args:
        max_num_samples: Maximum output samples.
        oversampling_rate_nominal: Samples per bit at baseband.
        rng: Random number generator.

    Returns:
        np.ndarray: Baseband BLE signal, exactly max_num_samples long.

    Raises:
        ValueError: If max_num_samples or oversampling_rate_nominal are not positive.
    """
    _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)

    rng = _ensure_rng(rng)

    sps = oversampling_rate_nominal
    rect, pulse_shape = _gaussian_frequency_pulse_shape(sps, _BLE_GFSK_BT, span=2)

    max_minus_filter = max_num_samples - len(pulse_shape) + 1
    num_bits = max(1, int(np.floor(max_minus_filter / sps)))

    symbols = build_btle_bit_stream(num_bits, rng)
    return _continuous_phase_modulation(
        symbols,
        pulse_shape,
        sps,
        np.pi * _BLE_MOD_INDEX / np.sum(rect),
        max_num_samples,
    )


def btle_modulator(
    bandwidth: float,
    sample_rate: float,
    num_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """BLE GFSK modulator: builds packet stream and resamples to target bandwidth.

    Args:
        bandwidth: Desired signal bandwidth (Hz).
        sample_rate: Capture sampling rate (Hz).
        num_samples: Number of IQ samples to produce.
        rng: Random number generator.

    Returns:
        np.ndarray: BLE IQ at the requested bandwidth, length num_samples.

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

    baseband = btle_modulator_baseband(max_num_samples, oversampling_rate_nominal, rng)
    return _resample_and_fit(baseband, resample_rate_ideal, num_samples)


class BTLESignalGenerator(BaseSignalGenerator):
    """Bluetooth Low Energy Signal Generator.

    Builds structured BLE advertising packets: 0xAA preamble, 0x8E89BED6
    access address, random PDU, random CRC; GFSK modulated at BT=0.5, h=0.5.
    """

    def __init__(self, **kwargs: dict[str, str | float | int]) -> None:
        """Initializes the BLE Signal Generator.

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
        self.set_default_class_name("btle")

    def generate(self) -> Signal:
        """Generates a BLE signal.

        Returns:
            Signal: Generated BLE signal with metadata.
        """
        sample_rate, num_iq_samples_signal, bandwidth = _draw_signal_params(self)
        signal_data = btle_modulator(bandwidth, sample_rate, num_iq_samples_signal, self.random_generator)
        return Signal(data=signal_data, center_freq=0, bandwidth=bandwidth)
