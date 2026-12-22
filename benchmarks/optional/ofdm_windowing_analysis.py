"""Reproducible OFDM windowing quality analysis for ticket 424."""

from __future__ import annotations

import json

import numpy as np

from torchsig.signals.builders.ofdm import _serialize_windowed_symbols, ofdm_modulator_baseband


def _adjacent_channel_power_db(signal: np.ndarray) -> float:
    fft_size = 1 << int(np.ceil(np.log2(4 * len(signal))))
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(signal * np.hanning(len(signal)), fft_size))) ** 2
    frequency = np.fft.fftshift(np.fft.fftfreq(fft_size))
    in_band = np.abs(frequency) <= 0.125
    adjacent = (np.abs(frequency) >= 0.15) & (np.abs(frequency) <= 0.25)
    return float(10 * np.log10(np.sum(spectrum[adjacent]) / np.sum(spectrum[in_band])))


def _boundary_metrics(signal: np.ndarray, stride: int, transition: int) -> tuple[float, float]:
    boundaries = np.arange(stride, len(signal), stride)
    rms = np.sqrt(np.mean(np.abs(signal) ** 2))
    discontinuity = np.mean(np.abs(signal[boundaries] - signal[boundaries - 1])) / rms
    boundary_power = np.concatenate([np.abs(signal[index - transition : index + transition]) ** 2 for index in boundaries])
    power_variation_db = 10 * np.log10(np.mean(boundary_power) / np.mean(np.abs(signal) ** 2))
    return float(discontinuity), float(power_variation_db)


def _multipath_evm(mode: str) -> float:
    rng = np.random.default_rng(424)
    ifft_size = 256
    cp_len = 64
    transition = 16
    num_symbols = 24
    active = np.r_[1:33, ifft_size - 32 : ifft_size]
    choices = np.asarray([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j], dtype=np.complex64) / np.sqrt(2)
    grid = np.zeros((ifft_size, num_symbols), dtype=np.complex64)
    grid[active] = choices[rng.integers(0, len(choices), (len(active), num_symbols))]
    modulated = np.fft.ifft(grid, axis=0)
    with_cp = np.concatenate((modulated[-cp_len:], modulated), axis=0)
    waveform = _serialize_windowed_symbols(modulated, with_cp, cp_len, mode, transition)
    channel = np.zeros(33, dtype=np.complex64)
    channel[0] = 1
    channel[-1] = 0.25 + 0.1j
    received = np.convolve(waveform, channel)[: len(waveform)]
    received_grid = received.reshape(num_symbols, ifft_size + cp_len).T
    recovered = np.fft.fft(received_grid[cp_len:], axis=0)
    response = np.fft.fft(channel, ifft_size)
    equalized = recovered[active] / response[active, None]
    error = equalized - grid[active]
    return float(np.sqrt(np.mean(np.abs(error) ** 2) / np.mean(np.abs(grid[active]) ** 2)))


def analyze_ofdm_windowing() -> dict[str, dict[str, float]]:
    """Return deterministic spectral, boundary, and multipath measurements."""
    results = {}
    for mode in ("none", "blackman_overlap_add", "cola"):
        signal = ofdm_modulator_baseband(
            64,
            64 * 80 * 4,
            4,
            rng=np.random.default_rng(123),
            cyclic_prefix_len=16,
            windowing=mode,
        )
        discontinuity, power_variation_db = _boundary_metrics(signal, stride=320, transition=16)
        results[mode] = {
            "adjacent_channel_power_db": _adjacent_channel_power_db(signal),
            "boundary_discontinuity_rms": discontinuity,
            "boundary_power_variation_db": power_variation_db,
            "multipath_evm": _multipath_evm(mode),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(analyze_ofdm_windowing(), indent=2, sort_keys=True))
