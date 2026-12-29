"""Digital Signal Processing (DSP) Utils"""

import os
import tempfile
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torchaudio
from scipy import signal as sp

# data types to be used internally within torchsig
TorchSigComplexDataType = np.complex64
TorchSigRealDataType = np.float32

# Python 3.12+ type aliases for string-based selection parameters
type NoiseColor = Literal["white", "pink", "red"]
type DriftModel = Literal["constant", "linear", "random_walk"]
type JitterModel = Literal["independent", "period", "ar1"]

if TYPE_CHECKING:
    from torchsig.datasets.datasets import TorchSigIterableDataset
    from torchsig.signals.signal_types import Signal

__all__ = [
    "SAMPLING_CLOCK_MAX_OCCUPIED_BANDWIDTH",
    "DriftModel",
    "JitterModel",
    "NoiseColor",
    "SamplingPositions",
    "TorchSigComplexDataType",
    "TorchSigRealDataType",
    "bandwidth_from_lower_upper_freq",
    "center_freq_from_lower_upper_freq",
    "compute_spectrogram",
    "convolve",
    "design_half_band_filter",
    "estimate_filter_length",
    "estimate_occupied_bandwidth",
    "estimate_tone_bandwidth",
    "frequency_hopping_offsets",
    "frequency_shift",
    "gaussian_taps",
    "generate_sampling_positions",
    "interpolate_power_of_2_resampler",
    "is_even",
    "is_multiple_of_4",
    "is_odd",
    "low_pass",
    "low_pass_iterative_design",
    "lower_freq_from_center_freq_bandwidth",
    "multistage_polyphase_decimator",
    "multistage_polyphase_interpolator",
    "multistage_polyphase_resampler",
    "noise_generator",
    "pad_head_tail_to_length",
    "partition_polyphase",
    "polyphase_decimator",
    "polyphase_fractional_resampler",
    "polyphase_integer_interpolator",
    "prototype_polyphase_filter",
    "prototype_polyphase_filter_decimation",
    "prototype_polyphase_filter_interpolation",
    "sampling_clock_impairments",
    "slice_head_tail_to_length",
    "slice_tail_to_length",
    "srrc_taps",
    "time_varying_frequency_shift",
    "upconversion_anti_aliasing_filter",
    "update_signal_snr",
    "update_signal_snr_bandwidth",
    "upper_freq_from_center_freq_bandwidth",
    "upsample",
]

# floor applied to linear power spectrogram (1e-10 in power is -100 dB relative to strongest bin)
_POWER_FLOOR_RATIO = 1e-10
_MAX_SAMPLING_CLOCK_OUTPUT_SAMPLES = 10_000_000

# Full two-sided occupied bandwidth as a fraction of sample rate. After the
# production float32 coefficient conversion, the sampling-clock prototype is
# flat to within 0.05 dB through these ±0.35 edges and provides at least 80 dB
# rejection at a normalized frequency of 0.70.
SAMPLING_CLOCK_MAX_OCCUPIED_BANDWIDTH = 0.7


@dataclass(frozen=True)
class SamplingPositions:
    """Nominal and impaired sampling positions in polyphase units."""

    nominal_indices: np.ndarray
    nominal: np.ndarray
    actual: np.ndarray
    uprate: int

    @property
    def timing_error(self) -> np.ndarray:
        """Return actual-minus-nominal timing error in input-sample units."""
        return (self.actual - self.nominal) / self.uprate

    @property
    def nominal_input_samples(self) -> np.ndarray:
        """Return nominal positions in input-sample units."""
        return self.nominal / self.uprate

    @property
    def actual_input_samples(self) -> np.ndarray:
        """Return impaired positions in input-sample units."""
        return self.actual / self.uprate


@lru_cache(maxsize=1)
def torchsig_cache_version() -> str:
    """Return installed package version without importing torchsig."""
    try:
        return package_version("torchsig")
    except PackageNotFoundError:
        return "dev"


def slice_tail_to_length(input_signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Slices the tail of a signal

    Args:
        input_signal (np.ndarray): Input signal
        num_samples (int): Maximum number of samples for a signal

    Raises:
        ValueError: If signal is too short to be sliced

    Returns:
        np.ndarray: Signal with length sliced to `num_samples`
    """
    output_signal = copy(input_signal)

    # too many samples, requires slicing
    if len(output_signal) > num_samples:
        # slice off the tail
        output_signal = output_signal[0:num_samples]

    # too few samples, return error
    elif len(output_signal) < num_samples:
        raise ValueError("signal too short to be sliced")

    # else: valid length, do nothing

    return output_signal


def slice_head_tail_to_length(input_signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Slices the head and tail of a signal

    Args:
        input_signal (np.ndarray): Input signal
        num_samples (int): Maximum number of samples for a signal

    Raises:
        ValueError: If signal is too short to be sliced

    Returns:
        np.ndarray: Signal with length sliced to `num_samples`
    """
    output_signal = copy(input_signal)

    # too many samples, requires slicing
    if len(output_signal) > num_samples:
        num_extra_samples = len(output_signal) - num_samples
        subtract_off_begin = int(np.ceil(num_extra_samples / 2))
        subtract_off_end = int(np.floor(num_extra_samples / 2))

        # slice off the beginning
        output_signal = output_signal[subtract_off_begin:]

        if subtract_off_end > 0:
            # a check to avoid subtract_off_end=0 must be done  such that it will slice
            # signal down to an empty array
            output_signal = output_signal[:-subtract_off_end]
        # else: array proper length, do nothing

    # too few samples, return error
    elif len(output_signal) < num_samples:
        raise ValueError("signal too short to be sliced")

    # else: valid length, do nothing

    return output_signal


def pad_head_tail_to_length(input_signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Zero pads the head and tail of a signal

    Args:
        input_signal (np.ndarray): Input signal
        num_samples (int): Desired length of signal

    Raises:
        ValueError: If signal is too long to be padded

    Returns:
        np.ndarray: Signal with length padded to `num_samples`
    """
    output_signal = copy(input_signal)

    # signal is too short, so zero pad
    if len(output_signal) < num_samples:
        # zero-pad to proper length
        num_zeros = num_samples - len(output_signal)
        num_zeros_begin = int(np.ceil(num_zeros / 2))
        num_zeros_end = int(np.floor(num_zeros / 2))
        output_signal = np.concatenate((np.zeros(num_zeros_begin), output_signal, np.zeros(num_zeros_end)))

    # signal is too long, throw error
    elif len(output_signal) > num_samples:
        raise ValueError("signal is too long to be zero padded")

    # else: signal correct length, do nothing

    return output_signal


# apply an anti-aliasing filter to a signal which has aliased and wrapped around the
# -fs/2 or +fs/2 boundary due to upconversion
def upconversion_anti_aliasing_filter(
    input_signal: np.ndarray,
    center_freq: float,
    bandwidth: float,
    sample_rate: float,
    frequency_max: float,
    frequency_min: float,
):
    """Applies a BPF to avoid aliasing

    Upconversion of a signal away from baseband can force energy to alias around the
    -fs/2 or +fs/2 boundary, depending on the amount of sidelobes and the amount the
    signal has been frequency shifted by. The function checks the combination of the
    center frequency and bandwidth to see if any of the energy exceeds the limits
    specified by `frequency_max` and `frequency_min`, and if so, builds and applies
    the filter.

    Args:
        input_signal (np.ndarray): Input signal modulated to band-pass
        center_freq (float): Center frequency of the signal
        bandwidth (float): Bandwidth of the signal
        sample_rate (float): Sample rate of the signal
        frequency_max (float): The maximum frequency where energy content can reside
        frequency_min (float): The minimum frequency where energy content can reside

    Returns:
        np.ndarray: Anti-aliased signal
        float: Updated center frequency for the bounding box
        float: Updated bandwidth for the bounding box
    """
    # determine the boundaries for where the signal currently resides.
    # these values are used to determine if aliasing has occured
    upper_freq = upper_freq_from_center_freq_bandwidth(center_freq, bandwidth)
    lower_freq = lower_freq_from_center_freq_bandwidth(center_freq, bandwidth)

    # define the boundary for the upper and lower frequencies
    # upon which a BPF will be designed to limit aliasing
    upper_boundary = 0.99 * frequency_max
    lower_boundary = 0.99 * frequency_min

    # determine if aliasing has occured, and if so, in which direction
    if upper_freq > frequency_max:
        # params used in filtering
        sliced_upper_signal_edge = upper_boundary
        sliced_lower_signal_edge = lower_freq
        # params for bounding box
        box_upper_signal_edge = copy(frequency_max)
        box_lower_signal_edge = lower_freq
    elif lower_freq < frequency_min:
        # params used in filtering
        sliced_lower_signal_edge = lower_boundary
        sliced_upper_signal_edge = upper_freq
        # params for bounding box
        box_upper_signal_edge = upper_freq
        box_lower_signal_edge = copy(frequency_min)
    else:  # no aliasing occurs
        return input_signal

    # compute the bandwidth and center frequency of the non-aliased portion of the signal
    # to support the anti-aliasing filter design
    sliced_bandwidth = bandwidth_from_lower_upper_freq(sliced_lower_signal_edge, sliced_upper_signal_edge)
    sliced_center_freq = center_freq_from_lower_upper_freq(sliced_lower_signal_edge, sliced_upper_signal_edge)
    # compute center freq and bandwith to support bounding box. this is slightly wider than the
    # sliced numbers above because the box should run all the way to the boundary
    box_bandwidth = bandwidth_from_lower_upper_freq(box_lower_signal_edge, box_upper_signal_edge)
    box_center_freq = center_freq_from_lower_upper_freq(box_lower_signal_edge, box_upper_signal_edge)

    # map the bandwidth of the signal to the filter passband spec
    passband_edge = sliced_bandwidth / 2
    # derive the transition bandwidth to be some small proportion of the remaining bandwidth
    transition_bandwidth = ((sample_rate / 2) - passband_edge) / 64
    # calculate the filter cutoff
    cutoff = 0.999 * (passband_edge + (transition_bandwidth / 2))
    # design the LPF
    lpf_weights = low_pass(
        cutoff=cutoff,
        transition_bandwidth=transition_bandwidth,
        sample_rate=sample_rate,
    )
    # modulate the LPF to BPF
    num_lpf_weights = len(lpf_weights)
    n = np.arange(-int((num_lpf_weights - 1) / 2), int((num_lpf_weights - 1) / 2) + 1)
    bpf_weights = lpf_weights * np.exp(2j * np.pi * (sliced_center_freq / sample_rate) * n)
    # apply BPF
    output = convolve(input_signal, bpf_weights)

    # convert data type
    output = output.astype(TorchSigComplexDataType)

    return output, box_center_freq, box_bandwidth


def is_even(number):
    """Is the number even?

    Returns true if the number is even, false if the number is odd

    Args:
        number: Any number

    Returns:
        bool: Returns true if number is even, false if number is odd
    """
    return not np.mod(number, 2)


def is_odd(number):
    """Is the number odd?

    Returns true if the number is odd, false if the number is even

    Args:
        number: Any number

    Returns:
        bool: Returns true if number is odd, false if number is even
    """
    return not is_even(number)


def is_multiple_of_4(number):
    """Is the number a multiple of 4?

    Returns true if the number is a multiple of 4, false otherwise.
    A number os a multiple of 4 if both the number is even and the
    number divided by 2 is even.

    Args:
        number: Any number

    Returns:
        bool: Returns true if number is a multiple of 4, false otherwise
    """
    return is_even(number) and is_even(int(number / 2))


def interpolate_power_of_2_resampler(input_signal: np.ndarray, interpolation_rate: int) -> np.ndarray:
    """Applies power of 2 resampling

    Args:
        input_signal (np.ndarray): Input signal to be resampled
        interpolation_rate (_type_): Interpolate rate, must be greater than 0. For interpolation,
        interpolate_rate >= 2.

    Raises:
        ValueError: Throws error if the interpolation rate is not an integer
        ValueError: Throws error if the interpolation rate is not >= 2.
        ValueError: Throws error if the interpolation rate is not a power of 2.

    Returns:
        np.ndarray: Interpolated signal
    """
    # interpolation_rate must be an integer
    if not isinstance(interpolation_rate, int):
        raise TypeError("interpolation_rate: " + str(interpolation_rate) + ", must be an integer")

    # interpolation rate must be >= 2
    interpolate_rate_min = 2
    if interpolation_rate < interpolate_rate_min:
        raise ValueError("interpolation_rate: " + str(interpolation_rate) + ", must be >= 2")

    # interpolation_rate must be a power of 2
    if is_odd(interpolation_rate):
        raise ValueError("interpolation_rate: " + str(interpolation_rate) + ", must be power of 2")

    # determine how many 1;2 stages are needed
    num_stages = int(np.log2(interpolation_rate))

    # universal filter params
    attenuation_db = 120
    passband_percentage = 0.8  # the percent of bandwidth that the passband edge represents

    # sample buffer to be continually processed, perform a copy
    # as to not modifying the input variable by reference
    sample_buffer = copy(input_signal)

    # iterate through each stage
    for stage_number in range(num_stages):
        # design the interpolator filter for current stage
        weights = design_half_band_filter(stage_number, passband_percentage, attenuation_db)
        # scale by 2 to account maintain consistent power level through the 1:2 interpolation
        weights *= 2
        # apply 1:2 interpolate
        sample_buffer = sp.upfirdn(weights, sample_buffer, up=2, down=1)
        # discard transition samples due to filter
        discard_number = int((len(weights) - 1) / 2)
        sample_buffer = sample_buffer[discard_number : -discard_number + 1]

    return sample_buffer


def design_half_band_filter(stage_number: int = 0, passband_percentage: float = 0.8, attenuation_db: float = 120) -> np.ndarray:
    """Designs half band filter weights for dyadic resampling

    Implements the filter design for dyadic (power of 2) resampling, see fred
    harris, Multirate Signal Processing for Communication Systems, 2nd Edition,
    Chapter 8.7.

    The dyadic filter uses a series of stages, a multi-stage structure, to
    efficiently implement large resampling rates. For interpolation, each additional
    stage increases the resampling rate by a factor of 2, and therefore the
    signal bandwidth becomes a smaller relative proportion of the sample rate.
    Therefore, both the passband edge will be decreased for each successive stage,
    which also allows for the transition bandwidth to be increased for each successive
    stage, thereby also reducing the amount of computation needed.

    Args:
        stage_number (int, optional): Stage number in the cascade, must be greater than
            or equal to zero. Defaults to 0.
        passband_percentage (float, optional): The proportion of the available bandwidth
            used for the passband edge. The default of 0.8 translates into the passband
            edge being 80% of maximum passband of fs/4, or 0.8*fs/4.
        attenuation_db (float, optional): The sidelobe attenuation level, must be greater
            than zero. Defaults to 120.

    Raises:
        ValueError: Checks to ensure that the filter length has the appropriate length

    Returns:
        np.ndarray: Half band filter weights
    """
    sample_rate = 1
    cutoff = sample_rate / 4
    fpass = cutoff * passband_percentage / (2**stage_number)
    transition_bandwidth = 2 * (cutoff - fpass)

    # initial filter length estimation
    filter_length_estim = estimate_filter_length(transition_bandwidth, attenuation_db, sample_rate)

    # a properly sized half band filter will be such that filter_length_estim+1 is a multiple of 4
    filter_length_plus_1 = int(np.ceil((filter_length_estim + 1) / 4)) * 4
    filter_length = filter_length_plus_1 - 1

    # design the filter
    weights = sp.firwin(
        filter_length,
        cutoff,
        width=transition_bandwidth,
        scale=True,
        fs=sample_rate,
    )

    # find the index corresponding to the middle weight
    middle_weight_index = int(len(weights - 1) / 2)
    # compute the indices of zero weights to the left and right of the middle weight
    left_indices = np.arange(middle_weight_index - 2, 0, -2)
    right_indices = np.arange(middle_weight_index + 2, filter_length, 2)
    # replace the approximately-zero weights with literal zeros
    weights[left_indices] = 0
    weights[right_indices] = 0

    # check if filter_length+1 is multiple of 4
    if not is_multiple_of_4(filter_length + 1):
        raise ValueError("filter length: " + str(filter_length) + ", filter_length+1 must be an multiple of 4")

    return weights


def multistage_polyphase_resampler(input_signal: np.ndarray, resample_rate: float) -> np.ndarray:
    """Multi-stage polyphase filterbank-based resampling.

    If the resampling rate is 1.0, then nothing is done and then same input
    signal is returned. If the resampling rate is greater than 1, then it
    performs interpolation using `multistage_polyphase_interpolator`. If
    the resampling rate is less than 1, then it performs interpolation using
    `multistage_polyphase_decimator`.

    Args:
        input_signal (np.ndarray): The input signal to be resampled
        resample_rate (float): The resampling rate. Must be greater than 0.

    Returns:
        np.ndarray: The resampled signal
    """
    if resample_rate <= 0:
        raise ValueError(f"resample_rate must be greater than 0, got {resample_rate}")

    if resample_rate > 1:
        return multistage_polyphase_interpolator(input_signal, resample_rate)

    if resample_rate < 1:
        return multistage_polyphase_decimator(input_signal, 1 / resample_rate)

    return input_signal


def multistage_polyphase_resampler_actual_rate(resample_rate: float) -> float:
    """Return the effective rate selected by the multistage resampler."""
    if resample_rate <= 0:
        raise ValueError(f"resample_rate must be greater than 0, got {resample_rate}")

    if resample_rate > 1:
        integer_rate = int(resample_rate)
        fractional_rate = resample_rate / integer_rate

        if fractional_rate > 1:
            up_rate, down_rate = _polyphase_fractional_integer_rates(fractional_rate)
            fractional_rate = up_rate / down_rate

        return integer_rate * fractional_rate

    if resample_rate < 1:
        decimation_rate = 1 / resample_rate
        integer_rate = int(decimation_rate)
        fractional_rate = decimation_rate / integer_rate

        if fractional_rate > 1:
            requested_fractional_rate = 1 / fractional_rate
            up_rate, down_rate = _polyphase_fractional_integer_rates(requested_fractional_rate)
            actual_fractional_rate = up_rate / down_rate
        else:
            actual_fractional_rate = 1.0

        return actual_fractional_rate / integer_rate

    return 1.0


def multistage_polyphase_decimator(input_signal: np.ndarray, decimation_rate: float) -> np.ndarray:
    """Multi-stage polyphase filterbank-based decimation

    The decimation is applied with two possible stages. The first stage implements the
    an integer rate portion and the second stage implements the fractional rate portion.

    For example, a resampling rate of 0.4 is a decimation by 2.5. The decimation of 2.5
    is represented by an integer decimation of 2, and the fractional rate is therefore
    2.5/2 = 1.25. Therefore a decimation by 2 is applied followed by a decimation of 1.25.

    Args:
        input_signal (np.ndarray): The input signal
        decimation_rate (float): The decimation rate. Must be greater or equal to 1.

    Returns:
        np.ndarray: The decimated signal
    """
    # calculate the integer interpolation rate, will be implemented by one function
    decimation_integer_rate = int(decimation_rate)
    # calculate the fractional or remainder interpolation rate, implemented by a second function
    decimation_fractional_rate = decimation_rate / decimation_integer_rate

    # decimate by integer rate, if no integer decimation, pass through only
    decimation_integer_out = polyphase_decimator(input_signal, decimation_integer_rate) if decimation_integer_rate > 1 else input_signal
    # apply fractional rate resampling, if no resampling, pass through
    return polyphase_fractional_resampler(decimation_integer_out, 1 / decimation_fractional_rate) if decimation_fractional_rate > 1 else decimation_integer_out


def multistage_polyphase_interpolator(input_signal: np.ndarray, resample_rate_ideal: float) -> np.ndarray:
    """Multi-stage polyphase filterbank-based interpolation

    The interpolation is applied with two possible stages. The first stage implements the
    the fractional rate portion and the the second stage implements the integer rate portion.

    For example, a resampling rate of 2.5 is an interpolation of 2.5. The interpolation of 2.5
    is represented by an integer interpolation of 2, and the fractional rate is therefore
    2.5/2 = 1.25. Therefore an interpolation of of 1.25 is applied followed by an interpolation
    of 2.

    Args:
        input_signal (np.ndarray): The input signal
        decimation_rate (float): The interpolation rate. Must be greater or equal to 1.

    Returns:
        np.ndarray: The interpolated signal
    """
    # change variable name
    interpolation_rate = resample_rate_ideal
    # calculate the integer interpolation rate, will be implemented by one function
    interpolation_integer_rate = int(interpolation_rate)
    # calculate the fractional or remainder interpolation rate, implemented by a second function
    interpolation_fractional_rate = interpolation_rate / interpolation_integer_rate

    # interpolate by a fractional rate, if no rate change, just a pass through
    interpolate_fractional_out = polyphase_fractional_resampler(input_signal, interpolation_fractional_rate) if interpolation_fractional_rate > 1 else input_signal
    # interpolate by an integer rate, if no rate change, just a pass through
    return polyphase_integer_interpolator(interpolate_fractional_out, interpolation_integer_rate) if interpolation_integer_rate > 1 else interpolate_fractional_out


def _polyphase_fractional_integer_rates(fractional_rate: float) -> tuple[int, int]:
    """Map a requested fractional rate to the resampler's integer ratio."""
    up_rate = 10000
    down_rate = max(1, int(np.round(up_rate / fractional_rate)))
    return up_rate, down_rate


def polyphase_fractional_resampler(input_signal: np.ndarray, fractional_rate: float) -> np.ndarray:
    """Fractional rate polyphase resampler

    Implements a fractional rate resampler through the SciPy upfirdn() function
    with a large number of branches. A fixed "up" rate of 10,000 is used and the
    fractional rate then deterimes the "down" rate, such that up/down reasonably
    approximates the desired fractional resampling rate.

    Args:
        input_signal (np.ndarray): Input signal to be resampled
        fractional_rate (float): The fractional interpolation rate, must be greater than 0.

    Returns:
        np.ndarray: Resampled signal
    """
    # map the fractional part to an up and down rate
    up_rate, down_rate = _polyphase_fractional_integer_rates(fractional_rate)
    base_rate = up_rate

    # design the prototype filter
    filter_dtype = np.float32 if input_signal.dtype in (np.dtype(np.float32), np.dtype(np.complex64)) else np.float64
    prototype_filter = prototype_polyphase_filter_interpolation(base_rate, dtype=filter_dtype)
    filter_length = len(prototype_filter)
    taps_per_branch = (filter_length - 1) / base_rate

    # apply the interpolator
    fractional_interp_out = sp.upfirdn(prototype_filter, input_signal, up_rate, down_rate)

    # discard transition period at beginning and end
    total_subtract_off = taps_per_branch * fractional_rate
    subtract_begin = int(np.floor(total_subtract_off / 2))
    subtract_end = int(np.ceil(total_subtract_off / 2))

    return fractional_interp_out[subtract_begin:-subtract_end]


@lru_cache(maxsize=16)
def prototype_polyphase_filter_interpolation(num_branches: int, attenuation_db=120, dtype=np.float64) -> np.ndarray:
    """Designs polyphase filterbank weights for interpolation

    Args:
        num_branches (int): Number of branches in the polyphase filterbank.
        attenuation_db (int, optional): Sidelobe attenuation level in dB. Defaults to 120.

    Returns:
        np.ndarray: Filter weights
    """
    # design the prototype filter
    weights = _prototype_polyphase_filter_cached(num_branches, attenuation_db).astype(dtype, copy=True)
    # scale the weights for interpolation
    weights *= num_branches
    weights.setflags(write=False)
    return weights


@lru_cache(maxsize=16)
def prototype_polyphase_filter_decimation(num_branches: int, attenuation_db=120, dtype=np.float64) -> np.ndarray:
    """Designs polyphase filterbank weights for decimation

    Args:
        num_branches (int): Number of branches in the polyphase filterbank.
        attenuation_db (int, optional): Sidelobe attenuation level in dB. Defaults to 120.

    Returns:
        np.ndarray: Filter weights
    """
    # design the prototype filter
    weights = _prototype_polyphase_filter_cached(num_branches, attenuation_db).astype(dtype, copy=True)
    # scale the weights for decimation
    weights /= num_branches
    weights.setflags(write=False)
    return weights


@lru_cache(maxsize=8)
def _prototype_polyphase_filter_cached(num_branches: int, attenuation_db: float = 120) -> np.ndarray:
    """Load or design prototype weights and retain them in memory."""
    # design filter
    sample_rate = 1.0
    cutoff = sample_rate / (2 * num_branches)
    transition_bandwidth = sample_rate / (2 * num_branches)

    configured_cache = os.environ.get("TORCHSIG_CACHE_DIR")
    if configured_cache:
        cache_directory = Path(configured_cache).expanduser()
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        cache_directory = Path(os.environ["LOCALAPPDATA"]) / "torchsig"
    else:
        cache_directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "torchsig"

    pfb_weights_filename = f"torchsig_{torchsig_cache_version()}_pfb_weights_num_branches_{num_branches}_attenuation_db_{attenuation_db:0.0f}.npy"
    path_to_file = cache_directory / pfb_weights_filename

    regen_weights = False
    try:
        cache_directory.mkdir(parents=True, exist_ok=True)
        cache_available = True
    except OSError:
        cache_available = False

    if cache_available and path_to_file.is_file():
        # weight file exists
        try:
            filter_weights = np.load(path_to_file, allow_pickle=False)
        except (EOFError, OSError, ValueError):
            # failed to load weights, corrupted file?
            regen_weights = True
    else:
        regen_weights = True

    if regen_weights:
        # design prototype filter weights
        filter_weights = low_pass_iterative_design(cutoff, transition_bandwidth, sample_rate, attenuation_db)
        if cache_available:
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=cache_directory, prefix=f".{pfb_weights_filename}.", delete=False) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    np.save(temporary_file, filter_weights)
                    temporary_file.flush()
                    os.fsync(temporary_file.fileno())
                os.replace(temporary_path, path_to_file)  # noqa: PTH105 - explicitly atomic cache publication
            except OSError:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    return filter_weights


def prototype_polyphase_filter(num_branches: int, attenuation_db: float = 120) -> np.ndarray:
    """Design the prototype filter for a polyphase filter bank.

    Args:
        num_branches: Number of branches in the polyphase filterbank.
        attenuation_db: Sidelobe attenuation level. Defaults to 120.

    Returns:
        Independently mutable filter weights.
    """
    return _prototype_polyphase_filter_cached(num_branches, attenuation_db).copy()


def polyphase_integer_interpolator(input_signal: np.ndarray, interpolation_rate: int) -> np.ndarray:
    """Integer-rate polyphase filterbank-based interpolation

    Args:
        input_signal (np.ndarray): Input signal to be interpolated
        interpolation_rate (int): The interpolation rate

    Raises:
        ValueError: Throws an error if the right number of samples are not produced

    Returns:
        np.ndarray: Interpolated output signal
    """
    # update variable name
    num_branches = interpolation_rate

    # design the prototype polyphase filter
    filter_dtype = np.float32 if input_signal.dtype in (np.dtype(np.float32), np.dtype(np.complex64)) else np.float64
    interpolation_filter = prototype_polyphase_filter_interpolation(num_branches, dtype=filter_dtype)

    # apply interpolation
    interpolate_out = sp.upfirdn(interpolation_filter, input_signal, interpolation_rate, 1)

    # subtract off transition periods
    half_filter_length = int((len(interpolation_filter) - 1) / 2)
    if is_even(num_branches):
        subtract_off_begin = half_filter_length - int(num_branches / 2)
        subtract_off_end = half_filter_length - int(num_branches / 2) + 1
    else:
        subtract_off_begin = half_filter_length - int(np.floor(num_branches / 2))
        subtract_off_end = half_filter_length - int(np.ceil(num_branches / 2)) + 1

    interpolate_out = interpolate_out[subtract_off_begin:-subtract_off_end]

    # length check for even interpolation rates
    equal_lengths_boolean = len(interpolate_out) == int(num_branches * len(input_signal))
    # length check for odd interpolation rates
    lengths_off_by_one_boolean = len(interpolate_out) == int((num_branches * len(input_signal)) + 1)

    if not (equal_lengths_boolean or lengths_off_by_one_boolean):
        raise ValueError("polyphase_integer_interpolator() does not have proper number of samples")

    return interpolate_out


def polyphase_decimator(input_signal: np.ndarray, decimation_rate: int) -> np.ndarray:
    """Integer-rate polyphase filterbank-based decimation

    Args:
        input_signal (np.ndarray): Input signal to be decimated
        decimation_rate (int): The decimation rate

    Raises:
        ValueError: Throws an error if the right number of samples are not produced

    Returns:
        np.ndarray: Decimated output signal
    """
    # update variable name
    num_branches = decimation_rate

    # design the prototype polyphase filter
    filter_dtype = np.float32 if input_signal.dtype in (np.dtype(np.float32), np.dtype(np.complex64)) else np.float64
    decimation_filter = prototype_polyphase_filter_decimation(num_branches, dtype=filter_dtype)

    # apply interpolation
    decimate_out = sp.upfirdn(decimation_filter, input_signal, 1, decimation_rate)

    # subtract off transition periods
    half_filter_length = (len(decimation_filter) - 1) / 2

    if is_even(num_branches):
        subtract_off_begin = int(np.floor(half_filter_length / decimation_rate))
        subtract_off_end = int(np.ceil(half_filter_length / decimation_rate))
    else:
        subtract_off_begin = int(np.floor(half_filter_length / decimation_rate))
        subtract_off_end = int(np.ceil(half_filter_length / decimation_rate)) + 1

    decimate_out = decimate_out[subtract_off_begin:-subtract_off_end]

    # length checks, have to account the ceil() and floor() round-off
    fractional_length = len(input_signal) / num_branches
    length_floor_boolean = len(decimate_out) == int(np.floor(fractional_length))
    length_ceil_boolean = len(decimate_out) == int(np.ceil(fractional_length))

    length_off_by_one_floor_boolean = len(decimate_out) == int(np.floor(fractional_length) - 1)
    length_off_by_one_ceil_boolean = len(decimate_out) == int(np.ceil(fractional_length) - 1)

    if not (length_floor_boolean or length_ceil_boolean or length_off_by_one_floor_boolean or length_off_by_one_ceil_boolean):
        raise ValueError("polyphase_decimator() does not have proper number of samples")

    return decimate_out


def partition_polyphase(h: np.ndarray, up_rate: int, taps_per_phase: int) -> np.ndarray:
    """Partitions filter coefficients into a polyphase filter bank.

    Args:
        h: Filter coefficients (1D array of floats)
        up_rate: Upsampling factor (integer)
        taps_per_phase: Number of taps per phase (integer)

    Returns:
        2D array representing the polyphase filter bank
    """
    total_taps = up_rate * taps_per_phase
    padded_taps = np.zeros(total_taps, dtype=TorchSigRealDataType)
    copied_taps = min(len(h), total_taps)
    padded_taps[:copied_taps] = h[:copied_taps]
    return np.ascontiguousarray(padded_taps.reshape(taps_per_phase, up_rate).T * up_rate)


def polyphase_resample_at_positions(
    h: np.ndarray,
    x: np.ndarray,
    uprate: int,
    positions: np.ndarray,
) -> np.ndarray:
    """Resample a complex signal at specified polyphase positions.

    Args:
        h: Polyphase interpolation filter coefficients.
        x: Input complex IQ samples.
        uprate: Number of polyphase filter phases.
        positions: One-dimensional array of sampling positions in
            polyphase units. Positions must be finite and within the
            valid padded-input range.

    Returns:
        Interpolated complex IQ samples, one per sampling position.
    """
    if not isinstance(uprate, (int, np.integer)) or uprate <= 0:
        raise ValueError("uprate must be a positive integer")

    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 1:
        raise ValueError("positions must be one-dimensional")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must be finite")

    taps_per_phase = int(np.ceil(len(h) / uprate))
    h_pfb = partition_polyphase(h, uprate, taps_per_phase)

    # Preserve the original zero-padding and dtype.
    padded_len = len(x) + 2 * taps_per_phase - 1
    input_padded = np.zeros(
        padded_len,
        dtype=TorchSigComplexDataType,
    )
    input_start = taps_per_phase - 1
    input_end = input_start + len(x)
    input_padded[input_start:input_end] = x

    max_input_idx = len(input_padded) - taps_per_phase
    max_sample_position = max_input_idx * uprate + (uprate - 1)

    if np.any(positions < 0.0) or np.any(positions > max_sample_position):
        raise ValueError("positions must be within the valid input range")

    if not len(positions):
        return np.empty(0, dtype=TorchSigComplexDataType)

    input_indices = np.floor_divide(positions, uprate).astype(np.int64)
    phase_positions = positions - input_indices * uprate
    phases = np.floor(phase_positions).astype(np.int64)
    fractions = phase_positions - phases
    windows = np.lib.stride_tricks.sliding_window_view(input_padded, taps_per_phase)
    delayed = windows[input_indices, ::-1]
    first = np.sum(h_pfb[phases] * delayed, axis=1)

    next_phases = phases + 1
    carry = next_phases == uprate
    next_phases[carry] = 0
    next_input_indices = input_indices + carry
    # A carried position beyond the final window can only have zero fraction,
    # so clipping is safe and avoids materializing an unused invalid window.
    next_input_indices = np.minimum(next_input_indices, max_input_idx)
    next_delayed = windows[next_input_indices, ::-1]
    second = np.sum(h_pfb[next_phases] * next_delayed, axis=1)
    output = first + fractions * (second - first)
    return output.astype(TorchSigComplexDataType, copy=False)


def generate_sampling_positions(
    num_input_samples: int,
    taps_per_phase: int,
    uprate: int,
    drate: float,
    jitter_ppm: float,
    drift_ppm: float,
    rng: np.random.Generator | None = None,
    initial_phase: float = 0.0,
    jitter_model: JitterModel = "independent",
    jitter_alpha: float = 0.9,
    drift_model: DriftModel = "constant",
    drift_rate_ppm_per_sec: float = 0.0,
    drift_noise_ppm_per_sqrt_sec: float = 0.0,
    sample_rate_hz: float = 1.0,
) -> SamplingPositions:
    """Generate nominal and impaired polyphase sampling positions.

    Independent and AR(1) jitter are absolute timing errors; period jitter is
    accumulated from independent sampling-period errors. Drift ppm values are
    fractional *sampling-period* errors: positive values advance input
    positions faster (a slower sampling clock). ``drift_ppm`` is the signed
    initial error. Linear drift is measured in ppm/second and random-walk
    innovations in ppm/sqrt(second), using one output-sample period as the
    physical-time step.

    Positions outside the padded-input bounds are omitted, while
    ``nominal_indices`` records which nominal outputs remain. Every
    instantaneous sampling-period increment must be finite and positive;
    invalid clock trajectories raise ``ValueError`` before position filtering
    or interpolation.
    """
    if not isinstance(num_input_samples, (int, np.integer)) or num_input_samples < 0:
        raise ValueError("num_input_samples must be a nonnegative integer")
    if not isinstance(taps_per_phase, (int, np.integer)) or taps_per_phase <= 0:
        raise ValueError("taps_per_phase must be a positive integer")
    if not isinstance(uprate, (int, np.integer)) or uprate <= 0:
        raise ValueError("uprate must be a positive integer")
    if not np.isfinite(drate) or drate <= 0.0:
        raise ValueError("drate must be finite and positive")
    if not np.isfinite(jitter_ppm) or jitter_ppm < 0.0:
        raise ValueError("jitter_ppm must be finite and nonnegative")
    if not np.isfinite(drift_ppm):
        raise ValueError("drift_ppm must be finite")
    if drift_model not in {"constant", "linear", "random_walk"}:
        raise ValueError("drift_model must be 'constant', 'linear', or 'random_walk'")
    if not np.isfinite(drift_rate_ppm_per_sec):
        raise ValueError("drift_rate_ppm_per_sec must be finite")
    if not np.isfinite(drift_noise_ppm_per_sqrt_sec) or drift_noise_ppm_per_sqrt_sec < 0.0:
        raise ValueError("drift_noise_ppm_per_sqrt_sec must be finite and nonnegative")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be finite and positive")
    if not np.isfinite(initial_phase) or not 0.0 <= initial_phase < 1.0:
        raise ValueError("initial_phase must be finite and in the interval [0, 1)")
    if jitter_model not in {"independent", "period", "ar1"}:
        raise ValueError("jitter_model must be 'independent', 'period', or 'ar1'")
    if not np.isfinite(jitter_alpha) or abs(jitter_alpha) >= 1.0:
        raise ValueError("jitter_alpha must be finite and have absolute value less than 1")

    drift_ratio = 1.0 + drift_ppm * 1e-6
    if not np.isfinite(drift_ratio) or drift_ratio <= 0.0:
        raise ValueError("drift_ppm produces a nonfinite or nonpositive sampling-position increment")

    padded_len = num_input_samples + 2 * taps_per_phase - 1
    max_input_idx = padded_len - taps_per_phase
    max_position = max_input_idx * uprate + (uprate - 1)
    first_position = uprate / drate + initial_phase * uprate
    with np.errstate(over="ignore", invalid="ignore"):
        count_increment = np.float64(drate) * drift_ratio if drift_model == "constant" else drate
    if not np.isfinite(count_increment) or count_increment <= 0.0:
        raise ValueError("drift_ppm produces a nonfinite or nonpositive sampling-position increment")
    count = 0 if first_position > max_position else int(np.floor((max_position - first_position) / count_increment)) + 1
    if count > _MAX_SAMPLING_CLOCK_OUTPUT_SAMPLES:
        raise RuntimeError("sampling clock output capacity exhausted")

    nominal_all = first_position + np.arange(count, dtype=np.float64) * drate
    generator = np.random.default_rng() if rng is None else rng
    # Jitter is specified in input-sample periods and converted to the
    # polyphase units used by the interpolator.
    jitter_std = jitter_ppm * 1e-6 * uprate
    drift_std = drift_noise_ppm_per_sqrt_sec * 1e-6 / np.sqrt(sample_rate_hz)
    stochastic_drift = drift_model == "random_walk" and drift_std != 0.0
    if jitter_std == 0.0 and not stochastic_drift:
        jitter_innovations = np.zeros(count, dtype=np.float64)
        drift_innovations = np.zeros(count, dtype=np.float64)
    elif isinstance(generator, np.random.Generator):
        if stochastic_drift:
            innovations = generator.normal(0.0, 1.0, (count, 2))
            jitter_innovations = innovations[:, 0] * jitter_std
            drift_innovations = innovations[:, 1] * drift_std
        else:
            jitter_innovations = generator.normal(0.0, jitter_std, count)
            drift_innovations = np.zeros(count, dtype=np.float64)
    else:
        # Support generator-like test doubles that only implement scalar draws.
        jitter_innovations = np.empty(count, dtype=np.float64)
        drift_innovations = np.empty(count, dtype=np.float64)
        for idx in range(count):
            jitter_innovations[idx] = generator.normal(0.0, jitter_std)
            drift_innovations[idx] = generator.normal(0.0, drift_std) if stochastic_drift else 0.0

    if jitter_model == "independent":
        jitter_error = jitter_innovations
    elif jitter_model == "period":
        jitter_error = np.cumsum(jitter_innovations)
    else:
        jitter_error = np.empty(count, dtype=np.float64)
        if count:
            jitter_error[0] = jitter_innovations[0]
        innovation_scale = np.sqrt(1.0 - jitter_alpha**2)
        for idx in range(1, count):
            jitter_error[idx] = jitter_alpha * jitter_error[idx - 1] + innovation_scale * jitter_innovations[idx]

    elapsed_steps = np.arange(count, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        period_error = np.full(count, drift_ppm * 1e-6, dtype=np.float64)
        if drift_model == "linear":
            period_error += drift_rate_ppm_per_sec * 1e-6 * elapsed_steps / sample_rate_hz
        elif drift_model == "random_walk" and count > 1:
            period_error[1:] += np.cumsum(drift_innovations[:-1])
        sampling_periods = drate * (1.0 + period_error)
    if np.any(~np.isfinite(sampling_periods)) or np.any(sampling_periods <= 0.0):
        raise ValueError("sampling-clock trajectory has a nonfinite or nonpositive sampling-position increment")

    drift_error = np.zeros(count, dtype=np.float64)
    if count > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            drift_error[1:] = drate * np.cumsum(period_error[:-1])
    actual_all = nominal_all + jitter_error + drift_error
    if np.any(~np.isfinite(actual_all)):
        raise ValueError("sampling-clock trajectory produces nonfinite sample positions")

    valid = (actual_all >= 0.0) & (actual_all <= max_position)
    return SamplingPositions(
        nominal_indices=np.flatnonzero(valid),
        nominal=nominal_all[valid],
        actual=actual_all[valid],
        uprate=int(uprate),
    )


def sampling_clock_impairments(
    h: np.ndarray,
    x: np.ndarray,
    uprate: int,
    drate: float,
    jitter_ppm: float,
    drift_ppm: float,
    rng: np.random.Generator | None = None,
    initial_phase: float = 0.0,
    jitter_model: JitterModel = "independent",
    jitter_alpha: float = 0.9,
    drift_model: DriftModel = "constant",
    drift_rate_ppm_per_sec: float = 0.0,
    drift_noise_ppm_per_sqrt_sec: float = 0.0,
    sample_rate_hz: float = 1.0,
    return_nominal_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Apply sampling-clock jitter and drift using polyphase filtering.

    This function generates sampling positions with clock impairments
    and delegates interpolation to polyphase_resample_at_positions().

    Args:
        h: Filter coefficients (1D array of floats).
        x: Input signal (1D array of complex numbers).
        uprate: Upsampling factor (positive integer).
        drate: Downsampling factor (positive float).
        jitter_ppm: Jitter in parts per million.
        drift_ppm: Signed initial sampling-period error in parts per million.
        rng: Random number generator. Defaults to
            ``np.random.default_rng()``.
        initial_phase: Initial sampling phase in input-sample periods.
            Must be in the half-open interval ``[0, 1)``.
        jitter_model: Jitter process: ``"independent"``, ``"period"``, or
            ``"ar1"``. Defaults to independent absolute timing jitter.
        jitter_alpha: AR(1) coefficient, with absolute value less than one.
        drift_model: ``"constant"``, ``"linear"``, or ``"random_walk"``.
        drift_rate_ppm_per_sec: Linear period-error change in ppm/second.
        drift_noise_ppm_per_sqrt_sec: Random-walk period-error innovation
            strength in ppm/sqrt(second).
        sample_rate_hz: Physical output sampling rate used for drift time scaling.
        return_nominal_indices: Return the retained nominal sampling indices
            with the output. Defaults to False for backward compatibility.

    Returns:
        Output signal with clock impairments, or an ``(output,
        nominal_indices)`` tuple when ``return_nominal_indices`` is true.
    """
    if not isinstance(uprate, (int, np.integer)) or uprate <= 0:
        raise ValueError("uprate must be a positive integer")
    taps_per_phase = int(np.ceil(len(h) / uprate))
    positions = generate_sampling_positions(
        num_input_samples=len(x),
        taps_per_phase=taps_per_phase,
        uprate=uprate,
        drate=drate,
        jitter_ppm=jitter_ppm,
        drift_ppm=drift_ppm,
        rng=rng,
        initial_phase=initial_phase,
        jitter_model=jitter_model,
        jitter_alpha=jitter_alpha,
        drift_model=drift_model,
        drift_rate_ppm_per_sec=drift_rate_ppm_per_sec,
        drift_noise_ppm_per_sqrt_sec=drift_noise_ppm_per_sqrt_sec,
        sample_rate_hz=sample_rate_hz,
    )

    output = polyphase_resample_at_positions(
        h=h,
        x=x,
        uprate=uprate,
        positions=positions.actual,
    )
    if return_nominal_indices:
        return output, positions.nominal_indices
    return output


def upsample(signal: np.ndarray, rate: int) -> np.ndarray:
    """Upsamples a signal

    Upsamples a signal by insertion of zeros. Ex: upsample by
    2 produces: sample, 0, sample, 0, sample 0, etc., and
    upsample by 3 produces sample, 0, 0, sample, 0, 0, etc.

    Args:
        signal (np.ndarray): The input signal
        rate (int): The upsampling rate, must be > 1

    Raises:
        ValueError: Throws an error when the rate is less or equal to 1
        ValueError: Throws an error when the rate is not an integer

    Returns:
        np.ndarray: The upsampled signal
    """
    if rate <= 1:
        raise ValueError("rate for upsample() must be > 1")
    if not isinstance(rate, int):
        raise TypeError("rate for upsample() must be an integer")

    # check if array is either real or complex
    is_real = np.isrealobj(signal)
    is_complex = np.iscomplexobj(signal)

    # set up variable to establish proper data type for return array
    dtype = float
    if is_real:
        dtype = float
    elif is_complex:
        dtype = complex

    # create the upsampled signal
    signal_upsampled = np.zeros(rate * len(signal), dtype=dtype)
    signal_upsampled[::rate] = signal

    return signal_upsampled


def center_freq_from_lower_upper_freq(lower_freq: float, upper_freq: float) -> float:
    """Calculates center frequency from lower frequency and upper frequency

    Args:
        lower_freq (float): The lower frequency corresponding to the 3 dB bandwidth of the signal
        upper_freq (float): The upper frequency corresponding to the 3 dB bandwidth of the signal

    Returns:
        float: The center frequency
    """
    return (lower_freq + upper_freq) / 2


def bandwidth_from_lower_upper_freq(lower_freq: float, upper_freq: float) -> float:
    """Calculates bandwidth from lower frequency and upper frequency

    Args:
        lower_freq (float): The lower frequency corresponding to the 3 dB bandwidth of the signal
        upper_freq (float): The upper frequency corresponding to the 3 dB bandwidth of the signal

    Returns:
        float: The bandwidth
    """
    return upper_freq - lower_freq


def lower_freq_from_center_freq_bandwidth(center_freq: float, bandwidth: float) -> float:
    """Calculates the lower frequency from center frequency and bandwidth

    Args:
        center_freq (float): The center frequency of the signal
        bandwidth (float): The bandwidth of the signal

    Returns:
        float: The lower frequency
    """
    return center_freq - (bandwidth / 2)


def upper_freq_from_center_freq_bandwidth(center_freq: float, bandwidth: float) -> float:
    """Calculates upper frequency from center frequency and bandwidth

    Args:
        center_freq (float): The center frequency of the signal
        bandwidth (float): The bandwidth of the signal

    Returns:
        float: The upper frequency
    """
    return center_freq + (bandwidth / 2)


def frequency_shift(signal: np.ndarray, frequency: float, sample_rate: float) -> np.ndarray:
    """Performs a frequency shift

    Args:
        signal (np.ndarray): Input signal
        frequency (float): The frequency to shift by. Must have the same units
            as `sample_rate`.
        sample_rate (float): The sample rate of the signal. Must have the same
            units as `frequency`.

    Returns:
        np.ndarray: The frequency shifted signal
    """
    # build mixer
    mixer = np.exp(2j * np.pi * (frequency / sample_rate) * np.arange(0, len(signal))).astype(TorchSigComplexDataType)
    return signal * mixer


def time_varying_frequency_shift(
    signal: np.ndarray,
    frequencies: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Apply a phase-continuous, per-sample frequency shift to complex IQ.

    The output is ``signal[n] * exp(1j * phase[n])``, where ``phase[0]`` is
    zero and ``phase[n] = 2*pi/sample_rate * sum(frequencies[:n])``. Thus,
    ``frequencies[n]`` is the phase increment from output sample ``n`` to
    sample ``n + 1``; the final frequency value has no successor for a
    finite-length waveform but is retained to keep one value per IQ sample.

    Args:
        signal: One-dimensional complex IQ waveform.
        frequencies: One-dimensional frequency offsets in Hz, one per sample.
        sample_rate: Sample rate in Hz.

    Returns:
        Frequency-shifted IQ with the input shape and dtype.

    Raises:
        TypeError: If ``signal`` is not complex-valued.
        ValueError: If an input is not one-dimensional, array lengths differ,
            the sample rate is not positive and finite, or an offset is not
            finite.
    """
    data = np.asarray(signal)
    offsets = np.asarray(frequencies)
    if data.ndim != 1:
        raise ValueError(f"signal must be one dimensional, got shape {data.shape}")
    if not np.issubdtype(data.dtype, np.complexfloating):
        raise TypeError("signal must contain complex IQ samples")
    if offsets.ndim != 1:
        raise ValueError(f"frequencies must be one dimensional, got shape {offsets.shape}")
    if len(offsets) != len(data):
        raise ValueError("frequencies must have one value per signal sample")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be positive and finite")
    if not np.all(np.isfinite(offsets)):
        raise ValueError("frequencies must contain only finite values")
    if not len(data):
        return data.copy()

    phase = np.zeros(len(data), dtype=np.float64)
    np.cumsum(offsets[:-1], dtype=np.float64, out=phase[1:])
    phase *= 2 * np.pi / sample_rate
    mixer = np.exp(1j * phase).astype(data.dtype, copy=False)
    return (data * mixer).astype(data.dtype, copy=False)


def frequency_hopping_offsets(
    num_samples: int,
    frequency_span: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate equal-interval, piecewise-constant frequency offsets.

    One hop is used for a one-sample waveform. Otherwise, the hop count is
    drawn uniformly from 2 through ``min(16, num_samples)`` and hop frequencies
    are drawn uniformly from ``[-frequency_span / 2, frequency_span / 2)``.

    Args:
        num_samples: Number of offsets to generate.
        frequency_span: Full frequency-offset span in Hz.
        rng: NumPy random generator.

    Returns:
        Float64 frequency offsets with one value per sample.

    Raises:
        ValueError: If the sample count or frequency span is invalid.
    """
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if not np.isfinite(frequency_span) or frequency_span <= 0:
        raise ValueError("frequency_span must be positive and finite")

    max_hops = min(16, num_samples)
    min_hops = min(2, max_hops)
    num_hops = int(rng.integers(min_hops, max_hops + 1))
    hop_frequencies = rng.uniform(-frequency_span / 2, frequency_span / 2, size=num_hops)
    hop_index = np.minimum(
        np.arange(num_samples) * num_hops // num_samples,
        num_hops - 1,
    )
    return hop_frequencies[hop_index]


def compute_spectrogram(iq_samples: np.ndarray, fft_size: int, fft_stride: int, *, return_db: bool = True) -> np.ndarray:
    """Compute a power spectrogram in image row order, in dB by default.

    Output shape is ``(fft_size, num_frames)`` with ``num_frames =
    1 + (num_samples - fft_size) // fft_stride``, where ``num_samples`` is the
    input length after any zero padding. Trailing samples that do not fill a
    complete frame are discarded.

    Axis 0 is frequency, ordered from highest to lowest so that row 0 is the top
    of the rendered image, matching waterfall-display convention and raster
    image convention (``imshow`` with ``origin='upper'``, PNG encoding, and
    top-left-origin bounding box formats). For a sample rate ``fs``::

        f[row] = (fft_size // 2 - 1 - row) * fs / fft_size

    so row 0 holds ``+fs/2 - fs/fft_size`` and row ``fft_size - 1`` holds
    ``-fs/2``. This is the raw FFT ordering after ``fftshift`` followed by a
    reversal.

    Axis 1 is time. Column ``j`` covers input samples
    ``[j * fft_stride, j * fft_stride + fft_size)``; ``center=False``: no
    edge padding is inserted, so column index maps linearly to sample index with
    no offset.

    The dB output is floored 100 dB below the peak bin. No window or
    length normalization is applied, so absolute levels are not comparable
    across different values of ``fft_size``; only relative levels within one
    spectrogram are meaningful.

    Args:
        iq_samples (np.ndarray): One-dimensional complex input signal. Zero
            padded at the end if shorter than ``fft_size``.
        fft_size (int): The size of the FFT in number of bins.
        fft_stride (int): The stride is the amount by which the input sample
            pointer increases for each FFT. When fft_stride=fft_size, then there is
            no overlap of input samples in successive FFTs. Note: permits strides
            larger than fft_size for data subset sampling.
        return_db: Return floored dB values if true, or raw linear power if false.

    Raises:
        ValueError: If ``fft_size`` is not positive. If ``fft_stride`` is not
            positive. If ``iq_samples`` is not one dimensional.

    Returns:
        np.ndarray: Array of shape ``(fft_size, num_frames)`` of spectrogram
        values in the requested units, with descending frequency along axis 0.
    """
    # argument error handling
    if fft_size <= 0:
        raise ValueError(f"fft_size must be positive, got fft_size={fft_size}.")

    if fft_stride <= 0:
        raise ValueError(f"fft_stride must be positive, got fft_stride={fft_stride}.")

    # input complex IQ values
    samples = np.asarray(iq_samples, dtype=TorchSigComplexDataType)

    if samples.ndim != 1:
        raise ValueError(f"iq_samples must be one dimensional, got shape {samples.shape}.")

    # input signal is too short and needs to be zero-padded
    if samples.size < fft_size:
        zero_padding = np.zeros(fft_size - samples.size, dtype=TorchSigComplexDataType)
        samples = np.concatenate((samples, zero_padding))

    # get reference to spectrogram function
    spectrogram_function = torchaudio.transforms.Spectrogram(
        n_fft=fft_size,
        window_fn=torch.blackman_window,  # preference dynamic range over resolution
        win_length=fft_size,
        hop_length=fft_stride,
        center=False,
        onesided=False,  # complex
        power=2,  # power
    )

    # compute the spectrogram (STFT) in linear units
    # linear power, shape (fft_size, num_frames), raw FFT bin order:
    # DC first, ascending positive bins, then negative bins wrapped to the end
    spectrogram_linear = spectrogram_function(torch.from_numpy(samples))

    # unwrap frequency to ascending order, -fs/2 ... +fs/2 - fs/fft_size
    spectrogram_linear = torch.fft.fftshift(spectrogram_linear, dim=0)

    # flip to descending order so row 0 is the top of the image
    spectrogram_linear = torch.flip(spectrogram_linear, dims=(0,))

    power = spectrogram_linear.numpy()
    return _power_to_db(power) if return_db else power


def _power_to_db(power: np.ndarray) -> np.ndarray:
    """Convert linear power to display dB with the peak-relative floor."""
    # dB scaling with -100 dB floor
    peak = power.max()
    floor = peak * _POWER_FLOOR_RATIO if peak > 0 else np.finfo(power.dtype).tiny
    return 10.0 * np.log10(np.maximum(power, floor))


def estimate_tone_bandwidth(num_samples: int, sample_rate: float):
    """Estimate the bandwidth of a tone

    The bandwidth of a tone is completely defined by the number
    of samples in the time-series.

    Args:
        num_samples (int): The length of the tone in samples.
        sample_rate (float): The sample rate associated with the tone.

    Returns:
        np.ndarray: Bandwidth estimate of the tone

    """
    return sample_rate / num_samples


def convolve(signal: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Wrapper function to implement convolution()

    A wrapped version of SciPy's convolve(), which discards trasition regions
    resulting from the convolution process.

    Args:
        signal (np.ndarray): The input signal
        taps (np.ndarray): The filter weights

    Returns:
        np.ndarray: The convolution output
    """
    two_tap_filter_length = 2
    filtered = sp.convolve(signal, taps, mode="full")
    if len(taps) == two_tap_filter_length:
        return filtered[1:]
    if is_even(len(taps)):  # even-length filter
        slice_length = int(len(taps) / 2)
        return filtered[slice_length : -slice_length + 1]

    # odd-length filter
    slice_length = int((len(taps) - 1) / 2)
    return filtered[slice_length:-slice_length]


def low_pass(
    cutoff: float,
    transition_bandwidth: float,
    sample_rate: float,
    attenuation_db: float = 120,
) -> np.ndarray:
    """Low-pass filter design

    Args:
        cutoff (float): The filter cutoff, 0 < `cutoff` < sample_rate/2. Must
            be in the same units as `sample_rate`.
        transition_bandwidth (float): The transition bandwidth of the filter,
            0 < `transition_bandwidth` < `sample_rate`/2. Must be in the same units
            as `sample_rate`.
        sample_rate (float): The sampling rate associated with the filter design.
        attenuation_db (float, optional): Sidelobe attenuation level. Defaults to 120.

    Returns:
        np.ndarray: Filter weights
    """
    num_taps = estimate_filter_length(transition_bandwidth, attenuation_db, sample_rate)
    return sp.firwin(
        num_taps,
        cutoff,
        width=transition_bandwidth,
        scale=True,
        fs=sample_rate,
    )


def estimate_filter_length(transition_bandwidth: float, attenuation_db: float, sample_rate: float) -> int:
    """Estimates FIR filter length

    Estimate the length of an FIR filter using fred harris' approximation,
    Multirate Signal Processing for Communication Systems, Second Edition, p.59.

    Args:
        transition_bandwidth (float): The transition bandwidth of the filter,
            0 < `transition_bandwidth` < sample_rate/2.
        attenuation_db (float): Sidelobe attenuation level in dB.
        sample_rate (float): The sampling rate associated with the filter design.

    Returns:
        int: The estimated filter length
    """
    filter_length = int(np.round((sample_rate / transition_bandwidth) * (attenuation_db / 22)))

    # odd-length filters are desirable because they do not introduce a half-sample delay
    if np.equal(np.mod(filter_length, 2), 0):
        filter_length += 1

    return filter_length


def srrc_taps(iq_samples_per_symbol: int, filter_span_in_symbols: int, alpha: float = 0.35) -> np.ndarray:
    """Designs square-root raised cosine (SRRC) pulse shaping filter

    Args:
        iq_samples_per_symbol (int): The samples-per-symbol (SPS) of the underlying modulation,
            equivalent to the oversampling rate.
        filter_span_in_symbols (int): The filter span in number of symbols.
        alpha (float, optional): The alpha roll-off value of the pulse shaping filter, which
            is the amount of excess bandwidth. Defaults to 0.35.

    Returns:
        np.ndarray: SRRC filter weights
    """
    m = filter_span_in_symbols
    n_s = float(iq_samples_per_symbol)
    n = np.arange(-m * n_s, m * n_s + 1)
    taps = np.zeros(int(2 * m * n_s + 1))
    for i in range(int(2 * m * n_s + 1)):
        # handle the discontinuity at t=+-n_s/(4*alpha)
        if n[i] * 4 * alpha == n_s or n[i] * 4 * alpha == -n_s:
            taps[i] = (
                1
                / 2.0
                * (
                    (1 + alpha) * np.sin((1 + alpha) * np.pi / (4.0 * alpha))
                    - (1 - alpha) * np.cos((1 - alpha) * np.pi / (4.0 * alpha))
                    + (4 * alpha) / np.pi * np.sin((1 - alpha) * np.pi / (4.0 * alpha))
                )
            )
        else:
            taps[i] = 4 * alpha / (np.pi * (1 - 16 * alpha**2 * (n[i] / n_s) ** 2))
            taps[i] = taps[i] * (np.cos((1 + alpha) * np.pi * n[i] / n_s) + np.sinc((1 - alpha) * n[i] / n_s) * (1 - alpha) * np.pi / (4.0 * alpha))
    return taps


def gaussian_taps(samples_per_symbol: int, bt: float = 0.35) -> np.ndarray:
    """Designs Gaussian filter weights

    Args:
        samples_per_symbol (int): Samples-per-symbol (SPS) for the underlying
            modulation, equivalent to the oversampling rate.
        bt (float, optional): Time-bandwidth product. Defaults to 0.35.

    Returns:
        np.ndarray: Gaussian filter weights
    """
    m = 4  # filter span in symbols
    n = np.arange(-m * samples_per_symbol, m * samples_per_symbol + 1)
    p = np.exp(-2 * np.pi**2 * bt**2 / np.log(2) * (n / float(samples_per_symbol)) ** 2)

    return p / np.sum(p)


def low_pass_iterative_design(
    cutoff: float,
    transition_bandwidth: float,
    sample_rate: float,
    desired_attenuation_db: float = 120,
) -> np.ndarray:
    """Iteratively designs a low-pass filter using the window method, adjusting the filter length
    to meet the desired stopband attenuation.

    The filter design process starts with an initial filter design, and then iteratively increases
    the filter length based on the measured stopband attenuation. This process continues until
    the desired stopband attenuation is achieved or the maximum number of iterations is reached.

    Args:
        cutoff (float): The cutoff frequency of the low-pass filter (in Hz).
        transition_bandwidth (float): The transition bandwidth of the filter (in Hz).
        sample_rate (float): The sample rate of the system (in Hz).
        desired_attenuation_db (float, optional): The desired stopband attenuation in decibels (dB).
                                                  Defaults to 120 dB.

    Returns:
        np.ndarray: The designed low-pass filter coefficients.

    Raises:
        Warning: If the filter design process exceeds the maximum number of iterations,
                a warning is raised and the initial filter design is returned.

    Notes:
        The iterative design process adjusts the filter length based on the ratio of
        desired and measured stopband attenuation. If the process doesn't converge
        within a reasonable number of iterations, the initial design is returned.
    """
    # estimate the filter length
    filter_length = estimate_filter_length(transition_bandwidth, desired_attenuation_db, sample_rate)

    # initialize design counter
    iterations = 0

    # maximum number of designs, avoids an infinite loop.
    max_iterations = 2 * filter_length

    while True:
        # design the filter
        lpf = sp.firwin(
            filter_length,
            cutoff,
            width=transition_bandwidth,
            scale=True,
            fs=sample_rate,
        )

        # get FFT of filter from 0 to fs/2
        fft_size = 4096
        fft_linear = np.abs(np.fft.fftshift(np.fft.fft(lpf, fft_size * 2)))
        fft_linear[np.where(np.equal(fft_linear, 0))[0]] = 1e-15  # replace all zeros with tiny value
        fft_db = 20 * np.log10(fft_linear)
        fft_db = fft_db[fft_size:]
        f = np.linspace(0, 0.5, fft_size) * sample_rate

        # calculate the stopband edge
        stopband_freq_init = cutoff + (transition_bandwidth / 2)

        # find the closest bin matching the stopband edge
        stopband_bin = np.argmin(np.abs(stopband_freq_init - f))

        # get the maximum sidelobe level from stopband to fs/2
        measured_attenuation_db = np.abs(np.max(fft_db[stopband_bin:]))

        if iterations > max_iterations:
            # hit too many iterations, exit to avoid infinite loop
            raise Warning("low_pass_iterative_design has trouble converging, using initial design.")

        if desired_attenuation_db > measured_attenuation_db:
            # the filter is below speed and needs an increase to filter length

            # because filter length is roughly proportional to sidelobe
            # levels, estimate the increase in filter length by the ratio
            # of the sidelobes
            sidelobe_ratio = desired_attenuation_db / measured_attenuation_db

            # estimate a new filter length
            new_filter_length = int(filter_length * sidelobe_ratio)

            if new_filter_length > filter_length:
                # the new filter length is larger, so assign it
                filter_length = copy(new_filter_length)
            else:
                # force an increase in filter length; add 2 to filter
                # length since odd-length is desirable and no need to
                # check evens
                filter_length += 2

            # include check to ensure the filter length is odd
            if is_even(filter_length):
                filter_length += 1
        else:
            # the design is within spec and completed before reaching max
            # number of iterations, so leave the
            break

        # increment the count for how many designs have been completed
        iterations += 1

    return lpf


def noise_generator(
    num_samples: int = 1024,
    power: float = 1.0,
    color: NoiseColor = "white",
    continuous: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generates additive complex noise of specified power and type.

    Args:
        num_samples (int): number of noise samples to generate. Default to 1024
        power (float): Desired noise power (linear, positive). Defaults to 1.0 W (0 dBW).
        color (NoiseColor): Noise color, one of 'white', 'pink', or 'red' noise frequency spectrum types. Defaults to 'white'.
        continuous (bool): Sets noise to continuous (True) or impulsive (False). Defaults to True.
        rng (np.random.Generator, optional): Random number generator. Defaults to np.random.default_rng(seed=None).

    Raises:
        ValueError: If invalid noise power specified.
        ValueError: If unsupported noise type specified.

    Returns:
        np.ndarray: Complex noise samples with specified power.

    """
    rng = np.random.default_rng() if rng is None else rng
    if power < 0.0:
        raise ValueError("Noise power must be greater than or equal to 0.")

    if continuous:
        noise_source = (rng.standard_normal((num_samples,), dtype=TorchSigRealDataType) + 1j * rng.standard_normal((num_samples,), dtype=TorchSigRealDataType)) / np.sqrt(
            2
        )  # continous white noise (1.0 W)
    else:  # impulsive
        noise_source = np.zeros((num_samples,), dtype=TorchSigComplexDataType)
        impulse_ind = rng.integers(0, num_samples, dtype=int)  # random impulse location
        noise_source[impulse_ind] = (1 + 1j) / np.sqrt(2)  # impulse 1.0 W

    x_white = np.fft.fft(noise_source, norm="ortho")  # frequency domain noise 1.0 W

    # frequency domain shaping filter
    freqs = np.fft.fftfreq(num_samples)  # sample frequencies
    if color == "white":  # flat frequency spectrum
        s = 1
    elif color == "pink":  # 1/f (flicker noise), -10 db/decade frequency power spectrum
        s = 1 / np.where(np.equal(freqs, 0), float("inf"), np.sqrt(np.abs(freqs)))  # zero-mean (DC=0)
        s = s / np.sqrt(np.mean(s**2))  # RMS normalize shaping filter (estimated)
    elif color == "red":  # 1/f**2 (brownian noise), -20 dB/decade frequency power spectrum
        s = 1 / np.where(np.equal(freqs, 0), float("inf"), np.abs(freqs))  # zero-mean (DC=0)
        s = s / np.sqrt(np.mean(s**2))  # RMS normalize shaping filter (estimated)
    else:
        raise ValueError(f"Invalid noise type {type}. Must be 'white', 'pink', or 'red'.")

    x_shaped = s * x_white
    noise = np.fft.ifft(x_shaped, norm="ortho")
    est_power = np.sum(np.abs(noise) ** 2) / len(noise)
    return np.sqrt(power / est_power) * noise


def update_signal_snr(dataset: "TorchSigIterableDataset", new_signal: "Signal") -> np.ndarray:
    """Adjust a signal to a sampled target SNR without changing its bandwidth.

    Args:
        dataset (TorchSigIterableDataset): The dataset object containing FFT parameters, noise floor information,
            and other metadata needed for processing.
        new_signal (Signal): The signal object to be processed, containing:
            - data: The time-domain signal data
            - snr_db_min: Minimum target SNR in dB
            - snr_db_max: Maximum target SNR in dB
            - bandwidth: Canonical full bandwidth, which is not modified

    Returns:
        The adjusted signal spectrogram in dB, for optional diagnostics.

    Notes:
        The SNR correction is performed by:
        1. Computing a spectrogram of the signal
        2. Estimating the current SNR from the spectrogram
        3. Calculating a correction factor to match the target SNR
        4. Applying this correction to the signal data

        The signal data and ``snr_db`` metadata are updated in place. The
        generator-selected canonical ``bandwidth`` is preserved.
    """
    # corrects snr of signal according to dataset
    snr_db = np.round(dataset.random_generator.uniform(new_signal.snr_db_min, new_signal.snr_db_max), 1)
    power = compute_spectrogram(new_signal.data, dataset.fft_size, dataset.fft_stride, return_db=False)
    # Take the strongest bin of the time-averaged power spectrum.
    peak_power = power.mean(axis=1, dtype=np.float64).max()
    if not np.isfinite(peak_power) or peak_power <= 0:
        raise ValueError("Cannot set SNR without finite, positive signal power in the sampled frames")
    correction_db = snr_db + dataset.noise_power_db - 10.0 * np.log10(peak_power)
    new_signal.data *= 10.0 ** (correction_db / 20.0)
    signal_spectrogram_db = _power_to_db(power) + np.float32(correction_db)
    new_signal["snr_db"] = snr_db

    return signal_spectrogram_db


def estimate_occupied_bandwidth(
    dataset: "TorchSigIterableDataset",
    signal_spectrogram_db: np.ndarray,
) -> float | None:
    """Estimate a diagnostic threshold-span bandwidth from a spectrogram.

    This estimate spans the first and last max-hold FFT bins more than 3 dB
    above the configured noise floor. It is sensitive to sidelobes and isolated
    spectral bins and is therefore not a 99%-power bandwidth. It must not be
    used to replace a signal's configured canonical ``bandwidth``.

    Args:
        dataset: Dataset providing FFT and frequency-bound metadata.
        signal_spectrogram_db: Signal spectrogram after SNR adjustment.

    Returns:
        Estimated threshold-span bandwidth in Hz, or ``None`` when no FFT bin
        exceeds the threshold.
    """
    # Compute a max hold for bandwidth estimation.
    # Compute max hold for bandwidth estimation
    signal_max_fft_db = np.max(signal_spectrogram_db, axis=1)
    relative_threshold_db = 3
    bandwidth_estimation_threshold_db = dataset.noise_power_db + relative_threshold_db
    exceedance_indices = np.where(signal_max_fft_db > bandwidth_estimation_threshold_db)[0]

    if len(exceedance_indices) == 1:
        # Single threshold exceedance - bandwidth equals 1 FFT bin width
        lower_edge_index = upper_edge_index = exceedance_indices[0]
    elif len(exceedance_indices) > 1:
        # Multiple exceedances - compute bandwidth
        lower_edge_index = exceedance_indices[0]
        upper_edge_index = exceedance_indices[-1]
    else:
        return None

    f = np.linspace(-0.5, 0.5 - (1 / dataset.fft_size), dataset.fft_size) * dataset.sample_rate
    upper_freq = f[upper_edge_index]
    lower_freq = f[lower_edge_index]

    widen_bandwidth_value = dataset.sample_rate / dataset.fft_size / 2
    lower_freq = max(lower_freq - widen_bandwidth_value, dataset.frequency_min)
    upper_freq = min(upper_freq + widen_bandwidth_value, dataset.frequency_max)

    return float(upper_freq - lower_freq)


def update_signal_snr_bandwidth(
    dataset: "TorchSigIterableDataset",
    new_signal: "Signal",
) -> None:
    """Adjust signal SNR and store a noncanonical bandwidth diagnostic.

    This compatibility wrapper retains its existing public name while
    separating SNR adjustment from occupied-bandwidth estimation. The estimate
    is stored as ``estimated_occupied_bandwidth`` and never replaces the
    generator-selected canonical ``bandwidth``.

    If occupied bandwidth cannot be estimated because no FFT bins exceed the
    threshold, the generator-selected canonical bandwidth is used as a
    fallback.

    Args:
        dataset: Dataset metadata and random source used for adjustment.
        new_signal: Signal to update in place.
    """
    signal_spectrogram_db = update_signal_snr(dataset, new_signal)
    estimated_bandwidth = estimate_occupied_bandwidth(
        dataset,
        signal_spectrogram_db,
    )

    if estimated_bandwidth is None:
        estimated_bandwidth = new_signal.bandwidth

    new_signal["estimated_occupied_bandwidth"] = estimated_bandwidth
