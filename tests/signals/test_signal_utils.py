import numpy as np
import pytest

from torchsig.signals.signal_utils import (
    _continuous_phase_modulation,
    _ensure_rng,
    _fit_baseband_length,
    _fit_resampled_length,
    _gaussian_frequency_pulse_shape,
    _get_resampling_parameters,
    _prepare_modulator_resampling,
    _resample_and_fit,
    _validate_baseband_parameters,
    _validate_modulator_parameters,
    check_signal_class,
    random_limiting_filter_design,
)


@pytest.mark.parametrize(
    ("name", "possible_names"),
    [
        ("4fsk", ["fsk", "msk"]),
        ("am-dsb", ["am-"]),
        ("ofdm-64", ["ofdm"]),
        ("16qam", ["qam"]),
        ("tone", ["tone"]),
    ],
)
def test_check_signal_class_returns_true_for_substring_matches(name, possible_names):
    assert check_signal_class(name, possible_names)


@pytest.mark.parametrize(
    ("name", "possible_names"),
    [
        ("4fsk", ["psk", "qam"]),
        ("am-dsb", ["fm"]),
        ("ofdm-64", ["fsk"]),
        ("tone", ["chirp"]),
    ],
)
def test_check_signal_class_returns_false_without_matches(name, possible_names):
    assert not check_signal_class(name, possible_names)


@pytest.mark.parametrize("bad_name", [None, 1, 1.0, [], {}])
def test_check_signal_class_raises_type_error_for_non_string_name(bad_name):
    with pytest.raises(TypeError, match="name must be a string"):
        check_signal_class(bad_name, ["fsk"])


@pytest.mark.parametrize(
    "bad_possible_names",
    [
        None,
        "fsk",
        ("fsk",),
        ["fsk", 1],
        [None],
        {},
    ],
)
def test_check_signal_class_raises_type_error_for_invalid_possible_names(
    bad_possible_names,
):
    with pytest.raises(TypeError, match="possible_names must be a list of strings"):
        check_signal_class("4fsk", bad_possible_names)


def test_random_limiting_filter_design_returns_numpy_array():
    rng = np.random.default_rng(42)

    taps = random_limiting_filter_design(
        bandwidth=1_000,
        sample_rate=10_000,
        rng=rng,
    )

    assert isinstance(taps, np.ndarray)
    assert taps.ndim == 1
    assert taps.size > 0
    assert np.all(np.isfinite(taps))


@pytest.mark.parametrize(
    ("bandwidth", "sample_rate", "error_msg"),
    [
        (0, 10_000, "bandwidth must be positive"),
        (-1, 10_000, "bandwidth must be positive"),
        (1_000, 0, "sample_rate must be positive"),
        (1_000, -1, "sample_rate must be positive"),
        (6_000, 10_000, "bandwidth must be less than sample_rate/2"),
    ],
)
def test_random_limiting_filter_design_validates_inputs(
    bandwidth,
    sample_rate,
    error_msg,
):
    with pytest.raises(ValueError, match=error_msg):
        random_limiting_filter_design(bandwidth=bandwidth, sample_rate=sample_rate)


def test_random_limiting_filter_design_uses_provided_rng_deterministically():
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)

    taps_a = random_limiting_filter_design(1_000, 10_000, rng_a)
    taps_b = random_limiting_filter_design(1_000, 10_000, rng_b)

    np.testing.assert_allclose(taps_a, taps_b)


@pytest.mark.parametrize(
    ("bandwidth", "sample_rate", "num_samples", "message"),
    [
        (0, 10_000, 128, "bandwidth must be positive"),
        (-1, 10_000, 128, "bandwidth must be positive"),
        (1_000, 0, 128, "sample_rate must be positive"),
        (1_000, -1, 128, "sample_rate must be positive"),
        (5_001, 10_000, 128, "bandwidth must be less than sample_rate/2"),
        (1_000, 10_000, 0, "num_samples must be positive"),
        (1_000, 10_000, -1, "num_samples must be positive"),
    ],
)
def test_shared_modulator_validation_preserves_error_messages(
    bandwidth,
    sample_rate,
    num_samples,
    message,
):
    with pytest.raises(ValueError, match=message):
        _validate_modulator_parameters(bandwidth, sample_rate, num_samples)


@pytest.mark.parametrize(
    ("max_num_samples", "oversampling_rate_nominal", "message"),
    [
        (0, 4, "max_num_samples must be positive"),
        (-1, 4, "max_num_samples must be positive"),
        (16, 0, "oversampling_rate_nominal must be positive"),
        (16, -1, "oversampling_rate_nominal must be positive"),
    ],
)
def test_shared_baseband_validation_preserves_error_messages(
    max_num_samples,
    oversampling_rate_nominal,
    message,
):
    with pytest.raises(ValueError, match=message):
        _validate_baseband_parameters(max_num_samples, oversampling_rate_nominal)


@pytest.mark.parametrize(
    ("bandwidth", "sample_rate", "num_samples", "expected_rate", "expected_baseband"),
    [
        (1_000, 10_000, 100, 2.5, 40),
        (1_000, 10_000, 1, 2.5, 4),
        (250, 10_000, 100, 10.0, 10),
    ],
)
def test_shared_resampling_parameters(
    bandwidth,
    sample_rate,
    num_samples,
    expected_rate,
    expected_baseband,
):
    assert _get_resampling_parameters(bandwidth, sample_rate, num_samples) == (
        expected_rate,
        expected_baseband,
    )


@pytest.mark.parametrize(
    ("round_up", "minimum_baseband_samples", "expected_baseband"),
    [(False, None, 4), (True, 0, 1), (False, 0, 0)],
)
def test_prepare_modulator_resampling_preserves_rounding_and_minimum_policy(
    round_up,
    minimum_baseband_samples,
    expected_baseband,
):
    rng = np.random.default_rng(1)

    prepared_rng, oversampling_rate, resample_rate, baseband_samples = _prepare_modulator_resampling(
        bandwidth=1_000,
        sample_rate=10_000,
        num_samples=1,
        rng=rng,
        round_up=round_up,
        minimum_baseband_samples=minimum_baseband_samples,
    )

    assert prepared_rng is rng
    assert oversampling_rate == 4
    assert resample_rate == 2.5
    assert baseband_samples == expected_baseband


def test_ensure_rng_preserves_supplied_generator_and_creates_default(monkeypatch):
    supplied = np.random.default_rng(1)
    assert _ensure_rng(supplied) is supplied

    default = np.random.default_rng(2)
    monkeypatch.setattr(np.random, "default_rng", lambda: default)
    assert _ensure_rng(None) is default


def test_gaussian_frequency_pulse_shape_preserves_requested_span():
    rectangular, pulse_shape = _gaussian_frequency_pulse_shape(
        samples_per_symbol=4,
        bandwidth_time_product=0.5,
        span=2,
    )

    assert rectangular.shape == (4,)
    assert pulse_shape.shape == (4 * 4 + 1 + 4 - 1,)
    assert np.sum(pulse_shape) == pytest.approx(np.sum(rectangular))


def test_continuous_phase_modulation_integrates_across_symbol_boundaries():
    symbols = np.asarray([1.0, -1.0, 1.0])
    pulse_shape = np.asarray([0.5, 0.5])
    frequency = np.convolve(symbols, pulse_shape)
    expected = np.exp(1j * np.cumsum(frequency) * 0.25)

    result = _continuous_phase_modulation(
        symbols,
        pulse_shape,
        samples_per_symbol=1,
        phase_scale=0.25,
        num_samples=len(expected),
    )

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("source", "num_samples", "expected"),
    [
        ([0, 1, 2, 3, 4], 3, [0, 1, 2]),
        ([0, 1, 2], 5, [0, 0, 1, 2, 0]),
        ([0, 1, 2], 3, [0, 1, 2]),
    ],
)
def test_fit_baseband_length_preserves_tail_rule(source, num_samples, expected):
    source = np.asarray(source, dtype=np.complex64)
    result = _fit_baseband_length(source, num_samples)

    np.testing.assert_array_equal(result, np.asarray(expected, dtype=np.complex64))


@pytest.mark.parametrize(
    ("source", "num_samples", "expected"),
    [
        ([0, 1, 2, 3, 4], 3, [1, 2, 3]),
        ([1, 2, 3], 5, [0, 1, 2, 3, 0]),
        ([1, 2, 3], 3, [1, 2, 3]),
    ],
)
def test_fit_resampled_length_preserves_centered_crop_and_padding(source, num_samples, expected):
    result = _fit_resampled_length(np.asarray(source, dtype=np.complex64), num_samples)

    np.testing.assert_array_equal(result, np.asarray(expected, dtype=np.complex64))


def test_resample_and_fit_can_preserve_unscaled_amplitude(monkeypatch):
    baseband = np.asarray([1 + 0j, 2 + 0j], dtype=np.complex64)
    monkeypatch.setattr(
        "torchsig.signals.signal_utils.multistage_polyphase_resampler",
        lambda signal, rate: signal.copy(),
    )

    result = _resample_and_fit(baseband, 2.0, 2, scale_amplitude=False)

    np.testing.assert_array_equal(result, baseband)
