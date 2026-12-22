"""Input-validation tests for sampling-clock impairment implementations."""

import numpy as np
import pytest

from torchsig.utils.dsp import generate_sampling_positions, sampling_clock_impairments
from torchsig.utils.dsp_numba import sampling_clock_impairments_numba_wrapper

IMPLEMENTATIONS = (
    sampling_clock_impairments,
    sampling_clock_impairments_numba_wrapper,
)


def _kwargs() -> dict:
    return {
        "h": np.array([1.0], dtype=np.float32),
        "x": np.ones(8, dtype=np.complex64),
        "uprate": 1,
        "drate": 1.0,
        "jitter_ppm": 0.0,
        "drift_ppm": 0.0,
        "rng": np.random.default_rng(7),
    }


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"uprate": 0}, "uprate must be a positive integer"),
        ({"uprate": 1.5}, "uprate must be a positive integer"),
        ({"drate": 0.0}, "drate must be finite and positive"),
        ({"drate": np.inf}, "drate must be finite and positive"),
        ({"jitter_ppm": -1.0}, "jitter_ppm must be finite and nonnegative"),
        ({"jitter_ppm": np.nan}, "jitter_ppm must be finite and nonnegative"),
        ({"drift_ppm": np.nan}, "drift_ppm must be finite"),
        ({"initial_phase": -0.1}, "initial_phase must be finite and in the interval"),
        ({"initial_phase": 1.0}, "initial_phase must be finite and in the interval"),
        ({"initial_phase": np.nan}, "initial_phase must be finite and in the interval"),
        (
            {"drift_ppm": -1_000_000.0},
            "drift_ppm produces a nonfinite or nonpositive sampling-position increment",
        ),
    ],
)
def test_sampling_clock_rejects_invalid_parameters(
    implementation,
    overrides: dict,
    message: str,
) -> None:
    kwargs = _kwargs()
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=message):
        implementation(**kwargs)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_sampling_clock_creates_default_rng(implementation) -> None:
    kwargs = _kwargs()
    kwargs["rng"] = None

    output = implementation(**kwargs)

    assert output.dtype == np.complex64


class _SequenceRng:
    """Provide deterministic scalar innovations for random-walk boundaries."""

    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def normal(self, _mean: float, scale: float) -> float:
        return next(self.values) * scale


@pytest.mark.parametrize("period_error", [-0.99, -1.0, -1.01])
def test_constant_drift_rejects_nonpositive_sampling_periods(period_error: float) -> None:
    kwargs = {
        "num_input_samples": 2,
        "taps_per_phase": 1,
        "uprate": 1,
        "drate": 1.0,
        "jitter_ppm": 0.0,
        "drift_ppm": period_error * 1e6,
    }

    if period_error > -1.0:
        positions = generate_sampling_positions(**kwargs)
        assert len(positions.actual) > 0
    else:
        with pytest.raises(ValueError, match="nonfinite or nonpositive sampling-position increment"):
            generate_sampling_positions(**kwargs)


@pytest.mark.parametrize("period_error", [-0.99, -1.0, -1.01])
def test_linear_drift_rejects_nonpositive_sampling_periods(period_error: float) -> None:
    kwargs = {
        "num_input_samples": 2,
        "taps_per_phase": 1,
        "uprate": 1,
        "drate": 1.0,
        "jitter_ppm": 0.0,
        "drift_ppm": 0.0,
        "drift_model": "linear",
        "drift_rate_ppm_per_sec": period_error * 1e6,
        "sample_rate_hz": 1.0,
    }

    if period_error > -1.0:
        positions = generate_sampling_positions(**kwargs)
        assert len(positions.actual) > 0
    else:
        with pytest.raises(ValueError, match="nonfinite or nonpositive sampling-position increment"):
            generate_sampling_positions(**kwargs)


@pytest.mark.parametrize("period_error", [-0.99, -1.0, -1.01])
def test_random_walk_drift_rejects_nonpositive_sampling_periods(period_error: float) -> None:
    kwargs = {
        "num_input_samples": 2,
        "taps_per_phase": 1,
        "uprate": 1,
        "drate": 1.0,
        "jitter_ppm": 0.0,
        "drift_ppm": 0.0,
        "drift_model": "random_walk",
        "drift_noise_ppm_per_sqrt_sec": 1e6,
        "sample_rate_hz": 1.0,
        "rng": _SequenceRng([0.0, period_error, 0.0, 0.0]),
    }

    if period_error > -1.0:
        positions = generate_sampling_positions(**kwargs)
        assert len(positions.actual) > 0
    else:
        with pytest.raises(ValueError, match="nonfinite or nonpositive sampling-position increment"):
            generate_sampling_positions(**kwargs)


def test_seeded_random_walk_validation_matches_numpy_and_numba() -> None:
    messages = []
    for implementation in IMPLEMENTATIONS:
        kwargs = _kwargs()
        kwargs.update(
            drift_model="random_walk",
            drift_noise_ppm_per_sqrt_sec=2e6,
        )
        with pytest.raises(ValueError) as exc_info:
            implementation(**kwargs)
        messages.append(str(exc_info.value))

    assert messages[0] == messages[1]
    assert "nonfinite or nonpositive sampling-position increment" in messages[0]
