"""Fixed-seed waveform regression checks for shared builder operations."""

import hashlib
from collections.abc import Callable

import numpy as np
import pytest

from torchsig.signals.builders.btle import btle_modulator
from torchsig.signals.builders.cellular import gsm_modulator
from torchsig.signals.builders.chirpss import chirpss_modulator
from torchsig.signals.builders.lfm import lfm_modulator
from torchsig.signals.builders.lmr import (
    DMR_SYNC_PATTERNS,
    dmr_modulator,
    hex_sync_to_levels,
    p25_modulator,
)
from torchsig.signals.builders.lora import lora_modulator
from torchsig.signals.builders.zigbee import zigbee_modulator
from torchsig.utils.dsp import TorchSigComplexDataType

WaveformFactory = Callable[[np.random.Generator], np.ndarray]


def _dmr_waveform(rng: np.random.Generator) -> np.ndarray:
    sync_levels = hex_sync_to_levels(DMR_SYNC_PATTERNS["bs_sourced_voice"])
    return dmr_modulator(3_000_000, 10_000_000, 4096, sync_levels, rng)


@pytest.mark.parametrize(
    ("factory", "expected_sha256"),
    [
        (
            lambda rng: btle_modulator(1_000_000, 10_000_000, 4096, rng),
            "6be0939f4162fbae965c0db65df954e9bc8165ebbd531b408bf480244958f4a5",
        ),
        (
            lambda rng: gsm_modulator(2_000_000, 10_000_000, 4096, rng),
            "ecf4f93918471608d6a8c9907aca84ec90e6398926c0c885a88263c508f583b9",
        ),
        (
            lambda rng: chirpss_modulator(2_000_000, 10_000_000, 4096, rng),
            "69568a61b6ac04235d166b4bcfd1786c3f5a5d5074c07fd4afe2f765f14f961e",
        ),
        (
            lambda rng: lfm_modulator("data", 2_000_000, 10_000_000, 4096, rng),
            "92ecf3e0ff05862ce2b7d4b1ded7a5efe929dfd69568c5d0689a0af84428664d",
        ),
        (_dmr_waveform, "55f844f30d8595a450f7172a9b8a8f4324e31262801dfb6640e4d2ad4fe0f6cf"),
        (
            lambda rng: p25_modulator(3_000_000, 10_000_000, 4096, rng),
            "5323b98d8c2e8007365ae5236a2070a6977d3d8b71950991df98a9064994a974",
        ),
        (
            lambda rng: lora_modulator(9, 250_000, 10_000_000, 4096, rng),
            "e8543d02843da10d409606606bf505ee49ac76a003dd4ed7719e08e6659c7146",
        ),
        (
            lambda rng: zigbee_modulator(2_000_000, 10_000_000, 4096, rng),
            "a35d6677516f22606648599f7ee783fc37558555df642535eb66061dc55efc92",
        ),
    ],
)
def test_seeded_waveform_matches_pre_refactor_output(
    factory: WaveformFactory,
    expected_sha256: str,
) -> None:
    """Shared operations preserve the pre-refactor seeded IQ output exactly."""
    waveform = factory(np.random.default_rng(42))

    assert waveform.shape == (4096,)
    assert waveform.dtype == TorchSigComplexDataType
    assert hashlib.sha256(waveform.tobytes()).hexdigest() == expected_sha256
