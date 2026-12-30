"""Tests for the dataset generation CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import yaml

from torchsig.cli import generate
from torchsig.datasets.datasets import StaticTorchSigDataset
from torchsig.utils.file_handlers import HDF5Writer, PackedNPYWriter, StructuredHDF5Writer
from torchsig.utils.yaml import load_config_from_yaml

if TYPE_CHECKING:
    from pathlib import Path

# Inline copy of the previously bundled `default_configs/narrowband_toy_dataset.yaml`.
# The full benchmark dataset configs now live in the torchsig-models repository, so
# the end-to-end CLI test materializes a small dataset from this local copy instead.
TOY_CONFIG_YAML = """
schema_version: "2.1.1"
dataset_id: "narrowband_toy_dataset"
dataset_length: 100
seed: 42
impairment_level: 0  # clean, ideal digital signals

output:
  representation: "iq" # time series I/Q format

signal_sampling:
  mode: "per_signal" # equal probability per signal class

# narrowband: single signal in band, quasi-time-aligned, moderate bandwidth
dataset_metadata:
  sample_rate: 10_000_000
  num_iq_samples_dataset: 4096
  fft_size: 64
  fft_stride: 64

  # narrowband
  num_signals_min: 1
  num_signals_max: 1
  cochannel_overlap_probability: 0.0  # irrelevant for narrowband

  # wide SNR range
  snr_db_min: 0.0
  snr_db_max: 50.0
  noise_power_db: 0.0

  # typical narrowand: long bursts near full time duration
  signal_duration_in_samples_min: 3276    # ~0.8 * 4096
  signal_duration_in_samples_max: 4096    # 1.0 * 4096

  bandwidth_min: 2500000
  bandwidth_max: 3333333

  signal_center_freq_min: -2500000
  signal_center_freq_max: 2499999
  frequency_min: -2500000
  frequency_max: 2499999
"""


def _config(path: Path, *, length: int = 3) -> Path:
    value = yaml.safe_load(TOY_CONFIG_YAML)
    value["dataset_length"] = length
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def test_cli_delegates_overrides_to_dataset_creator(tmp_path, monkeypatch) -> None:
    """Common CLI overrides configure the iterable dataset and creator."""
    config = _config(tmp_path / "config.yaml")
    observed = {}

    class FakeIterableDataset:
        def __init__(self, **kwargs) -> None:
            observed["dataset_kwargs"] = kwargs

    class FakeLoader:
        def __init__(self, **kwargs) -> None:
            observed["loader_kwargs"] = kwargs

    class FakeCreator:
        def __init__(self, **kwargs) -> None:
            observed["creator_kwargs"] = kwargs

        def create(self) -> None:
            observed["created"] = True

    monkeypatch.setattr(generate, "TorchSigIterableDataset", FakeIterableDataset)
    monkeypatch.setattr(generate, "WorkerSeedingDataLoader", FakeLoader)
    monkeypatch.setattr(generate, "DatasetCreator", FakeCreator)
    output = generate.generate_dataset(
        [
            "--config",
            str(config),
            "--output",
            str(tmp_path / "dataset"),
            "--dataset-length",
            "6",
            "--create-batch-size",
            "2",
            "--creation-workers",
            "0",
            "--file-handler",
            "packed-npy",
            "--signal-generator",
            "bpsk",
            "--signal-generator",
            "qpsk",
            "--metadata-grouping",
            "family",
            "--target-label",
            "family_name",
            "--overwrite",
        ]
    )

    assert output == tmp_path / "dataset"
    assert observed["created"]
    assert observed["creator_kwargs"]["dataset_length"] == 6
    assert observed["creator_kwargs"]["file_handler"] is PackedNPYWriter
    assert observed["creator_kwargs"]["overwrite"] is True
    assert observed["loader_kwargs"]["batch_size"] == 2
    assert observed["loader_kwargs"]["num_workers"] == 0
    assert observed["dataset_kwargs"]["signal_generators"] == ["bpsk", "qpsk"]
    assert observed["dataset_kwargs"]["target_labels"] == ["family_name"]


def test_cli_materializes_small_dataset_end_to_end(tmp_path) -> None:
    """A YAML config is materialized without a custom Python generation script."""
    config = _config(tmp_path / "config.yaml", length=2)
    output = tmp_path / "dataset"
    result = generate.generate_dataset(
        [
            "--config",
            str(config),
            "--output",
            str(output),
            "--file-handler",
            "legacy",
            "--dataset-length",
            "2",
            "--signal-generator",
            "bpsk",
            "--create-batch-size",
            "1",
            "--creation-workers",
            "0",
        ]
    )

    assert result == output
    assert (output / "data.h5").is_file()
    dataset = StaticTorchSigDataset(output, target_labels=None)
    try:
        assert len(dataset) == 2
    finally:
        dataset.reader.teardown()


def test_writer_options_use_yaml_values_and_cli_precedence() -> None:
    """Writer overrides preserve booleans, nulls, and numeric values."""
    writer, options = generate.resolve_file_writer("legacy", {"compression": "gzip", "shuffle": True}, "legacy", ["compression=null", "shuffle=false"])
    assert writer is HDF5Writer
    assert options == {"compression": None, "shuffle": False}


def test_structured_and_packed_npy_writers_supported_in_yaml_and_cli(tmp_path) -> None:
    """YAML storage.writer accepts structured and packed-npy, and CLI resolves structured."""
    for writer_name, expected_cls in (("structured", StructuredHDF5Writer), ("packed-npy", PackedNPYWriter)):
        value = yaml.safe_load(TOY_CONFIG_YAML)
        value["storage"] = {"writer": writer_name}
        cfg_path = tmp_path / f"{writer_name}.yaml"
        cfg_path.write_text(yaml.safe_dump(value, sort_keys=False))
        cfg = load_config_from_yaml(cfg_path)
        assert cfg.file_writer_name == writer_name
        resolved, _ = generate.resolve_file_writer(cfg.file_writer_name, cfg.file_writer_kwargs, None, None)
        assert resolved is expected_cls


def test_cli_honors_yaml_signal_generators_and_cli_override(tmp_path, monkeypatch) -> None:
    """YAML signal_generators is used by default and overridden by --signal-generator."""
    value = yaml.safe_load(TOY_CONFIG_YAML)
    value["signal_generators"] = ["bpsk", "qpsk"]
    cfg_path = tmp_path / "subset.yaml"
    cfg_path.write_text(yaml.safe_dump(value, sort_keys=False))
    observed: dict = {}

    class FakeIterableDataset:
        def __init__(self, **kwargs) -> None:
            observed["dataset_kwargs"] = kwargs

    class FakeLoader:
        def __init__(self, **kwargs) -> None:
            observed["loader_kwargs"] = kwargs

    class FakeCreator:
        def __init__(self, **kwargs) -> None:
            observed["creator_kwargs"] = kwargs

        def create(self) -> None:
            observed["created"] = True

    monkeypatch.setattr(generate, "TorchSigIterableDataset", FakeIterableDataset)
    monkeypatch.setattr(generate, "WorkerSeedingDataLoader", FakeLoader)
    monkeypatch.setattr(generate, "DatasetCreator", FakeCreator)

    generate.generate_dataset(["--config", str(cfg_path), "--output", str(tmp_path / "out1")])
    assert observed["dataset_kwargs"]["signal_generators"] == ["bpsk", "qpsk"]

    generate.generate_dataset(["--config", str(cfg_path), "--output", str(tmp_path / "out2"), "--signal-generator", "8psk"])
    assert observed["dataset_kwargs"]["signal_generators"] == ["8psk"]


@pytest.mark.parametrize("bad_value", [[], [""], [123], "bpsk"])
def test_yaml_rejects_invalid_signal_generators(tmp_path, bad_value) -> None:
    """Invalid YAML signal_generators values fail fast with ValueError."""
    value = yaml.safe_load(TOY_CONFIG_YAML)
    value["signal_generators"] = bad_value
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(yaml.safe_dump(value, sort_keys=False))

    with pytest.raises(ValueError, match="signal_generators must be 'all' or a non-empty list of strings"):
        load_config_from_yaml(cfg_path)
