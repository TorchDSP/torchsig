import json
from pathlib import Path

import numpy as np
import pytest

from torchsig.utils.file_handlers.sigmf import SigMFReader


def _write_sigmf_pair(
    root: Path,
    stem: str,
    data: np.ndarray,
    datatype: str = "cf32_le",
) -> None:
    data.astype(np.complex64).tofile(root / f"{stem}.sigmf-data")

    meta = {
        "global": {
            "core:datatype": datatype,
            "core:sample_rate": 1_000_000,
            "core:version": "1.0.0",
        },
        "captures": [{"core:sample_start": 0}],
        "annotations": [],
    }

    with (root / f"{stem}.sigmf-meta").open("w") as f:
        json.dump(meta, f)


def _write_metadata_csv(root: Path, n_rows: int) -> None:
    labels = ["BPSK", "QPSK", "Noise"]

    with (root / "metadata.csv").open("w") as f:
        for idx in range(n_rows):
            label = labels[idx % len(labels)]
            modcod = idx  # must be an integer
            f.write(f"{idx},{label},{modcod},1000000\n")


def _write_info(root: Path, **values) -> None:
    with (root / "info.json").open("w") as f:
        json.dump(values, f)


def test_sigmf_reader_reads_single_file(tmp_path):
    num_iq_samples = 4
    elements_per_file = 2

    data = np.array(
        [
            1 + 1j,
            2 + 2j,
            3 + 3j,
            4 + 4j,
            5 + 5j,
            6 + 6j,
            7 + 7j,
            8 + 8j,
        ],
        dtype=np.complex64,
    )

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 2)
    _write_info(
        tmp_path,
        size=2,
        num_iq_samples=num_iq_samples,
        elements_per_file=elements_per_file,
    )

    reader = SigMFReader(tmp_path)

    signal = reader.read(1)

    assert reader.num_iq_samples == num_iq_samples
    assert reader.elements_per_file == elements_per_file
    assert signal.data.dtype == np.complex64
    np.testing.assert_array_equal(signal.data, data[4:8])
    assert signal.component_signals == []


def test_sigmf_reader_infers_layout_from_csv_and_file(tmp_path):
    data = np.arange(12, dtype=np.float32).astype(np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 3)

    reader = SigMFReader(tmp_path)

    assert reader.elements_per_file == 3
    assert reader.num_iq_samples == 4
    assert len(reader) == 3


def test_sigmf_reader_reads_across_multiple_files(tmp_path):
    data_0 = np.array([1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j], dtype=np.complex64)
    data_1 = np.array([5 + 5j, 6 + 6j, 7 + 7j, 8 + 8j], dtype=np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data_0)
    _write_sigmf_pair(tmp_path, "recording_001", data_1)
    _write_metadata_csv(tmp_path, 4)

    reader = SigMFReader(tmp_path)

    np.testing.assert_array_equal(reader.read(0).data, data_0[:2])
    np.testing.assert_array_equal(reader.read(1).data, data_0[2:])
    np.testing.assert_array_equal(reader.read(2).data, data_1[:2])
    np.testing.assert_array_equal(reader.read(3).data, data_1[2:])


def test_sigmf_reader_raises_when_no_data_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No .sigmf-data files found"):
        SigMFReader(tmp_path)


@pytest.mark.parametrize("field", ["num_iq_samples", "elements_per_file"])
def test_sigmf_reader_rejects_negative_layout_values(tmp_path, field):
    _write_sigmf_pair(tmp_path, "recording_000", np.ones(2, dtype=np.complex64))
    _write_metadata_csv(tmp_path, 1)
    _write_info(tmp_path, size=1, **{field: -1})

    with pytest.raises(ValueError, match=rf"field '{field}' must be nonnegative"):
        SigMFReader(tmp_path)


def test_sigmf_reader_rejects_empty_data_when_sample_count_cannot_be_inferred(tmp_path):
    _write_sigmf_pair(tmp_path, "recording_000", np.empty(0, dtype=np.complex64))
    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(ValueError, match="SigMF data files contain no complex samples"):
        SigMFReader(tmp_path)


def test_sigmf_reader_raises_when_meta_file_missing(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")
    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(FileNotFoundError, match="Missing SigMF metadata file"):
        SigMFReader(tmp_path)


def test_sigmf_reader_raises_for_invalid_index(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)

    _write_sigmf_pair(tmp_path, "recording_000", data)
    _write_metadata_csv(tmp_path, 1)

    reader = SigMFReader(tmp_path)

    with pytest.raises(IndexError):
        reader.read(-1)

    with pytest.raises(IndexError):
        reader.read(1)


def test_sigmf_reader_raises_for_unsupported_datatype(tmp_path):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "unsupported_dtype",
        }
    }

    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(ValueError, match="Unsupported SigMF datatype"):
        SigMFReader(tmp_path)


def test_sigmf_reader_converts_ci16_to_complex64(tmp_path):
    raw = np.array(
        [(1, 2), (3, 4), (5, 6), (7, 8)],
        dtype=np.dtype([("i", "<i2"), ("q", "<i2")]),
    )

    raw.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "ci16_le",
            "core:sample_rate": 1_000_000,
        }
    }

    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 2)

    reader = SigMFReader(tmp_path)

    assert reader.num_iq_samples == 2
    assert reader.elements_per_file == 2

    signal = reader.read(1)

    expected = np.array([5 + 6j, 7 + 8j], dtype=np.complex64)
    assert signal.data.dtype == np.complex64
    np.testing.assert_array_equal(signal.data, expected)


def test_sigmf_reader_centers_cu8_to_complex64(tmp_path):
    raw = np.array(
        [(0, 0), (127, 128), (128, 127), (255, 255)],
        dtype=np.dtype([("i", "u1"), ("q", "u1")]),
    )
    raw.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "cu8",
            "core:sample_rate": 1_000_000,
        }
    }
    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 1)

    reader = SigMFReader(tmp_path)
    signal = reader.read(0)

    expected = np.array(
        [
            -1.0 - 1.0j,
            (-0.5 + 0.5j) / 127.5,
            (0.5 - 0.5j) / 127.5,
            1.0 + 1.0j,
        ],
        dtype=np.complex64,
    )
    assert signal.data.dtype == np.complex64
    np.testing.assert_allclose(signal.data, expected, atol=1e-5)


def test_sigmf_reader_reads_multichannel_interleaved(tmp_path):
    ch0 = np.arange(34, dtype=np.complex64)
    ch1 = 10 * ch0 + 1j
    interleaved = np.column_stack([ch0, ch1]).reshape(-1)
    interleaved.tofile(tmp_path / "recording_000.sigmf-data")

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": 1_000_000,
            "core:num_channels": 2,
        }
    }
    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)

    _write_metadata_csv(tmp_path, 2)
    _write_info(tmp_path, size=2, num_iq_samples=17, elements_per_file=2)

    reader_all = SigMFReader(tmp_path)
    sig_all = reader_all.read(1)
    assert reader_all.num_channels == 2
    assert sig_all.data.shape == (2, 17)
    np.testing.assert_array_equal(sig_all.data, np.vstack([ch0[17:], ch1[17:]]))

    reader_ch1 = SigMFReader(tmp_path, channel=1)
    sig_ch1 = reader_ch1.read(1)
    assert sig_ch1.data.shape == (17,)
    np.testing.assert_array_equal(sig_ch1.data, ch1[17:])
    assert sig_all["duration_in_samples"] == sig_ch1["duration_in_samples"] == 17
    np.testing.assert_array_equal(reader_all.read(0).data, np.vstack([ch0[:17], ch1[:17]]))


@pytest.mark.parametrize("bad_channels", [0, -1, True, "2"])
def test_sigmf_reader_rejects_invalid_num_channels(tmp_path, bad_channels):
    data = np.array([1 + 1j, 2 + 2j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")
    meta = {"global": {"core:datatype": "cf32_le", "core:num_channels": bad_channels}}
    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)
    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(ValueError, match="core:num_channels must be a positive integer"):
        SigMFReader(tmp_path)


def test_sigmf_reader_rejects_inconsistent_num_channels(tmp_path):
    data = np.array([1 + 1j, 2 + 2j, 3 + 3j, 4 + 4j], dtype=np.complex64)
    for stem, n_ch in (("recording_000", 1), ("recording_001", 2)):
        data.tofile(tmp_path / f"{stem}.sigmf-data")
        meta = {"global": {"core:datatype": "cf32_le", "core:num_channels": n_ch}}
        with (tmp_path / f"{stem}.sigmf-meta").open("w") as f:
            json.dump(meta, f)
    _write_metadata_csv(tmp_path, 2)

    with pytest.raises(ValueError, match="Inconsistent core:num_channels"):
        SigMFReader(tmp_path)


@pytest.mark.parametrize("bad_channel", [-1, 2, True])
def test_sigmf_reader_rejects_invalid_channel_selector(tmp_path, bad_channel):
    data = np.array([1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j], dtype=np.complex64)
    data.tofile(tmp_path / "recording_000.sigmf-data")
    meta = {"global": {"core:datatype": "cf32_le", "core:num_channels": 2}}
    with (tmp_path / "recording_000.sigmf-meta").open("w") as f:
        json.dump(meta, f)
    _write_metadata_csv(tmp_path, 1)

    with pytest.raises(ValueError, match="channel"):
        SigMFReader(tmp_path, channel=bad_channel)
