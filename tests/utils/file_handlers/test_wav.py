import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from torchsig.utils.file_handlers import WAVReader


# ==============================================================================
# MOCK HELPER
# ==============================================================================
def create_mock_dataset(root: Path, num_files: int, elements_per_file: int, num_samples: int):
    """Helper to create a valid TorchSig-style WAV dataset on disk."""
    root.mkdir(parents=True, exist_ok=True)

    # 1. Create WAV files
    for f_idx in range(num_files):
        sub_dir = root / f"mod_{f_idx % 2}"
        sub_dir.mkdir(exist_ok=True)
        wav_path = sub_dir / f"file_{f_idx}.wav"

        total_frames = elements_per_file * num_samples
        data = np.zeros((total_frames, 2), dtype="float32")
        for e in range(elements_per_file):
            start = e * num_samples
            end = (e + 1) * num_samples
            # We use values > 1.0 to test that the reader doesn't clip
            data[start:end, 0] = f_idx + 0.1  # File 0: 0.1, File 1: 1.1
            data[start:end, 1] = f_idx + 0.2  # File 0: 0.2, File 1: 1.2

        # Use subtype='FLOAT' to prevent clipping values at +/- 1.0
        sf.write(wav_path, data, 48000, subtype="FLOAT")

    # 2. Create metadata.csv
    total_elements = num_files * elements_per_file
    with (root / "metadata.csv").open("w", encoding="utf-8") as f:
        f.writelines(f"{i},label_{i},0,48000\n" for i in range(total_elements))

    # 3. Create info.json
    info = {"num_iq_samples": num_samples, "elements_per_file": elements_per_file, "size": total_elements, "class_list": ["mod_0", "mod_1"], "sample_rate": 48000}
    with (root / "info.json").open("w") as f:
        json.dump(info, f)


# ==============================================================================
# TESTS
# ==============================================================================


def test_init_inference(tmp_path):
    """Test that num_iq_samples is inferred correctly when JSON is missing.
    If 2 files have 2 elements each, and total frames per file is 200,
    num_iq_samples MUST be 100.
    """
    num_files, elements, samples = 2, 2, 100
    create_mock_dataset(tmp_path, num_files, elements, samples)

    # REMOVE JSON to force inference
    (tmp_path / "info.json").unlink()

    # VERIFICATION: Ensure CSV actually has the right number of lines before initializing
    with (tmp_path / "metadata.csv").open() as f:
        lines = f.readlines()
        assert len(lines) == (num_files * elements), f"CSV should have {num_files * elements} lines, found {len(lines)}"

    reader = WAVReader(tmp_path)

    # Debugging prints if it fails again
    print(f"Dataset Size: {reader.dataset_size}")
    print(f"Files Found: {len(reader.wav_files)}")
    print(f"Elements Per File: {reader.elements_per_file}")

    assert reader.num_iq_samples == samples, f"Expected {samples}, got {reader.num_iq_samples}"


def test_init_preserves_explicit_sample_count_when_elements_are_inferred(tmp_path):
    create_mock_dataset(tmp_path, num_files=1, elements_per_file=2, num_samples=4)
    with (tmp_path / "info.json").open("w") as f:
        json.dump({"size": 2, "num_iq_samples": 2, "sample_rate": 48000}, f)

    reader = WAVReader(tmp_path)

    assert reader.elements_per_file == 2
    assert reader.num_iq_samples == 2
    assert reader.read(0).data.shape == (2,)


@pytest.mark.parametrize("field", ["num_iq_samples", "elements_per_file"])
def test_init_rejects_negative_layout_values(tmp_path, field):
    create_mock_dataset(tmp_path, num_files=1, elements_per_file=1, num_samples=4)
    with (tmp_path / "info.json").open("w") as f:
        json.dump({"size": 1, "sample_rate": 48000, field: -1}, f)

    with pytest.raises(ValueError, match=rf"field '{field}' must be nonnegative"):
        WAVReader(tmp_path)


def test_init_rejects_empty_audio_when_sample_count_cannot_be_inferred(tmp_path):
    sf.write(tmp_path / "empty.wav", np.empty((0, 2), dtype=np.float32), 48000, subtype="FLOAT")
    (tmp_path / "metadata.csv").write_text("0,BPSK,0,48000\n", encoding="utf-8")

    with pytest.raises(ValueError, match="positive num_iq_samples and elements_per_file"):
        WAVReader(tmp_path)


def test_read_single_element(tmp_path):
    """Verify that read(idx) retrieves the correct complex sample from the correct file."""
    num_files, elements, samples = 2, 3, 100
    create_mock_dataset(tmp_path, num_files, elements, samples)

    reader = WAVReader(tmp_path)

    # Element 4: File 0 (0,1,2), File 1 (3,4,5) -> should be in File 1
    sig = reader.read(4)

    assert sig.data.shape == (samples,)
    # File 1 has I=1.1, Q=1.2
    np.testing.assert_allclose(sig.data, 1.1 + 1.2j)


def test_recursive_rglob(tmp_path):
    """Test that files in subdirectories are found."""
    create_mock_dataset(tmp_path, 2, 1, 100)
    reader = WAVReader(tmp_path)
    assert len(reader.wav_files) == 2


def test_context_manager_closes_cached_handles(tmp_path):
    """Leaving a reader context deterministically closes its handles."""
    create_mock_dataset(tmp_path, 1, 1, 4)

    with WAVReader(tmp_path) as reader:
        reader.read(0)
        assert len(reader._audio_handles) == 1

    assert len(reader._audio_handles) == 0


def test_pickled_reader_has_no_live_handles(tmp_path):
    """Reader pickle state retains cache settings but no open handles."""
    create_mock_dataset(tmp_path, 1, 1, 4)
    reader = WAVReader(tmp_path, audio_handle_cache_size=3)
    reader.read(0)

    restored = pickle.loads(pickle.dumps(reader))

    assert restored.audio_handle_cache_size == 3
    assert len(restored._audio_handles) == 0
    np.testing.assert_array_equal(restored.read(0).data, reader.read(0).data)
