"""File-handler that reads a directory of SigMF IQ recordings.

Each SigMF recording stores ``elements_per_file`` whole IQ records; every
record contains ``num_iq_samples`` complex samples.
"""

import bisect
import json
from pathlib import Path
from typing import ClassVar

import numpy as np

from torchsig.signals.signal_types import Signal

from .metadata_reader import MetadataReader

__all__ = ["SigMFReader"]


class SigMFReader(MetadataReader):
    """Read a directory that contains a TorchSig-compatible SigMF dataset.

    Required files
    --------------
    * ``*.sigmf-data`` - binary IQ sample files.
    * ``*.sigmf-meta`` - SigMF metadata files associated with the data files.
    * ``metadata.csv`` - one row per element, not per IQ sample.
    * Optional ``info.json`` - dataset-level TorchSig metadata such as
      ``num_iq_samples``, ``elements_per_file``, dataset size, class list,
      sample rate, and dtype.

    Public API
    ----------
    ``reader.read(i)`` returns the i-th IQ record as a
    ``torchsig.signals.Signal`` whose ``data`` attribute is a ``complex64``
    array of shape ``(num_iq_samples,)`` for single-channel recordings (or when
    ``channel`` is specified) and ``(num_channels, num_iq_samples)`` for
    multi-channel recordings when ``channel=None``.
    """

    DEFAULT_DTYPE = "cf32_le"

    SIGMF_DTYPE_MAP: ClassVar[dict[str, np.dtype]] = {
        "cf32_le": np.dtype("<c8"),
        "cf32_be": np.dtype(">c8"),
        "ci16_le": np.dtype([("i", "<i2"), ("q", "<i2")]),
        "ci16_be": np.dtype([("i", ">i2"), ("q", ">i2")]),
        "ci8": np.dtype([("i", "i1"), ("q", "i1")]),
        "cu8": np.dtype([("i", "u1"), ("q", "u1")]),
    }

    def __init__(self, root: str | Path, *, channel: int | None = None) -> None:
        self.elements_per_file: int = 0
        self.num_iq_samples: int = 0
        super().__init__(root)
        self.root = Path(self.root).resolve()

        self.data_files = sorted(self.root.rglob("*.sigmf-data"), key=str)
        if not self.data_files:
            raise FileNotFoundError(f"No .sigmf-data files found in {self.root}")

        self.meta_files = {path.with_suffix(".sigmf-data"): path for path in self.root.rglob("*.sigmf-meta")}

        self.sigmf_metadata = [self._load_sigmf_meta(path) for path in self.data_files]
        self.sample_dtype = self._resolve_dtype()
        self.numpy_dtype = self._numpy_dtype(self.sample_dtype)
        self.num_channels = self._resolve_num_channels()
        self.channel = self._validate_channel(channel, self.num_channels)
        self.frame_bytes = self.numpy_dtype.itemsize * self.num_channels

        if not self.num_iq_samples or not self.elements_per_file:
            first_samples = self._num_complex_samples(self.data_files[0])

            if not self.elements_per_file:
                if self.dataset_size > 0 and not self.dataset_size % len(self.data_files):
                    self.elements_per_file = self.dataset_size // len(self.data_files)
                else:
                    self.elements_per_file = 1

            if not self.num_iq_samples:
                if first_samples % self.elements_per_file:
                    raise ValueError("Cannot infer num_iq_samples: first SigMF data file does not contain a whole number of elements.")
                self.num_iq_samples = first_samples // self.elements_per_file

        if not self.num_iq_samples:
            raise ValueError("Cannot infer num_iq_samples: SigMF data files contain no complex samples.")

        self.file_start_indices: list[int] = []
        cum = 0

        for data_file in self.data_files:
            samples = self._num_complex_samples(data_file)
            if samples % self.num_iq_samples:
                raise ValueError(f"{data_file} contains {samples} complex samples, which is not a multiple of num_iq_samples={self.num_iq_samples}.")

            elements_in_file = samples // self.num_iq_samples
            if elements_in_file != self.elements_per_file:
                raise ValueError(f"{data_file} contains {elements_in_file} elements, expected {self.elements_per_file}.")

            self.file_start_indices.append(cum)
            cum += elements_in_file

        self.total_elements = cum
        if self.dataset_size != self.total_elements:
            raise ValueError(f"Metadata contains {self.dataset_size} elements, but SigMF files contain {self.total_elements}.")

    def read(self, idx: int) -> Signal:
        """Read one dataset element by global element index."""
        self.validate_index(idx)

        file_idx = bisect.bisect_right(self.file_start_indices, idx) - 1
        element_offset = idx - self.file_start_indices[file_idx]
        data_path = self.data_files[file_idx]

        start_sample = element_offset * self.num_iq_samples
        raw = np.fromfile(
            data_path,
            dtype=self.numpy_dtype,
            count=self.num_iq_samples * self.num_channels,
            offset=start_sample * self.frame_bytes,
        )

        complex_vec = self._to_complex64(raw)
        if self.num_channels > 1:
            complex_vec = np.ascontiguousarray(complex_vec.reshape(self.num_iq_samples, self.num_channels).T)
            if self.channel is not None:
                complex_vec = np.ascontiguousarray(complex_vec[self.channel])
        metadata = self.load_row(idx, self.class_list)

        return Signal(
            data=complex_vec,
            duration_in_samples=self.num_iq_samples,
            component_signals=[],
            metadata=metadata,
        )

    def __len__(self) -> int:
        """Number of elements in the dataset."""
        return self.dataset_size

    def _load_sigmf_meta(self, data_path: Path) -> dict:
        meta_path = data_path.with_suffix(".sigmf-meta")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing SigMF metadata file for {data_path}")

        with meta_path.open() as f:
            return json.load(f)

    def _resolve_dtype(self) -> str:
        for meta in self.sigmf_metadata:
            datatype = meta.get("global", {}).get("core:datatype")
            if datatype:
                return datatype

        return getattr(self, "datatype", self.DEFAULT_DTYPE)

    def _numpy_dtype(self, sigmf_dtype: str) -> np.dtype:
        try:
            return self.SIGMF_DTYPE_MAP[sigmf_dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported SigMF datatype: {sigmf_dtype}") from exc

    def _resolve_num_channels(self) -> int:
        resolved: int | None = None
        for meta in self.sigmf_metadata:
            raw_ch = meta.get("global", {}).get("core:num_channels", 1)
            if raw_ch is None:
                raw_ch = 1
            if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch <= 0:
                raise ValueError(f"core:num_channels must be a positive integer, got {raw_ch!r}")
            if resolved is None:
                resolved = raw_ch
            elif raw_ch != resolved:
                raise ValueError(f"Inconsistent core:num_channels across SigMF files: expected {resolved}, got {raw_ch}")
        return 1 if resolved is None else resolved

    @staticmethod
    def _validate_channel(channel: int | None, num_channels: int) -> int | None:
        if channel is None:
            return None
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
            raise ValueError(f"channel must be a non-negative integer or None, got {channel!r}")
        if channel >= num_channels:
            raise ValueError(f"channel {channel} out of range for core:num_channels={num_channels}")
        return channel

    def _num_complex_samples(self, data_path: Path) -> int:
        size_bytes = data_path.stat().st_size
        if size_bytes % self.frame_bytes:
            if self.num_channels == 1:
                raise ValueError(f"{data_path} size is not divisible by dtype size {self.numpy_dtype.itemsize}.")
            raise ValueError(f"{data_path} size is not divisible by frame size {self.frame_bytes} ({self.numpy_dtype.itemsize} bytes/sample x {self.num_channels} channels).")

        return size_bytes // self.frame_bytes

    def _to_complex64(self, raw: np.ndarray) -> np.ndarray:
        if raw.dtype.fields is None:
            return raw.astype(np.complex64, copy=False)
        if raw.dtype.fields["i"][0].kind == "u":
            # cu8 stores unsigned [0, 255] centered at 127.5 so 127/128 silence reads near 0.
            offset = np.float32(127.5)
            scale = np.float32(127.5)
            return (((raw["i"].astype(np.float32) - offset) + 1j * (raw["q"].astype(np.float32) - offset)) / scale).astype(np.complex64)

        return (raw["i"].astype(np.float32) + 1j * raw["q"].astype(np.float32)).astype(np.complex64)
