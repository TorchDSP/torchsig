"""Tests for shared HDF5 filter option construction."""

import pytest

from torchsig.utils.file_handlers.hdf5_filters import dataset_filter_kwargs


@pytest.mark.parametrize(
    ("compression", "options", "shuffle", "checksum", "chunks", "expected"),
    [
        ("lzf", 7, True, True, False, {"compression": "lzf", "shuffle": True, "fletcher32": True}),
        ("gzip", 4, False, True, False, {"compression": "gzip", "compression_opts": 4, "fletcher32": True}),
        (None, 4, True, False, False, {"shuffle": True}),
        (None, None, False, False, True, {"chunks": True}),
        ("lzf", None, False, False, True, {"compression": "lzf", "chunks": True}),
    ],
)
def test_dataset_filter_kwargs_preserves_backend_options(compression, options, shuffle, checksum, chunks, expected):
    assert dataset_filter_kwargs(compression, options, shuffle, checksum, chunks=chunks) == expected


def test_dataset_filter_kwargs_only_chunks_when_filters_are_active():
    assert dataset_filter_kwargs(None, None, False, False, chunks_if_filtered=True) == {}
    assert dataset_filter_kwargs("lzf", None, False, False, chunks_if_filtered=True) == {
        "compression": "lzf",
        "chunks": True,
    }
