"""Shared dataset filter options for TorchSig HDF5 writers."""

from __future__ import annotations

from typing import Any

__all__ = ["dataset_filter_kwargs"]


def dataset_filter_kwargs(
    compression: str | None,
    compression_opts: int | None,
    shuffle: bool,
    fletcher32: bool,
    *,
    chunks: bool = False,
    chunks_if_filtered: bool = False,
) -> dict[str, Any]:
    """Build HDF5 filter options while retaining backend chunk policy."""
    kwargs: dict[str, Any] = {}
    if compression is not None:
        kwargs["compression"] = compression
        if compression != "lzf" and compression_opts is not None:
            kwargs["compression_opts"] = compression_opts
    if shuffle:
        kwargs["shuffle"] = True
    if fletcher32:
        kwargs["fletcher32"] = True
    if chunks or (chunks_if_filtered and kwargs):
        kwargs["chunks"] = True
    return kwargs
