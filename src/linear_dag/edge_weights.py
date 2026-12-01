"""Restore the default LinearARG edge-weight layout in an HDF5 copy."""

import os
import shutil
import tempfile

from pathlib import Path

import h5py
import numpy as np


def _block_names(h5: h5py.File) -> list[str]:
    return [
        name
        for name in h5
        if isinstance(group := h5.get(name), h5py.Group) and ("variant_indices" in group or "n_samples" in group.attrs)
    ]


def _decompress_block_edge_weights(group: h5py.Group) -> None:
    encoding = group.attrs.get("edge_weight_encoding")
    if encoding is None and "data" in group:
        return
    if encoding != "one_sparse_v1" or "data" in group:
        raise ValueError(f"block {group.name} has an unrecognized or ambiguous edge-weight encoding")

    if not {"indices", "nonunit_edge_indices", "nonunit_values"}.issubset(group):
        raise ValueError(f"block {group.name} is missing one_sparse_v1 edge datasets")
    positions = group["nonunit_edge_indices"][:]
    values = group["nonunit_values"]
    n_edges = len(group["indices"])
    if positions.ndim != 1 or positions.dtype.kind not in "iu" or values.shape != positions.shape:
        raise ValueError(f"block {group.name} has invalid non-unit edge arrays")
    if values.dtype.kind != "i" or values.dtype.itemsize != 4:
        raise ValueError(f"block {group.name} requires int32 non-unit edge weights")
    if positions.size and (
        positions[0] < 0 or positions[-1] >= n_edges or np.any(positions[1:] <= positions[:-1])
    ):
        raise ValueError(f"block {group.name} requires sorted, unique, in-range non-unit edge indices")

    # HDF5 supplies ones for untouched chunks. Bound the dense buffer even
    # when consecutive exceptional edges are far apart in a large block.
    data = group.create_dataset("data", (n_edges,), dtype=np.int32, fillvalue=1, compression="gzip", shuffle=True)
    chunk_size = 1 << 20
    first = 0
    while first < len(positions):
        start = int(positions[first]) // chunk_size * chunk_size
        stop = min(start + chunk_size, n_edges)
        last = positions.searchsorted(stop)
        weights = np.ones(stop - start, dtype=np.int32)
        weights[positions[first:last] - start] = values[first:last]
        data[start:stop] = weights
        first = last
    del group["nonunit_edge_indices"]
    del group["nonunit_values"]
    del group.attrs["edge_weight_encoding"]


def decompress_edge_weights_file(input_h5: Path | str, output_h5: Path | str, *, block: str | None = None) -> None:
    """Copy a LinearARG HDF5 file and restore explicit CSC edge weights.

    The default converts the root graph and all top-level LinearARG block
    groups. A block already using the default `data` layout is copied as is.
    The output is installed atomically after conversion succeeds.

    **Arguments:**

    - `input_h5`: Source HDF5 file.
    - `output_h5`: New HDF5 file to create.
    - `block`: Optional group name to convert a single block, or `"/"` for
      the root graph.

    **Raises:**

    - `FileExistsError`: If the output path already exists.
    - `ValueError`: If the selection or its edge-weight encoding is invalid.
    """
    output = Path(output_h5)
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as workdir:
        staged = Path(workdir) / "copy.h5"
        shutil.copyfile(input_h5, staged)
        with h5py.File(staged, "r+") as h5:
            if block is None:
                names = (["/"] if "indptr" in h5 else []) + _block_names(h5)
            else:
                names = [block]
            if not names:
                raise ValueError("input HDF5 has no LinearARG blocks")
            for name in names:
                group = h5.get(name)
                if not isinstance(group, h5py.Group) or group.file != h5 or "indptr" not in group:
                    raise ValueError(f"expected a LinearARG block in this file at {name!r}")
                _decompress_block_edge_weights(group)
        shutil.copymode(input_h5, staged)
        # Publish without overwriting a destination created during conversion.
        os.link(staged, output)
