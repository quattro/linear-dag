"""Versioned, chunk-compressible storage for variable-width UTF-8 strings."""

import h5py
import numpy as np

PACKED_STRING_ENCODING = "packed_utf8_v1"


def write_strings(parent, name, values, **filters):
    """Store strings as two numeric datasets without using an HDF5 heap."""
    strings = [value.encode("utf-8") if isinstance(value, str) else bytes(value) for value in values]
    offsets = np.empty(len(strings) + 1, dtype=np.uint64)
    offsets[0] = 0
    lengths = np.fromiter(map(len, strings), dtype=np.uint64, count=len(strings))
    np.cumsum(lengths, out=offsets[1:])
    payload = np.frombuffer(b"".join(strings), dtype=np.uint8)
    field = parent.create_group(name)
    field.attrs["string_encoding"] = PACKED_STRING_ENCODING
    if offsets[-1] <= np.iinfo(np.uint32).max:
        offsets = offsets.astype(np.uint32)
    field.create_dataset("offsets", data=offsets, **filters)
    field.create_dataset("bytes", data=payload, **filters)


def read_strings(field):
    """Read packed strings or legacy fixed-width and variable-length datasets."""
    if isinstance(field, h5py.Dataset):
        return field[:]
    if field.attrs.get("string_encoding") != PACKED_STRING_ENCODING:
        raise ValueError(f"Unknown string encoding in {field.name}")
    offsets = field["offsets"][:]
    payload = field["bytes"][:].tobytes()
    if (not len(offsets) or offsets[0] != 0 or offsets[-1] != len(payload)
            or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError(f"Invalid string offsets in {field.name}")
    return np.fromiter(
        (payload[start:end] for start, end in zip(offsets[:-1], offsets[1:])),
        dtype=object, count=len(offsets) - 1,
    )
