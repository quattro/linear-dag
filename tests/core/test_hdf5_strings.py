import h5py
import numpy as np

from linear_dag.core._hdf5_strings import read_strings, write_strings


def test_packed_variable_width_strings_avoid_heap_overhead(tmp_path):
    values = ["A", "é", "", "ACT" * 1000] * 2500
    expected = [v.encode("utf-8") for v in values]
    packed = tmp_path / "packed.h5"
    legacy = tmp_path / "legacy.h5"
    with h5py.File(packed, "w") as f:
        write_strings(f, "values", values, compression="gzip", shuffle=True)
    with h5py.File(legacy, "w") as f:
        f.create_dataset("values", data=values, dtype=h5py.string_dtype("utf-8"), compression="gzip")
    with h5py.File(packed, "r") as f:
        assert read_strings(f["values"]).tolist() == expected
        allocated = sum(d.id.get_storage_size() for d in f["values"].values())
    with h5py.File(legacy, "r") as f:
        assert read_strings(f["values"]).tolist() == expected
    # Chunk indices and ordinary HDF5 headers are not dataset payload.
    assert packed.stat().st_size - allocated < legacy.stat().st_size / 100
    assert packed.stat().st_size < legacy.stat().st_size / 10


def test_packed_empty_and_fixed_width_legacy(tmp_path):
    with h5py.File(tmp_path / "data.h5", "w") as f:
        write_strings(f, "empty", [], compression="gzip")
        f.create_dataset("fixed", data=np.array([b"a", b"longer"], dtype="S6"))
        assert read_strings(f["empty"]).size == 0
        assert read_strings(f["fixed"]).tolist() == [b"a", b"longer"]
