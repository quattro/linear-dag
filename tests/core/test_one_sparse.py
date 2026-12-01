import h5py
import numpy as np
import pytest

from scipy.sparse import csc_matrix

from linear_dag import decompress_edge_weights_file, LinearARG, OneSparseMatrix
from linear_dag.association.blup import blup


def test_one_sparse_roundtrip_preserves_csc(linarg_h5_path, first_block_name):
    linarg = LinearARG.read(linarg_h5_path, block=first_block_name)
    assert isinstance(linarg.A, OneSparseMatrix)
    original = linarg.A.to_csc()
    compressed = OneSparseMatrix.from_csc(original)

    restored = compressed.to_csc()

    assert np.array_equal(restored.indptr, original.indptr)
    assert np.array_equal(restored.indices, original.indices)
    assert np.array_equal(restored.data, original.data)
    assert compressed.edge_weight_nbytes < original.data.nbytes


def test_compressed_lineararg_products_match_default(linarg_h5_path, first_block_name):
    compressed = LinearARG.read(linarg_h5_path, block=first_block_name, compress_edge_weights=True)
    default = compressed.copy()
    default.A = compressed.A.to_csc()
    rng = np.random.default_rng(42)

    variant_vector = rng.standard_normal(default.shape[1])
    sample_vector = rng.standard_normal(default.shape[0])
    variant_matrix = rng.standard_normal((default.shape[1], 7)).astype(np.float32)
    sample_matrix = rng.standard_normal((default.shape[0], 7)).astype(np.float32)

    assert np.allclose(compressed._matvec(variant_vector), default._matvec(variant_vector))
    assert np.allclose(compressed._rmatvec(sample_vector), default._rmatvec(sample_vector))
    assert np.allclose(compressed._matmat(variant_matrix), default._matmat(variant_matrix))
    assert np.allclose(compressed._rmatmat(sample_matrix), default._rmatmat(sample_matrix))


def test_default_hdf5_roundtrip_uses_legacy_compatible_schema(tmp_path, linarg_h5_path, first_block_name):
    linarg = LinearARG.read(linarg_h5_path, block=first_block_name)
    path = tmp_path / "default.h5"

    linarg.write(path, save_allele_counts=False)

    with h5py.File(path, "r") as file:
        assert "data" in file
        assert "edge_weight_encoding" not in file.attrs
        legacy_adjacency = csc_matrix(
            (file["data"][:], file["indices"][:], file["indptr"][:]),
            shape=(file.attrs["n"], file.attrs["n"]),
        )

    assert np.array_equal(legacy_adjacency.data, linarg.A.data)

    reloaded = LinearARG.read(path)
    assert isinstance(reloaded.A, OneSparseMatrix)
    assert np.array_equal(reloaded.A.to_csc().data, linarg.A.to_csc().data)


def test_explicit_compressed_hdf5_write_roundtrip(tmp_path, linarg_h5_path, first_block_name):
    linarg = LinearARG.read(linarg_h5_path, block=first_block_name)
    path = tmp_path / "compressed.h5"

    linarg.write(path, save_allele_counts=False, compress_edge_weights=True)

    with h5py.File(path, "r") as file:
        assert "data" not in file
        assert file.attrs["edge_weight_encoding"] == "one_sparse_v1"
        assert "nonunit_edge_indices" in file
        assert "nonunit_values" in file

    reloaded = LinearARG.read(path)
    assert isinstance(reloaded.A, OneSparseMatrix)
    assert np.array_equal(reloaded.A.to_csc().data, linarg.A.to_csc().data)


def test_add_individual_nodes_returns_compressed_lineararg(linarg_h5_path, first_block_name):
    linarg = LinearARG.read(linarg_h5_path, block=first_block_name)

    with_individuals = linarg.add_individual_nodes()

    assert isinstance(with_individuals.A, OneSparseMatrix)


def test_blup_matches_scipy_adjacency_adapter(linarg_h5_path, first_block_name):
    compressed = LinearARG.read(linarg_h5_path, block=first_block_name)
    scipy_backed = compressed.copy()
    scipy_backed.A = compressed.A.to_csc()
    phenotype = np.random.default_rng(123).standard_normal(compressed.shape[0])

    np.testing.assert_allclose(
        blup(compressed, 0.5, phenotype),
        blup(scipy_backed, 0.5, phenotype),
        rtol=1e-6,
        atol=1e-6,
    )


def test_common_csc_read_operations_remain_available(linarg_h5_path, first_block_name):
    linarg = LinearARG.read(linarg_h5_path, block=first_block_name)
    adjacency = linarg.A.to_csc()
    vector = np.random.default_rng(456).standard_normal(adjacency.shape[1])

    assert np.array_equal(linarg.A.data, adjacency.data)
    np.testing.assert_allclose(linarg.A @ vector, adjacency @ vector)
    np.testing.assert_allclose(vector @ linarg.A, vector @ adjacency)


@pytest.mark.parametrize("blosc", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_decompress_edge_weights_copy(tmp_path, linarg_h5_path, first_block_name, grouped, blosc):
    graph = LinearARG.read(linarg_h5_path, block=first_block_name, load_metadata=not blosc)
    source = tmp_path / "compressed.h5"
    output = tmp_path / "explicit.h5"
    block_info = {"chrom": "1", "start": 1, "end": 1000} if grouped else None
    if blosc:
        pytest.importorskip("hdf5plugin")
        graph.write_blosc(source, block_info=block_info, compress_edge_weights=True)
    else:
        graph.write(source, block_info=block_info, compress_edge_weights=True)
    block = ("1_1_1000" if blosc else "1:1-1000") if grouped else "/"
    expected_weights = graph.A.data
    assert np.any(expected_weights < 0)
    with h5py.File(source, "r+") as h5:
        h5.create_group("provenance").attrs["run"] = "original"
        h5[block]["indices"].attrs["custom"] = 17
        if grouped:
            h5.copy(block, "other")
    source.chmod(0o440)
    source_bytes = source.read_bytes()

    decompress_edge_weights_file(source, output, block=block if grouped else None)

    assert output.stat().st_mode == source.stat().st_mode

    assert source.read_bytes() == source_bytes
    with h5py.File(source) as before, h5py.File(output) as after:
        group = after[block]
        np.testing.assert_array_equal(group["data"][:], expected_weights)
        assert "edge_weight_encoding" not in group.attrs
        assert "nonunit_values" not in group and "nonunit_edge_indices" not in group
        assert after["provenance"].attrs["run"] == "original"
        assert group["indices"].attrs["custom"] == 17
        np.testing.assert_array_equal(before["iids"][:], after["iids"][:])
        for name, value in before[block].attrs.items():
            if name != "edge_weight_encoding":
                np.testing.assert_array_equal(group.attrs[name], value)
        for name, dataset in before[block].items():
            if isinstance(dataset, h5py.Dataset) and name not in {"nonunit_values", "nonunit_edge_indices"}:
                np.testing.assert_array_equal(group[name][:], dataset[:])
                assert group[name].dtype == dataset.dtype
        if grouped:
            assert after["other"].attrs["edge_weight_encoding"] == "one_sparse_v1"
            assert "data" not in after["other"]

    restored = LinearARG.read(output, block=block, load_metadata=not blosc)
    np.testing.assert_array_equal(restored @ np.ones(graph.shape[1]), graph @ np.ones(graph.shape[1]))
    # A second pass covers already-explicit input and whole-file conversion of mixed layouts.
    all_explicit = tmp_path / "all.h5"
    decompress_edge_weights_file(output, all_explicit)
    with h5py.File(all_explicit) as h5:
        np.testing.assert_array_equal(h5[block]["data"][:], expected_weights)
        if grouped:
            np.testing.assert_array_equal(h5["other/data"][:], expected_weights)


def test_decompress_edge_weights_failure_leaves_files_intact(tmp_path, linarg_h5_path, first_block_name):
    graph = LinearARG.read(linarg_h5_path, block=first_block_name)
    source = tmp_path / "source.h5"
    output = tmp_path / "output.h5"
    graph.write(source, compress_edge_weights=True)
    with h5py.File(source, "r+") as h5:
        h5["nonunit_edge_indices"][0] = -1
    source_bytes = source.read_bytes()
    with pytest.raises(ValueError, match="in-range"):
        decompress_edge_weights_file(source, output)
    assert list(tmp_path.iterdir()) == [source]

    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        decompress_edge_weights_file(source, output)
    with pytest.raises(FileExistsError):
        decompress_edge_weights_file(source, source)
    assert output.read_bytes() == b"keep"
    assert source.read_bytes() == source_bytes
