import h5py
import numpy as np
import pytest

from linear_dag import LinearARG, OneSparseMatrix, ParallelOperator


@pytest.mark.parametrize("writer", ["write", "write_blosc"])
def test_explicit_weights_written_without_copying_topology(
    writer, linarg_h5_path, first_block_name, tmp_path, monkeypatch
):
    if writer == "write_blosc":
        pytest.importorskip("hdf5plugin")
    graph = LinearARG.read(linarg_h5_path, block=first_block_name)
    expected = graph.A.to_csc().data
    path = tmp_path / "graph.h5"

    def reject_copy(self):
        pytest.fail("Writing explicit weights should not copy the CSC topology")

    monkeypatch.setattr(OneSparseMatrix, "to_csc", reject_copy)
    getattr(graph, writer)(path)

    with h5py.File(path, "r") as stored:
        np.testing.assert_array_equal(stored["data"][:], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_heterozygotes_without_dense_weights(dtype, linarg_h5_path, first_block_name, monkeypatch):
    graph = LinearARG.read(linarg_h5_path, block=first_block_name)
    haplotypes = graph.T @ np.eye(graph.shape[0])
    heterozygotes = haplotypes[:, ::2] != haplotypes[:, 1::2]
    weights = np.random.default_rng(23).normal(size=(graph.n_individuals, 3)).astype(dtype)
    result = np.empty((graph.shape[1], 3), dtype=dtype)

    def reject_weights(self):
        pytest.fail("The compressed worker should not expand edge weights")

    monkeypatch.setattr(OneSparseMatrix, "data", property(reject_weights))
    ParallelOperator._worker_weighted_heterozygotes(graph, weights, result, None)

    np.testing.assert_allclose(result, heterozygotes @ weights, rtol=1e-5, atol=1e-5)
