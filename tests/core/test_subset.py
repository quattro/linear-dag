import numpy as np
import polars as pl
import pytest
import h5py

from scipy.sparse import csc_matrix

from linear_dag import LinearARG, OneSparseMatrix
from linear_dag.core.lineararg import list_blocks, list_iids, load_variant_info


def assert_genotypes(graph, expected):
    assert graph.shape == expected.shape
    assert isinstance(graph.A, OneSparseMatrix)
    n, m = expected.shape
    np.testing.assert_array_equal(graph @ np.eye(m), expected)
    np.testing.assert_array_equal(np.eye(n) @ graph, expected)
    np.testing.assert_array_equal(graph @ np.ones(m), expected.sum(axis=1))
    np.testing.assert_array_equal(graph.allele_counts, expected.sum(axis=0))


@pytest.mark.parametrize("blosc", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
def test_subset_packed_metadata_roundtrip(linarg_h5_path, first_block_name, tmp_path, blocked, blosc):
    if blosc:
        pytest.importorskip("hdf5plugin")
    graph = LinearARG.read(linarg_h5_path, block=first_block_name, load_metadata=True)
    people = np.arange(graph.n_individuals) % 2 == 0
    sites = np.arange(graph.shape[1]) % 3 == 0
    subset = graph.subset(individual_mask=people, variant_mask=sites)
    expected = subset @ np.eye(subset.shape[1])
    info = subset.variants.collect()
    # Exercise non-ASCII and highly variable lengths without padding all rows.
    ids = ["é" if i % 2 else "long-" + "A" * 1000 for i in range(info.height)]
    subset.variants = info.with_columns(pl.Series("ID", ids)).lazy()
    path = tmp_path / "subset.h5"
    block = ("chr21_1_100" if blosc else "chr21:1-100") if blocked else None
    kwargs = {"block_info": {"chrom": "chr21", "start": 1, "end": 100}} if blocked else {}
    if blosc:
        subset.write_blosc(path, **kwargs)
    else:
        subset.write(path, **kwargs)
    loaded = LinearARG.read(path, block=block, load_metadata=True)
    assert_genotypes(loaded, expected)
    assert loaded.variants.collect().equals(subset.variants.collect())
    assert loaded.iids.equals(subset.iids)
    assert list_iids(path).to_list() == subset.iids.to_list()
    if blocked:
        assert list_blocks(path)["block_name"].to_list() == [block]
        assert load_variant_info(path, [block], columns="all").collect()["ID"].cast(pl.String).to_list() == ids
    else:
        assert list_blocks(path) is None
    with h5py.File(path, "r") as f:
        g = f[block] if blocked else f
        for name in ("CHROM", "ID", "REF", "ALT"):
            assert g[name].attrs["string_encoding"] == "packed_utf8_v1"
            assert g[name]["offsets"].dtype.kind == "u"
            assert g[name]["bytes"].dtype == np.uint8
        assert f["iids"].attrs["string_encoding"] == "packed_utf8_v1"


@pytest.mark.parametrize("drop", [False, True])
@pytest.mark.parametrize("axis", ["variants", "individuals", "both"])
def test_real_subset(linarg_h5_path, first_block_name, drop, axis):
    graph = LinearARG.read(linarg_h5_path, block=first_block_name, load_metadata=True)
    original = graph.A.to_csc()
    x = graph._matmat_scipy(np.eye(graph.shape[1]))
    info = graph.variants.collect()
    _ = graph.allele_frequencies, graph.num_nonunique_indices
    rng = np.random.default_rng(37)
    people = rng.random(graph.n_individuals) < 0.4 if axis != "variants" else np.ones(graph.n_individuals, bool)
    sites = rng.random(graph.shape[1]) < 0.4 if axis != "individuals" else np.ones(graph.shape[1], bool)
    rows = people.repeat(2)
    subset = graph.subset(
        individual_mask=people if axis != "variants" else None,
        variant_mask=sites if axis != "individuals" else None,
        remove_monomorphic=drop,
    )
    kept = sites & (np.ptp(x[rows], axis=0) > 0) if drop else sites
    expected = x[rows][:, kept]
    assert_genotypes(subset, expected)
    assert subset.n_individuals == people.sum()
    assert subset.iids.equals(graph.iids.filter(rows))
    assert subset.variants.collect().equals(info.filter(kept))
    np.testing.assert_array_equal(subset.flip, graph.flip[kept])
    np.testing.assert_array_equal(subset.number_of_carriers(), graph.number_of_carriers(people)[kept])
    np.testing.assert_array_equal(subset.number_of_heterozygotes(), graph.number_of_heterozygotes(people)[kept])
    np.testing.assert_array_equal(subset.diploid_dosage_rmatmat(np.eye(people.sum())).T, expected[::2] + expected[1::2])
    assert subset.nnz < graph.nnz
    assert subset.A.shape[0] < graph.A.shape[0]
    assert (graph.A.to_csc() != original).nnz == 0
    assert graph.variants.collect().equals(info)
    assert_genotypes(graph, x)


def make_graph(n, edges, sites, flips, rows=2):
    # Each edge is (parent, child, weight). Sample nodes are in reverse order.
    a = np.zeros((n, n), dtype=np.int32)
    for parent, child, weight in edges:
        a[child, parent] = weight
    return LinearARG(csc_matrix(a), np.array(sites, np.int32), np.array(flips, bool), rows)


def test_signed_cancellation_in_both_directions():
    # Node 2 has zero signed sum from the two variants AND to the two
    # samples. Deleting it changes both genotypes despite both zeros.
    g = make_graph(5, [(0, 2, 1), (1, 2, -1), (2, 3, 1), (2, 4, -1), (1, 3, 1), (0, 4, 1)], [0, 1], [0, 0])
    assert_genotypes(g.subset(), np.array([[0, 1], [1, 0]]))


def test_weighted_contraction_chain_and_cancellation():
    g = make_graph(6, [(0, 1, 2), (1, 2, -2), (2, 4, 1), (0, 4, 5), (0, 3, 1), (3, 5, -1), (0, 5, 1)], [0], [0])
    small = g.subset()
    assert g.nnz == 7
    assert small.nnz == 1
    assert small.A.shape == (3, 3)
    assert_genotypes(small, np.array([[0], [1]]))


def test_unrepresentable_contraction_keeps_exact_graph():
    # Parallel paths cancel only at the output. The intermediate bypass
    # would require an edge of weight 2**32.
    g = make_graph(6, [(0, 1, 1), (1, 2, 65536), (2, 4, 65536), (0, 3, -65536), (3, 4, 65536), (0, 4, 1)], [0], [0])
    assert_genotypes(g.subset(), np.array([[0], [1]]))
    np.testing.assert_array_equal(g.subset().A.to_csc().toarray(), g.A.to_csc().toarray())


@pytest.mark.parametrize("drop", [False, True])
def test_shared_endpoints_and_fixed_alleles(drop):
    g = make_graph(6, [(0, 5, 1), (1, 3, 1)], [0, 0, 1, 1, 2, 5], [0, 1, 0, 1, 1, 0], rows=4)
    g.iids = pl.Series(["a", "a", "b", "b"])
    x = g @ np.eye(6)
    for person in (0, 1):
        rows = np.arange(4) // 2 == person
        sites = np.ptp(x[rows], axis=0) > 0 if drop else np.ones(6, bool)
        result = g.remove_samples([g.iids[2 - 2 * person]], remove_monomorphic=drop)
        assert_genotypes(result, x[rows][:, sites])
        np.testing.assert_array_equal(result.flip, g.flip[sites])
        assert result.iids.equals(g.iids.filter(rows))


def test_empty_and_isolated_endpoints():
    g = make_graph(5, [(0, 4, 1)], [0, 1], [0, 1], rows=2)
    # Even protected variant nodes need no edges when all rows are gone.
    chain = make_graph(4, [(0, 1, 1), (1, 2, 1)], [0, 1], [0, 1])
    assert chain.subset(individual_mask=[False]).nnz == 0
    fixed = g.subset(variant_mask=[False, True])
    assert fixed.nnz == 0
    assert_genotypes(fixed, np.ones((2, 1)))
    assert_genotypes(fixed.subset(remove_monomorphic=True), np.empty((2, 0)))
    assert_genotypes(g.subset(individual_mask=[False]), np.empty((0, 2)))
    assert_genotypes(g.subset(individual_mask=[False], remove_monomorphic=True), np.empty((0, 0)))


def test_round_trip_after_logical_filter(tmp_path, linarg_h5_path, first_block_name):
    g = LinearARG.read(linarg_h5_path, block=first_block_name, load_metadata=True)
    x = np.eye(g.n_samples) @ g
    info = g.variants.collect()
    sites = g.allele_frequencies < 0.1
    g.filter_variants_by_mask(sites)
    np.testing.assert_array_equal(g.allele_counts, x[:, sites].sum(axis=0))
    people = np.arange(g.n_individuals) % 3 == 1
    small = g.remove_samples([*g.iids[::2].filter(~people), "unknown"])
    path = tmp_path / "small.h5"
    small.write(path, compress_edge_weights=True)
    restored = LinearARG.read(path, load_metadata=True)
    assert restored.variants.collect().equals(info.filter(sites))
    assert restored.iids.equals(g.iids.filter(people.repeat(2)))
    assert restored.n_individuals == people.sum()
    assert_genotypes(restored, x[people.repeat(2)][:, sites])


def test_mixed_ploidy():
    g = make_graph(5, [(0, 4, 1), (0, 2, 1)], [0], [0], rows=4)
    g.sex = np.array([1, 2, 1])
    g.iids = pl.Series(["a", "b", "c"])
    result = g.subset(individual_mask=[True, True, False])
    np.testing.assert_array_equal(result.sex, [1, 2])
    assert result.iids.to_list() == ["a", "b"]
    assert result.add_individual_nodes().n_individuals == 2
    assert_genotypes(result, np.array([[1], [0], [1]]))


@pytest.mark.parametrize(
    "kwargs",
    [{"individual_mask": [True, False]}, {"variant_mask": [1]}, {"individual_mask": [[True]]}, {"variant_mask": []}],
)
def test_bad_masks(kwargs):
    g = make_graph(3, [], [0], [0])
    with pytest.raises(ValueError, match="mask"):
        g.subset(**kwargs)


def test_parallel_paths_share_destinations_across_columns():
    # Both input columns redirect into the same pair of output rows.
    # A cancellation for one column must not clear the other column's entry.
    g = make_graph(
        6,
        [(0, 2, 1), (0, 3, 1), (0, 4, -1), (1, 2, 1), (1, 3, 1), (1, 5, -1), (2, 4, 1), (3, 5, 1)],
        [0, 1],
        [0, 0],
    )
    result = g.subset()
    assert result.nnz == 2
    assert_genotypes(result, np.eye(2))


@pytest.mark.parametrize("positions", [[12, 13], np.array([b"12", b"13"], dtype="S10")])
def test_fixed_width_alleles_and_ids(tmp_path, positions):
    import h5py

    path = tmp_path / "variants.h5"
    with h5py.File(path, "w") as f:
        f["POS"] = positions
        f["CHROM"] = np.array([b"chr22", b"chr22"])
        f["ID"] = np.array([b"id1", b"id23"])
        f["REF"] = np.array([b"A", b"C"])
        f["ALT"] = np.array([b"T", b"G" * 4096])
    info = LinearARG.read_variant_info(path).collect()
    assert info.rows() == [("chr22", 12, "id1", "A", "T"), ("chr22", 13, "id23", "C", "G" * 4096)]


def test_explicit_zero_does_not_keep_dead_path():
    g = make_graph(4, [(0, 1, 1), (1, 3, -1)], [0], [1])
    g.A.nonunit_values[0] = 0
    small = g.subset()
    assert small.A.shape == (3, 3)
    assert small.nnz == 0
    assert_genotypes(small, np.ones((2, 1)))


def test_interleaved_haplotypes_fail_before_individual_selection(test_data_dir):
    g = LinearARG.from_vcf(test_data_dir / "1kg_small.vcf", include_samples=[0, 2, 1, 3])
    with pytest.raises(ValueError, match="Haplotype IDs disagree"):
        g.subset(individual_mask=[True, False])


def test_inspecting_lazy_index_before_first_product(linarg_h5_path, first_block_name):
    g = LinearARG.read(linarg_h5_path, block=first_block_name).subset()
    assert g.num_nonunique_indices is None
    x = np.ones((g.shape[1], 3))
    np.testing.assert_array_equal(g @ x, g._matmat_scipy(x))
    assert g.num_nonunique_indices > 0


def test_cancellation_exposes_single_child():
    g = make_graph(6, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 5, 1), (1, 4, 1), (2, 5, -1)], [0], [0])
    small = g.subset()
    assert small.nnz == small.subset().nnz == 1
    assert_genotypes(small, np.array([[0], [1]]))


def test_remove_sample_iterables(linarg_h5_path, first_block_name):
    g = LinearARG.read(linarg_h5_path, block=first_block_name)
    for ids in ({g.iids[0]}, iter([g.iids[0]])):
        assert g.remove_samples(ids).n_samples == g.n_samples - 2
