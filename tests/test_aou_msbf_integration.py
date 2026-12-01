import numpy as np
import pytest

from linear_dag import augment_rare_variants_file, LinearARG


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("method", ["legacy", "msbf"])
@pytest.mark.parametrize("policy", ["existing_then_batch", "batch_only", "none"])
def test_augment_native_multiallelic_graph(test_data_dir, tmp_path, method, policy, compressed):
    original, genotypes = LinearARG.from_vcf(
        test_data_dir / "multiallelic_split.vcf",
        split_multiallelics=True,
        recombination_method=method,
        return_genotypes=True,
    )
    input_h5 = tmp_path / "input.h5"
    output_h5 = tmp_path / "augmented.h5"
    graph = original.add_individual_nodes()
    assert -1 in graph.A.nonunit_values
    graph.write(input_h5, block_info={"chrom": "1", "start": 1, "end": 1000}, compress_edge_weights=compressed)
    carriers = tmp_path / "carriers.tsv"
    carriers.write_text(
        "CHROM\tPOS\tID\tREF\tALT\tIID\tDOSAGE\n"
        "1\t170\tsingleton\tA\tC\tS2\t1\n"
        "1\t180\tdoubleton\tA\tG\tS3\t2\n"
    )
    stats = augment_rare_variants_file(input_h5, carriers, output_h5, reuse_policy=policy)
    assert stats.variants_added == 2
    assert stats.file_repack_seconds > 0
    result = LinearARG.read(output_h5, block="1:1-1000", load_metadata=True)
    haplotypes = result @ np.eye(result.shape[1])
    np.testing.assert_array_equal(haplotypes[:, :-2], genotypes.toarray())
    dosage = haplotypes[0::2] + haplotypes[1::2]
    np.testing.assert_array_equal(dosage[:, -2:], [[0, 0], [1, 0], [0, 2], [0, 0]])
    np.testing.assert_array_equal(result.T @ np.eye(result.shape[0]), haplotypes.T)
