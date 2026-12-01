from importlib.metadata import PackageNotFoundError, version  # pragma: no cover

# annoying 'as' notation to avoid warnings/errors about unused imports...
from .association import (
    get_gwas_beta_se as get_gwas_beta_se,
    randomized_haseman_elston as randomized_haseman_elston,
    run_gwas as run_gwas,
)
from .core import (
    BrickGraph as BrickGraph,
    GRMOperator as GRMOperator,
    linear_arg_from_genotypes as linear_arg_from_genotypes,
    LinearARG as LinearARG,
    list_blocks as list_blocks,
    OneSparseMatrix as OneSparseMatrix,
    ParallelOperator as ParallelOperator,
)
from .edge_weights import decompress_edge_weights_file as decompress_edge_weights_file
from .genotype import (
    apply_maf_threshold as apply_maf_threshold,
    binarize as binarize,
    compute_af as compute_af,
    flip_alleles as flip_alleles,
    read_vcf as read_vcf,
)
from .rare_variants import (
    augment_rare_variants_file as augment_rare_variants_file,
    AugmentationStats as AugmentationStats,
    CarrierCall as CarrierCall,
    RareVariant as RareVariant,
    read_rare_variant_carriers as read_rare_variant_carriers,
    REUSE_POLICIES as REUSE_POLICIES,
    ReusePolicy as ReusePolicy,
)
from .structure import (
    pca as pca,
    svd as svd,
)

try:
    # Change here if project is renamed and does not equal the package name
    dist_name = __name__
    __version__ = version(dist_name)
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError
