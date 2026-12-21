# lineararg.py
import logging
import os

from dataclasses import dataclass
from functools import cached_property
from os import PathLike
from typing import Optional, Union

import h5py

# import bed_reader as br
import numpy as np
import numpy.typing as npt
import polars as pl

from scipy.sparse import csc_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import aslinearoperator, LinearOperator, spsolve_triangular

from linear_dag.core.operators import get_pairing_matrix
from linear_dag.core.solve import get_carriers, get_nonunique_indices_csc
from linear_dag.genotype import read_vcf

from ._hdf5_strings import PACKED_STRING_ENCODING, read_strings, write_strings
from .digraph import DiGraph
from .linear_arg_inference import linear_arg_from_genotypes
from .one_sparse import OneSparseMatrix
from .one_summed_cy import linearize_brick_graph
from .solve import (
    _compact_paths,
    _contract_paths,
    _path_nodes,
    add_at,
    spsolve_backward_triangular,
    spsolve_backward_triangular_matmat,
    spsolve_backward_triangular_matmat_one_sparse,
    spsolve_backward_triangular_one_sparse,
    spsolve_forward_triangular,
    spsolve_forward_triangular_matmat,
    spsolve_forward_triangular_matmat_one_sparse,
    spsolve_forward_triangular_one_sparse,
    topological_sort,
)


@dataclass
class LinearARG(LinearOperator):
    """Sparse linear-operator representation of a LinearARG genotype matrix.

    Let $A$ denote the square sparse adjacency matrix over internal, variant,
    sample, and optional individual nodes. This class combines $A$ with
    variant/sample index arrays so the graph behaves like a genotype matrix
    $X \\in \\mathbb{R}^{n \\times p}$, where $n$ is the number of sample
    haplotypes and $p$ is the number of retained variants.

    !!! info

        [`linear_dag.core.lineararg.LinearARG`][] is a
        `scipy.sparse.linalg.LinearOperator`, not a materialized genotype
        matrix. Forward and reverse products solve sparse triangular systems on
        the graph instead of expanding $X$ densely.

        Sample nodes are stored at the tail of the graph. `shape` is derived
        from `sample_indices` and `variant_indices`, not directly from `A.shape`.

        `A` is stored as a
        [`linear_dag.core.one_sparse.OneSparseMatrix`][], with unit edge weights
        represented implicitly. Use `A.to_csc()` only at boundaries that
        require a SciPy sparse matrix.

    !!! Example

        ```python
        linarg = LinearARG.read("example.h5", block="1:1000-2000")
        x = np.ones((linarg.shape[1], 1), dtype=np.float32)
        y = linarg @ x
        ```
    """

    A: Union[csc_matrix, OneSparseMatrix]  # samples must descend from the final row/col
    variant_indices: npt.NDArray[np.int32]
    flip: npt.NDArray[np.bool_]
    n_samples: np.int32
    n_individuals: Optional[np.int32] = None
    variants: Optional[pl.LazyFrame] = None
    iids: Optional[pl.Series] = None
    nonunique_indices: Optional[npt.NDArray[np.int32]] = None
    sex: Optional[npt.NDArray[np.int32]] = None  # determines how individual_indices are handled
    # allele_counts: Optional[npt.NDArray[np.int32]] = None

    def __post_init__(self) -> None:
        if isinstance(self.A, csc_matrix):
            self.A = OneSparseMatrix.from_csc(self.A)
        elif not isinstance(self.A, OneSparseMatrix):
            raise TypeError("LinearARG adjacency must be a CSC or OneSparseMatrix")

        # SciPy's LinearOperator namespace checks expect subclasses to define
        # this attribute. LinearARG exposes shape/dtype as derived properties,
        # so it cannot call LinearOperator.__init__ directly.
        reference_operator = aslinearoperator(np.empty((0, 0), dtype=self.A.dtype))
        self._xp = getattr(reference_operator, "_xp", np)

    @cached_property
    def allele_counts(self) -> npt.NDArray[np.int32]:
        """Return per-variant alternate-allele counts across all sample rows.

        Let $X$ denote this operator viewed as a sample-by-variant genotype
        matrix. This property computes $\\mathbf{1}^\\top X$ once and caches the
        result.

        **Returns:**

        - Integer array with length `self.shape[1]`.
        """
        return np.ones(self.shape[0], dtype=np.int32) @ self

    def set_allele_counts(self, counts: npt.NDArray[np.int32]) -> None:
        """Inject precomputed allele counts into the cached-property slot.

        !!! info

            This is mainly used by HDF5 loading paths so downstream methods can
            reuse persisted allele counts without recomputing $\\mathbf{1}^\\top X$.

        **Arguments:**

        - `counts`: Per-variant allele counts aligned to the current variant order.

        **Returns:**

        - `None`.
        """
        object.__setattr__(self, "allele_counts", counts)

    @cached_property
    def allele_frequencies(self):
        """Return per-variant allele frequencies across all samples.

        Let $X$ denote the genotype operator and let $n$ denote the number of
        sample rows. The returned vector is
        $f = \\mathbf{1}^\\top X / n$.

        !!! info

            Frequencies are computed in the operator's current state, so
            filtering variants changes the length and alignment of the result.

        **Returns:**

        - NumPy array of allele frequencies with length `self.shape[1]`.
        """
        if self.allele_counts is None:  # if not precomputed
            return (np.ones(self.shape[0], dtype=np.int32) @ self) / self.shape[0]
        else:
            return self.allele_counts / self.shape[0]

    @property
    def individual_indices(self):
        """Return graph-node indices corresponding to individual nodes.

        **Returns:**

        - NumPy array of node indices for individual nodes.

        **Raises:**

        - `ValueError`: if this [`linear_dag.core.lineararg.LinearARG`][] has no
          individual nodes.
        """
        if self.n_individuals is None:
            raise ValueError("The linear ARG does not have individual nodes. Try running add_individual_nodes first.")
        return np.arange(self.A.shape[0] - self.n_individuals, self.A.shape[0], dtype=np.int32)

    @property
    def sample_indices(self):
        """Return graph-node indices corresponding to sample haplotype nodes.

        **Returns:**

        - NumPy array of sample-node indices ordered from first to last sample row.
        """
        if self.n_individuals is None:
            return np.arange(self.A.shape[0] - 1, self.A.shape[0] - self.n_samples - 1, -1, dtype=np.int32)
        else:
            return np.arange(
                self.A.shape[0] - self.n_individuals - 1,
                self.A.shape[0] - self.n_individuals - self.n_samples - 1,
                -1,
                dtype=np.int32,
            )

    @staticmethod
    def from_genotypes(
        genotypes: csc_matrix,
        flip: npt.NDArray[np.bool_],
        variant_info: pl.DataFrame = None,
        iids: Optional[list] = None,
        find_recombinations: bool = True,
        sex: Optional[npt.NDArray[np.int32]] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """Infer a [`linear_dag.core.lineararg.LinearARG`][] from phased genotypes.

        The input matrix is interpreted as phased haplotype rows and variant
        columns. The pipeline infers a brick graph, optionally inserts
        recombination nodes, removes disconnected internal nodes, and
        topologically reorders the result into the triangular layout expected by
        LinearARG matvec routines.

        !!! info

            `genotypes` must already be phased. Diploid semantics are recovered
            later by pairing adjacent haplotypes or by adding explicit
            individual nodes.

        **Arguments:**

        - `genotypes`: CSC matrix of phased haploid genotypes with shape `(n_samples, n_variants)`.
        - `flip`: Boolean per-variant mask indicating allele flips.
        - `variant_info`: Optional Polars dataframe with variant metadata.
        - `iids`: Optional identifiers corresponding to genotype rows.
        - `find_recombinations`: Whether to infer recombination nodes before linearization.
        - `sex`: Optional per-individual sex array for later individual-node expansion.
        - `logger`: Optional logger for timing/progress output.

        **Returns:**

        - Inferred [`linear_dag.core.lineararg.LinearARG`][] whose operator
          shape matches the input genotype matrix.

        **Raises:**

        - `TypeError`: Propagated from inference if `genotypes` is not CSC.
        """
        import time

        A, flip, variants_idx, samples_idx, variant_info = linear_arg_from_genotypes(
            genotypes, flip, variant_info, find_recombinations, logger=logger
        )

        if logger is not None:
            logger.info("Removing degree-zero nodes")
        t0 = time.time()
        A_filt, variants_idx_reindexed, samples_idx_reindexed = remove_degree_zero_nodes(A, variants_idx, samples_idx)
        t1 = time.time()
        if logger is not None:
            logger.info(f"  Time: {t1 - t0:.3f}s")

        if logger is not None:
            logger.info("Making triangular")
        t0 = time.time()
        A_tri, variants_idx_tri = make_triangular(A_filt, variants_idx_reindexed, samples_idx_reindexed)
        t1 = time.time()
        if logger is not None:
            logger.info(f"  Time: {t1 - t0:.3f}s")

        if logger is not None:
            logger.info("Creating LinearARG object")
        t0 = time.time()
        linarg = LinearARG(
            A_tri,
            variants_idx_tri,
            flip,
            len(samples_idx),
            None,
            variant_info.lazy(),
            iids=pl.Series(iids).cast(pl.String),
            sex=sex,
        )
        linarg.calculate_nonunique_indices()
        t1 = time.time()
        if logger is not None:
            logger.info(f"  Time: {t1 - t0:.3f}s")
        return linarg

    @staticmethod
    def from_vcf(
        path: Union[str, PathLike],
        phased: bool = True,
        region: Optional[str] = None,
        include_samples: Optional[list] = None,
        flip_minor_alleles: bool = False,
        return_genotypes: bool = False,
        logger: Optional[logging.Logger] = None,
        maf_filter: float = None,
        snps_only: bool = False,
        remove_multiallelics: bool = False,
    ) -> Union[tuple, "LinearARG"]:
        """Read a VCF/BCF, parse genotype calls, and infer a LinearARG.

        This is a convenience wrapper around
        `linear_dag.read_vcf` followed by
        [`linear_dag.core.lineararg.LinearARG.from_genotypes`][].

        !!! info

            When `phased=True`, each VCF sample contributes two haplotype rows,
            so returned `iids` are duplicated to stay aligned with operator rows.

        **Arguments:**

        - `path`: Path to VCF/BCF input.
        - `phased`: Whether the input genotypes are phased.
        - `region`: Optional region string passed to VCF reader.
        - `include_samples`: Optional row indices to keep after loading.
        - `flip_minor_alleles`: Whether to flip minor alleles during VCF parsing.
        - `return_genotypes`: Whether to return `(linarg, genotypes)` instead of only `linarg`.
        - `logger`: Optional logger for timing/progress output.
        - `maf_filter`: Optional MAF filter applied during VCF parsing.
        - `snps_only`: Whether to remove indels.
        - `remove_multiallelics`: Whether to exclude multiallelic sites instead
          of raising an error.

        **Returns:**

        - [`linear_dag.core.lineararg.LinearARG`][] or a tuple of
          ([`linear_dag.core.lineararg.LinearARG`][], `csc_matrix`) when
          `return_genotypes` is `True`.

        **Raises:**

        - `ValueError`: If no valid variants are found in the VCF after filtering,
          or if a multiallelic variant is encountered and `remove_multiallelics=False`.
        """
        import time

        if logger is not None:
            logger.info("Reading VCF")
        t0 = time.time()
        genotypes, flip, v_info, iids = read_vcf(
            path,
            phased,
            region,
            flip_minor_alleles,
            maf_filter=maf_filter,
            remove_indels=snps_only,
            remove_multiallelics=remove_multiallelics,
        )
        t1 = time.time()
        if logger is not None:
            logger.info(f"  Time: {t1 - t0:.3f}s")

        if genotypes is None:
            raise ValueError("No valid variants found in VCF")
        if logger is not None:
            logger.info(f"Number of variants: {genotypes.shape[1]}")

        if phased:
            iids = [id_ for id_ in iids for _ in range(2)]

        if include_samples:
            genotypes = genotypes[include_samples, :]
            iids = [iids[i] for i in include_samples]

        result = LinearARG.from_genotypes(genotypes, flip, v_info, iids=iids, logger=logger)

        return (result, genotypes) if return_genotypes else result

    @property
    def shape(self):
        """Return linear-operator shape `(n_samples, n_variants)`.

        **Returns:**

        - Two-tuple `(n_samples, n_variants)`.
        """
        n = len(self.sample_indices)
        m = len(self.variant_indices)
        return n, m

    @property
    def nnz(self):
        """Return number of non-zero entries in the adjacency matrix.

        **Returns:**

        - Integer number of non-zero entries.
        """
        return self.A.nnz

    @property
    def ndim(self):
        """Return dimensionality of the linear operator.

        **Returns:**

        - Integer `2`.
        """
        return 2

    @property
    def dtype(self):
        """Return element dtype of the underlying sparse adjacency matrix.

        **Returns:**

        - NumPy dtype object.
        """
        return self.A.dtype

    @property
    def mean_centered(self):
        """Return the centered genotype operator $X - \\mathbf{1} f^\\top$.

        Let $X$ denote this operator and let $f$ denote
        [`linear_dag.core.lineararg.LinearARG.allele_frequencies`][]. The
        returned operator subtracts each variant's sample mean from that
        variant column.

        **Returns:**

        - `LinearOperator` with column means removed.
        """
        mean = aslinearoperator(np.ones((self.shape[0], 1), dtype=np.float32)) @ aslinearoperator(
            self.allele_frequencies
        )
        return self - mean

    @property
    def normalized(self):
        """Return a variance-standardized genotype operator.

        Let $f_j$ denote the allele frequency for variant $j$. The returned
        operator applies the scaling
        $(X_j - f_j) / \\sqrt{f_j (1 - f_j)}$ columnwise, with zero-variance
        columns guarded by replacing $f_j (1-f_j)=0$ with `1`.

        !!! info

            This normalization matches the scaling used by downstream PCA/SVD
            and GRM routines in the package.

        **Returns:**

        - `LinearOperator` with centered, variance-standardized columns.
        """
        pq = self.allele_frequencies * (1 - self.allele_frequencies)
        pq[pq == 0] = 1
        return self.mean_centered @ aslinearoperator(diags(pq**-0.5))

    def number_of_heterozygotes(self, indiv_to_include: np.ndarray | None = None):
        """Count heterozygous carriers for each variant.

        !!! info
            This method requires individual nodes. Call `add_individual_nodes()`
            first when working from haplotype-only graphs.

        **Arguments:**

        - `indiv_to_include`: optional boolean mask over individuals.

        **Returns:**

        - Integer array of heterozygote counts per variant.

        **Raises:**

        - `ValueError`: if individual nodes are absent or mask dtype is not boolean.
        """
        if self.n_individuals is None:
            raise ValueError("The linear ARG does not have individual nodes. Try running add_individual_nodes first.")
        if indiv_to_include is None:
            indiv_to_include = np.ones(self.n_individuals, dtype=np.bool_)
        if indiv_to_include.dtype != np.bool_:
            raise ValueError("indiv_to_include must be a boolean array")

        # num_het = 2 * num_carriers - num_alleles
        vi = np.zeros(self.A.shape[0], dtype=np.float64)
        vi[self.individual_indices[indiv_to_include]] = 2
        vi[self.sample_indices[np.repeat(indiv_to_include, 2)]] = -1
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_one_sparse(self.A, vi)
        else:
            spsolve_backward_triangular(self.A, vi)
        return vi[self.variant_indices].astype(np.int32)

    def number_of_carriers(self, indiv_to_include: np.ndarray | None = None):
        """Count carriers for each variant in selected individuals.

        !!! info

            For flipped variants, this method reports carrier counts after applying
            the flip convention used by this
            [`linear_dag.core.lineararg.LinearARG`][].

        **Arguments:**

        - `indiv_to_include`: optional boolean mask over individuals.

        **Returns:**

        - Integer array of carrier counts per variant.

        **Raises:**

        - `ValueError`: if individual nodes are absent or mask dtype is not boolean.
        """
        if self.n_individuals is None:
            raise ValueError("The linear ARG does not have individual nodes. Try running add_individual_nodes first.")
        if indiv_to_include is None:
            indiv_to_include = np.ones(self.n_individuals, dtype=np.bool_)
        if indiv_to_include.dtype != np.bool_:
            raise ValueError("indiv_to_include must be a boolean array")
        # n1 + n2
        vi = np.zeros(self.A.shape[0], dtype=np.float64)
        vi[self.individual_indices[indiv_to_include]] = 1
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_one_sparse(self.A, vi)
        else:
            spsolve_backward_triangular(self.A, vi)
        alt_carriers = vi[self.variant_indices]

        if not np.any(self.flip):
            return alt_carriers.astype(np.int32)

        # n1 + 2*n2
        vh = np.zeros(self.A.shape[0], dtype=np.float64)
        vh[self.sample_indices[np.repeat(indiv_to_include, 2)]] = 1
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_one_sparse(self.A, vh)
        else:
            spsolve_backward_triangular(self.A, vh)
        hap_counts = vh[self.variant_indices]

        # handle flipped variants
        hom_alt = hap_counts - alt_carriers
        ref_carriers = np.sum(indiv_to_include) - hom_alt
        num_carriers = alt_carriers.copy()
        num_carriers[self.flip] = ref_carriers[self.flip]

        return num_carriers.astype(np.int32)

    def get_carriers_subset(self, variant_indices: npt.NDArray[np.int_], unphased: bool = False) -> csc_matrix:
        """Return sparse carrier indicators for a subset of variants.

        The result marks which sample rows descend from each requested variant
        node. When `unphased=True`, adjacent haplotype rows are collapsed to
        diploid individuals.

        !!! info

            `variant_indices` indexes the current operator column order, not the
            raw graph-node numbering.

        **Arguments:**

        - `variant_indices`: Indices into the variant dimension (`0` to `shape[1]-1`).
        - `unphased`: Whether to collapse paired haplotypes into diploid carriers.

        **Returns:**

        - CSC matrix of shape `(n_samples, len(variant_indices))` indicating carriers.
        """
        variant_node_indices = self.variant_indices[variant_indices]
        if self.n_individuals is None:
            A = self.A.tocsc(copy=False)
        else:
            n = self.A.shape[0] - self.n_individuals
            A = self.A[:n, :][:, :n]
        carriers: csc_matrix = get_carriers(A, variant_node_indices, self.n_samples)
        if unphased:
            carriers = get_pairing_matrix(self.shape[0]) @ carriers
        return carriers

    def subset(
        self,
        *,
        variant_mask: Optional[npt.NDArray[np.bool_]] = None,
        individual_mask: Optional[npt.NDArray[np.bool_]] = None,
        remove_monomorphic: bool = False,
    ) -> "LinearARG":
        """Build a smaller graph for selected variants and individuals without inference.

        Pruning bypasses internal nodes with a single child when the resulting
        edge weights fit int32. Masks preserve the order of the current operator.
        Each individual contributes two consecutive haplotypes unless `sex`
        specifies one haplotype for entries coded 1. Both haplotypes of a pair
        are kept or discarded together. Omitted masks keep the entire axis.

        !!! info

            The result includes the metadata loaded on the source. Use
            `load_metadata=True` when reading a graph to retain variant annotations.
            For mixed ploidy, restore the per-individual `sex` array after
            reading, since the HDF5 format does not store this array.

        !!! Example

            ```python
            small = graph.subset(individual_mask=keep_people, variant_mask=keep_sites,
                                 remove_monomorphic=True)
            ```

        **Arguments:**

        - `variant_mask`: Boolean keep-mask over variant columns.
        - `individual_mask`: Boolean keep-mask over individuals in haplotype order.
        - `remove_monomorphic`: Drop sites with either allele fixed in retained rows.

        **Returns:**

        - An independent [`linear_dag.core.lineararg.LinearARG`][].

        **Raises:**

        - `ValueError`: A mask or the individual layout is inconsistent with the graph.
        """
        sites = _keep_mask(variant_mask, self.shape[1], "variant_mask")
        if individual_mask is None:
            rows = np.ones(self.n_samples, dtype=bool)
            people = None
        else:
            sizes = self._haplotype_counts()
            people = _keep_mask(individual_mask, len(sizes), "individual_mask")
            rows = np.repeat(people, sizes)
        return self._subset(rows, people, sites, remove_monomorphic)

    def _haplotype_counts(self):
        sizes = np.full(self.n_samples // 2, 2) if self.sex is None else np.where(self.sex == 1, 1, 2)
        if sizes.sum() != self.n_samples or (self.n_individuals is not None and len(sizes) != self.n_individuals):
            raise ValueError("Inconsistent haplotype counts for individual_mask")
        # Repeated row IDs identify individuals in phased VCFs. Reject
        # interleaved pairs, e.g. after arbitrary row selection from a VCF.
        if self.iids is not None and len(self.iids) == self.n_samples and self.iids.n_unique() < self.n_samples:
            ids = self.iids.to_numpy()
            ends = np.cumsum(sizes)
            if not np.array_equal(ids[ends - sizes], ids[ends - 1]):
                raise ValueError("Haplotype IDs disagree within an individual")
        return sizes

    def _subset(self, rows, people, sites, remove_monomorphic):
        if remove_monomorphic:
            counts = self._rmatvec(rows.astype(np.float64))
            sites = sites & (counts > 0) & (counts < rows.sum())

        samples = self.sample_indices[rows]
        individuals = np.empty(0, dtype=np.int32)
        if self.n_individuals is not None:
            individuals = self.individual_indices
            if people is not None:
                individuals = individuals[people]
        variants = self.variant_indices[sites]
        adjacency, variants = _subset_graph(self.A, variants, samples, individuals)

        iids = self.iids
        if iids is not None and len(iids):
            if len(iids) == self.n_samples:
                iids = iids.filter(rows)
            elif people is not None and len(iids) == len(people):
                iids = iids.filter(people)
            elif people is not None:
                raise ValueError("IDs must align to haplotypes or individuals")
            else:
                iids = iids.clone()

        return LinearARG(
            adjacency,
            variants,
            self.flip[sites],
            len(samples),
            n_individuals=None if self.n_individuals is None else len(individuals),
            variants=None if self.variants is None else self.variants.filter(pl.Series(sites)),
            iids=iids,
            sex=None if self.sex is None else (self.sex.copy() if people is None else self.sex[people]),
        )

    def remove_samples(self, iids_to_remove, *, remove_monomorphic: bool = False):
        """Return a physically pruned copy with selected sample IDs removed.

        **Arguments:**

        - `iids_to_remove`: Iterable of sample IDs to remove.
        - `remove_monomorphic`: Drop sites fixed for either allele after removal.

        **Returns:**

        - New [`linear_dag.LinearARG`][] with updated adjacency and metadata.
        """
        if self.iids is None or not len(self.iids):
            raise ValueError("Sample removal by ID requires IDs")
        if not np.isscalar(iids_to_remove):
            iids_to_remove = list(iids_to_remove)
        keep = ~np.isin(self.iids, iids_to_remove)
        if len(keep) != self.n_samples:
            return self.subset(individual_mask=keep, remove_monomorphic=remove_monomorphic)
        if self.n_individuals is not None or self.sex is not None:
            sizes = self._haplotype_counts()
            people = keep[np.cumsum(sizes) - 1]
            if not np.array_equal(keep, np.repeat(people, sizes)):
                raise ValueError("Cannot split an individual across retained and removed rows")
        else:
            people = None
        return self._subset(keep, people, np.ones(self.shape[1], dtype=bool), remove_monomorphic)

    def __str__(self):
        return f"A: shape {self.A.shape}, nonzeros {self.A.nnz}"

    def _matmat_scipy(self, other: npt.ArrayLike) -> npt.NDArray[np.number]:
        if other.ndim == 1:
            other = other.reshape(-1, 1)
        if other.shape[0] != self.shape[1]:
            raise ValueError(
                f"Incorrect dimensions for matrix multiplication. Inputs had size {self.shape} and {other.shape}."
            )

        v = np.zeros((self.A.shape[0], other.shape[1]), dtype=other.dtype)
        temp = (other.T * (-1) ** self.flip).T
        np.add.at(v, self.variant_indices, temp)
        x = spsolve_triangular(eye(self.A.shape[0]) - self.A.tocsc(copy=False), v)
        return x[self.sample_indices] + np.sum(other[self.flip], axis=0)

    def _matmat(self, other: npt.ArrayLike) -> npt.NDArray[np.number]:
        if other.ndim == 1:
            other = other.reshape(-1, 1)
        if other.shape[0] != self.shape[1]:
            raise ValueError(
                f"Incorrect dimensions for matrix multiplication. Inputs had size {self.shape} and {other.shape}."
            )

        if 0 in self.shape:
            return np.zeros((self.shape[0], other.shape[1]), dtype=other.dtype)

        self.calculate_nonunique_indices()
        v = np.zeros((other.shape[1], self.num_nonunique_indices), dtype=other.dtype, order="F")

        if any(self.flip):
            temp = (other.T * (-1) ** self.flip.reshape(1, -1)).astype(other.dtype)
        else:
            temp = other.T

        variant_nonunique_indices = self.nonunique_indices[self.variant_indices]
        add_at(v, variant_nonunique_indices, temp)
        if isinstance(self.A, OneSparseMatrix):
            spsolve_forward_triangular_matmat_one_sparse(
                self.A, v, self.nonunique_indices, int(self.sample_indices[-1])
            )
        else:
            spsolve_forward_triangular_matmat(self.A, v, self.nonunique_indices, int(self.sample_indices[-1]))
        sample_nonunique_indices = self.nonunique_indices[self.sample_indices]
        return v[:, sample_nonunique_indices].T + np.sum(other[self.flip], axis=0)

    def _rmatmat(
        self, other: npt.ArrayLike, stop_before_individual_nodes: bool = False
    ) -> npt.NDArray[np.number]:
        if other.ndim == 1:
            other = other.reshape(1, -1)
        if other.shape[0] != self.shape[0]:
            raise ValueError(
                f"Incorrect dimensions for matrix multiplication. Inputs had size {other.shape} and {self.shape}."
            )

        if 0 in self.shape:
            return np.zeros((self.shape[1], other.shape[1]), dtype=other.dtype)

        self.calculate_nonunique_indices()
        v = np.zeros((other.shape[1], self.num_nonunique_indices), dtype=other.dtype, order="F")
        sample_nonunique_indices = self.nonunique_indices[self.sample_indices]
        v[:, sample_nonunique_indices] = other.T
        stop_at_node = None
        if stop_before_individual_nodes and self.n_individuals is not None:
            stop_at_node = int(self.individual_indices[0])
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_matmat_one_sparse(
                self.A,
                v,
                self.nonunique_indices,
                int(self.sample_indices[-1]),
                stop_at_node=stop_at_node,
            )
        else:
            spsolve_backward_triangular_matmat(
                self.A, v, self.nonunique_indices, int(self.sample_indices[-1]), stop_at_node=stop_at_node
            )
        variant_nonunique_indices = self.nonunique_indices[self.variant_indices]
        v = v[:, variant_nonunique_indices]
        if np.any(self.flip):
            v[:, self.flip] = np.sum(other, axis=0)[:, np.newaxis] - v[:, self.flip]
        return v.T

    def diploid_dosage_rmatmat(self, other: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Compute diploid dosage transpose products without traversing individual nodes.

        This is equivalent to ``get_diploid_operator(self).T @ other`` for
        diploid ``other``. For LinearARGs with appended individual nodes, it
        seeds paired haplotype sample nodes and stops the backward traversal
        before the appended individual-node layer.
        """
        other = np.asarray(other)
        if other.ndim == 1:
            other = other.reshape(-1, 1)
        if self.shape[0] % 2 != 0:
            raise ValueError("Diploid dosage products require an even number of haplotype sample rows.")
        if other.shape[0] != self.shape[0] // 2:
            raise ValueError(
                "Incorrect dimensions for diploid matrix multiplication. "
                f"Inputs had size {other.shape} and {self.shape}."
            )

        if 0 in self.shape:
            return np.zeros((self.shape[1], other.shape[1]), dtype=other.dtype)

        self.calculate_nonunique_indices()
        v = np.zeros((other.shape[1], self.num_nonunique_indices), dtype=other.dtype, order="F")
        sample_nonunique_indices = self.nonunique_indices[self.sample_indices]
        v[:, sample_nonunique_indices[0::2]] = other.T
        v[:, sample_nonunique_indices[1::2]] = other.T

        stop_at_node = None
        if self.n_individuals is not None:
            stop_at_node = int(self.individual_indices[0])
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_matmat_one_sparse(
                self.A,
                v,
                self.nonunique_indices,
                int(self.sample_indices[-1]),
                stop_at_node=stop_at_node,
            )
        else:
            spsolve_backward_triangular_matmat(
                self.A, v, self.nonunique_indices, int(self.sample_indices[-1]), stop_at_node=stop_at_node
            )

        variant_nonunique_indices = self.nonunique_indices[self.variant_indices]
        v = v[:, variant_nonunique_indices]
        if np.any(self.flip):
            v[:, self.flip] = (2.0 * np.sum(other, axis=0))[:, np.newaxis] - v[:, self.flip]
        return v.T

    def _rmatmat_scipy(self, other: npt.ArrayLike) -> npt.NDArray[np.number]:
        if other.ndim == 1:
            other = other.reshape(1, -1)
        if other.shape[1] != self.shape[0]:
            raise ValueError(
                f"Incorrect dimensions for matrix multiplication. Inputs had size {other.shape} and {self.shape}."
            )
        v = np.zeros((other.shape[0], self.A.shape[1]), dtype=other.dtype)
        v[:, self.sample_indices] = other

        x = spsolve_triangular(eye(self.A.shape[1]) - self.A.tocsc(copy=False).T, v.T, lower=False)

        x = x[self.variant_indices]
        if np.any(self.flip):
            raise NotImplementedError("_rmatmat_scipy not implemented for flipped variants")
            # x[self.flip] = np.sum(other, axis=0) - x[self.flip]  # TODO
        return x

    def _matvec(self, other: npt.ArrayLike) -> npt.NDArray[np.number]:
        if other.shape != (self.shape[1],) and other.shape != (self.shape[1], 1):
            raise ValueError(
                (
                    "Incorrect dimensions for matrix-vector multiplication.",
                    f" Inputs had size {self.shape} and {other.shape}.",
                )
            )

        v = np.zeros(self.A.shape[0], dtype=np.float64)
        temp = other.ravel().astype(np.float64) * ((-1) ** self.flip.ravel())
        np.add.at(v, self.variant_indices, temp)  # handles duplicate variant indices
        if isinstance(self.A, OneSparseMatrix):
            spsolve_forward_triangular_one_sparse(self.A, v)
        else:
            spsolve_forward_triangular(self.A, v)
        result = np.asarray(v[self.sample_indices]) + np.sum(other[self.flip])
        return result if other.ndim == 1 else result.reshape(-1, 1)

    def _rmatvec(self, other: npt.ArrayLike, individual=False) -> npt.NDArray[np.number]:
        if other.shape != (self.shape[0],) and other.shape != (self.shape[0], 1):
            raise ValueError(
                (
                    "Incorrect dimensions for vector-matrix multiplication.",
                    f" Inputs had size {other.shape} and {self.shape}.",
                )
            )
        v = np.zeros(self.A.shape[0], dtype=np.float64)
        v[self.sample_indices] = other.ravel().astype(np.float64)
        if isinstance(self.A, OneSparseMatrix):
            spsolve_backward_triangular_one_sparse(self.A, v)
        else:
            spsolve_backward_triangular(self.A, v)
        v = v[self.variant_indices]
        if np.any(self.flip):
            v[self.flip] = np.sum(other) - v[self.flip]
        return v if other.ndim == 1 else v.reshape(-1, 1)

    def copy(self) -> "LinearARG":
        """Create a deep copy of this [`linear_dag.core.lineararg.LinearARG`][].

        **Returns:**

        - New [`linear_dag.core.lineararg.LinearARG`][] with copied sparse data and metadata.
        """
        copied = LinearARG(
            A=self.A.copy(),
            variant_indices=self.variant_indices.copy(),
            flip=self.flip.copy(),
            n_samples=np.int32(self.n_samples),
            n_individuals=None if self.n_individuals is None else np.int32(self.n_individuals),
            variants=self.variants.clone() if self.variants is not None else None,
            iids=self.iids.clone() if self.iids is not None else None,
            nonunique_indices=None if self.nonunique_indices is None else self.nonunique_indices.copy(),
            sex=None if self.sex is None else self.sex.copy(),
        )
        # Preserve cached allele counts when already materialized.
        if "allele_counts" in self.__dict__:
            copied.set_allele_counts(self.allele_counts.copy())
        return copied

    def write(
        self,
        h5_fname: Union[str, PathLike],
        block_info: Optional[dict] = None,
        compression_option: str = "gzip",
        save_allele_counts: bool = True,
        compress_edge_weights: bool = False,
    ):
        """Write this LinearARG to HDF5 in the package's on-disk schema.

        !!! info

            When `block_info` is provided, the data are written into a block
            group inside an existing or new HDF5 container. Otherwise the file
            is written as a root-level single-block object.

            String fields use compressed UTF-8 bytes and offsets. This reader
            also supports legacy string datasets; older readers need upgrading
            to read newly written files.

        **Arguments:**

        - `h5_fname`: Base path/prefix used for output files.
        - `block_info`: Optional dictionary with keys `chrom`, `start`, and `end`.
        - `compression_option`: HDF5 compression option.
        - `compress_edge_weights`: Store only indices and values of non-unit
          edges. Set to `False` to write the legacy `data` dataset.
        - `save_allele_counts`: Whether to persist per-variant
          $\\mathbf{1}^\\top X$ counts for faster reloads.

        **Returns:**

        - `None`.

        **Raises:**

        - `FileExistsError`: If writing a non-block file and the output already exists.
        """

        fname = h5_fname if str(h5_fname).endswith(".h5") else str(h5_fname) + ".h5"
        mode = "a" if block_info else "w"
        if (not block_info) and os.path.exists(fname):
            raise FileExistsError(
                f"The file '{fname}' already exists."
                "To append a new linear ARG to an existing file, specify `block_info`."
            )
        with h5py.File(fname, mode) as f:
            if block_info:
                block_name = f"{block_info['chrom']}:{block_info['start']}-{block_info['end']}"
                destination = f.create_group(block_name)
                destination.attrs["chrom"] = block_info["chrom"]
                destination.attrs["start"] = block_info["start"]
                destination.attrs["end"] = block_info["end"]
            else:
                destination = f

            destination.attrs["n"] = self.A.shape[0]
            destination.attrs["n_samples"] = self.n_samples
            destination.attrs["n_variants"] = self.shape[1]
            destination.attrs["n_entries"] = self.nnz

            destination.create_dataset("indptr", data=self.A.indptr, compression=compression_option, shuffle=True)
            destination.create_dataset("indices", data=self.A.indices, compression=compression_option, shuffle=True)
            if compress_edge_weights:
                compressed_A = self.A if isinstance(self.A, OneSparseMatrix) else OneSparseMatrix.from_csc(self.A)
                destination.attrs["edge_weight_encoding"] = "one_sparse_v1"
                destination.create_dataset(
                    "nonunit_edge_indices",
                    data=compressed_A.nonunit_edge_indices,
                    compression=compression_option,
                    shuffle=True,
                )
                destination.create_dataset(
                    "nonunit_values",
                    data=compressed_A.nonunit_values,
                    compression=compression_option,
                    shuffle=True,
                )
            else:
                data = self.A.to_csc().data if isinstance(self.A, OneSparseMatrix) else self.A.data
                destination.create_dataset("data", data=data, compression=compression_option, shuffle=True)
            destination.create_dataset(
                "variant_indices", data=self.variant_indices, compression=compression_option, shuffle=True
            )
            destination.create_dataset("flip", data=self.flip, compression=compression_option, shuffle=True)

            if self.nonunique_indices is not None:
                destination.create_dataset(
                    "nonunique_indices", data=self.nonunique_indices, compression=compression_option, shuffle=True
                )
            if self.iids is not None and "iids" not in f.keys():
                write_strings(
                    f, "iids", self.iids,
                    compression=compression_option,
                    shuffle=True,
                )
            if self.n_individuals is not None:
                destination.attrs["n_individuals"] = self.n_individuals
            if self.variants is not None:
                variant_info = self.variants.collect()
                for field in ["CHROM", "POS", "ID", "REF", "ALT"]:
                    if field == "POS":
                        destination.create_dataset(
                            field,
                            data=np.array(variant_info[field]).astype(int),
                            compression=compression_option,
                            shuffle=True,
                        )
                    else:
                        write_strings(
                            destination, field, variant_info[field].fill_null("."),
                            compression=compression_option,
                            shuffle=True,
                        )

            if save_allele_counts:
                allele_counts = np.ones(self.shape[0], dtype=np.int32) @ self
                destination.create_dataset(
                    "allele_counts",
                    data=allele_counts.astype(int),
                    compression=compression_option,
                    shuffle=True,
                )

        return

    def write_blosc(
        self,
        h5_fname: Union[str, PathLike],
        block_info: Optional[dict] = None,
        save_threshold: bool = False,
        codec: str = "zstd",
        level: int = 5,
        compress_edge_weights: bool = False,
    ):
        """Write this LinearARG to HDF5 using Blosc-compressed datasets.

        This method uses Blosc compression while preserving the same logical
        schema as [`linear_dag.core.lineararg.LinearARG.write`][].

        !!! info
            Reading Blosc-compressed files requires `hdf5plugin` to be installed
            in the runtime environment.

        **Arguments:**

        - `h5_fname`: Base path/prefix used for output files.
        - `block_info`: Optional dictionary with keys `chrom`, `start`, and `end`.
        - `save_threshold`: Whether to save threshold summary attributes.
        - `codec`: Blosc codec (`'zstd'`, `'lz4'`, `'lz4hc'`, `'zlib'`).
        - `level`: Blosc compression level (`0-9`).
        - `compress_edge_weights`: Store only indices and values of non-unit
          edges. Set to `False` to write the legacy `data` dataset.

        **Returns:**

        - `None`.

        **Raises:**

        - `ImportError`: If `hdf5plugin` is unavailable.
        - `FileExistsError`: If writing a non-block file and the output already exists.
        """
        try:
            import hdf5plugin
        except ImportError:
            raise ImportError("hdf5plugin is required for Blosc compression. ")

        fname = h5_fname if str(h5_fname).endswith(".h5") else str(h5_fname) + ".h5"
        mode = "a" if block_info else "w"
        if (not block_info) and os.path.exists(fname):
            raise FileExistsError(
                f"The file '{fname}' already exists."
                "To append a new linear ARG to an existing file, specify `block_info`."
            )

        # Helper function to get appropriate Blosc filter for a dataset
        def get_blosc_filter(data):
            """Return appropriate Blosc filter based on data type."""
            # For string dtypes, use regular shuffle instead of bitshuffle
            if data.dtype.kind in ["U", "S"]:
                return hdf5plugin.Blosc(cname=codec, clevel=level, shuffle=hdf5plugin.Blosc.SHUFFLE)
            else:
                # For numeric dtypes, use bitshuffle for better compression
                return hdf5plugin.Blosc(cname=codec, clevel=level, shuffle=hdf5plugin.Blosc.BITSHUFFLE)

        with h5py.File(fname, mode) as f:
            if block_info:
                block_name = f"{block_info['chrom']}_{block_info['start']}_{block_info['end']}"
                destination = f.create_group(block_name)
                destination.attrs["chrom"] = block_info["chrom"]
                destination.attrs["start"] = block_info["start"]
                destination.attrs["end"] = block_info["end"]
            else:
                destination = f

            destination.attrs["n"] = self.A.shape[0]
            destination.attrs["n_samples"] = self.n_samples
            destination.attrs["n_variants"] = self.shape[1]
            destination.attrs["n_entries"] = self.nnz

            # Write main datasets with Blosc compression
            destination.create_dataset("indptr", data=self.A.indptr, compression=get_blosc_filter(self.A.indptr))
            destination.create_dataset("indices", data=self.A.indices, compression=get_blosc_filter(self.A.indices))
            if compress_edge_weights:
                compressed_A = self.A if isinstance(self.A, OneSparseMatrix) else OneSparseMatrix.from_csc(self.A)
                destination.attrs["edge_weight_encoding"] = "one_sparse_v1"
                destination.create_dataset(
                    "nonunit_edge_indices",
                    data=compressed_A.nonunit_edge_indices,
                    compression=get_blosc_filter(compressed_A.nonunit_edge_indices),
                )
                destination.create_dataset(
                    "nonunit_values",
                    data=compressed_A.nonunit_values,
                    compression=get_blosc_filter(compressed_A.nonunit_values),
                )
            else:
                data = self.A.to_csc().data if isinstance(self.A, OneSparseMatrix) else self.A.data
                destination.create_dataset("data", data=data, compression=get_blosc_filter(data))
            destination.create_dataset(
                "variant_indices", data=self.variant_indices, compression=get_blosc_filter(self.variant_indices)
            )
            destination.create_dataset("flip", data=self.flip, compression=get_blosc_filter(self.flip))

            if self.nonunique_indices is not None:
                destination.create_dataset(
                    "nonunique_indices",
                    data=self.nonunique_indices,
                    compression=get_blosc_filter(self.nonunique_indices),
                )
            if self.iids is not None and "iids" not in f.keys():
                write_strings(f, "iids", self.iids, compression=get_blosc_filter(np.empty(0, dtype=np.uint8)))
            if self.n_individuals is not None:
                destination.attrs["n_individuals"] = self.n_individuals
            if self.variants is not None:
                variant_info = self.variants.collect()
                for field in ["CHROM", "POS", "ID", "REF", "ALT"]:
                    if field == "POS":
                        pos_data = np.array(variant_info[field]).astype(int)
                        destination.create_dataset(
                            field,
                            data=pos_data,
                            compression=get_blosc_filter(pos_data),
                        )
                    else:
                        write_strings(
                            destination, field, variant_info[field].fill_null("."),
                            compression=get_blosc_filter(np.empty(0, dtype=np.uint8)),
                        )

            if save_threshold:
                N = self.A.shape[0]
                af = self.allele_frequencies
                maf = np.minimum(af, 1 - af)
                order = int(np.ceil(np.log10(N)))
                thresholds = 10.0 ** -np.arange(1, order + 1)
                destination.attrs["threshold_values"] = thresholds
                destination.attrs["threshold_n_variants"] = (maf[:, None] > thresholds).sum(axis=0)

        return

    @staticmethod
    def read_variant_info(
        h5_fname: Union[str, PathLike],
        block: Optional[str] = None,
    ) -> pl.LazyFrame:
        """Load variant metadata from an HDF5 LinearARG file or block.

        !!! info

            This reads only the tabular variant fields and does not construct a
            full [`linear_dag.core.lineararg.LinearARG`][].

        **Arguments:**

        - `h5_fname`: Base path/prefix of the HDF5 file.
        - `block`: Optional block/group name.

        **Returns:**

        - LazyFrame containing `CHROM`, `POS`, `ID`, `REF`, and `ALT`.
        """
        fname = h5_fname if str(h5_fname).endswith(".h5") else str(h5_fname) + ".h5"
        with h5py.File(fname, "r") as file:
            f = file[block] if block else file
            # Decode into variable-length strings directly. A single long
            # allele can otherwise pad every row in a NumPy Unicode array.
            fields = {}
            for field in ("CHROM", "POS", "ID", "REF", "ALT"):
                values = pl.Series(f[field][:]) if field == "POS" else pl.Series(
                    [v.decode("utf-8") for v in read_strings(f[field])], dtype=pl.String
                )
                if values.dtype == pl.Binary:
                    values = values.cast(pl.String)
                fields[field] = values.cast(pl.Int32 if field == "POS" else pl.String)
            v_info = pl.LazyFrame(fields)
        return v_info

    @staticmethod
    def read(
        h5_fname: Union[str, PathLike],
        block: Optional[str] = None,
        load_metadata: bool = False,
        compress_edge_weights: bool = True,
    ) -> "LinearARG":
        """Read a [`linear_dag.core.lineararg.LinearARG`][] from HDF5 storage.

        !!! info

            If `hdf5plugin` is unavailable, Blosc-compressed files may fail to
            load even though gzip/lzf-backed files can still be read.

            `load_metadata=False` avoids materializing variant tables on read,
            which is preferable for algebra-only workflows.

        **Arguments:**

        - `h5_fname`: Base path/prefix of the HDF5 file.
        - `block`: Optional block/group name.
        - `compress_edge_weights`: Deprecated compatibility argument. LinearARG
          adjacency is always compressed in memory; use `linarg.A.to_csc()` at
          a boundary that requires a SciPy sparse matrix.
        - `load_metadata`: Whether to load variant metadata into `variants`.

        **Returns:**

        - A [`linear_dag.core.lineararg.LinearARG`][] aligned to the stored
          block or root group.

        **Raises:**

        - `ValueError`: If required datasets (e.g. `iids`) are missing.
        """
        import importlib.util as iu

        # Try to import hdf5plugin to enable Blosc decompression
        # This is needed for files written with write_blosc()
        # if None Blosc files will fail to read, but gzip/lzf files will work fine
        if iu.find_spec("hdf5plugin") is None:
            import warnings

            warnings.warn("hdf5plugin is required for blosc compression; this may impact reading")
        else:
            import hdf5plugin  # noqa: F401

        fname = h5_fname if str(h5_fname).endswith(".h5") else str(h5_fname) + ".h5"
        with h5py.File(fname, "r") as file:
            iids = pl.Series("iids", [v.decode("utf-8") for v in read_strings(file["iids"])], dtype=pl.String)
            f = file[block] if block else file
            shape = (f.attrs["n"], f.attrs["n"])
            if not compress_edge_weights:
                import warnings

                warnings.warn(
                    "LinearARG adjacency is always compressed in memory; "
                    "use `linarg.A.to_csc()` for a SciPy CSC adapter",
                    DeprecationWarning,
                    stacklevel=2,
                )

            if "data" in f:
                A = OneSparseMatrix.from_csc(
                    csc_matrix((f["data"][:], f["indices"][:], f["indptr"][:]), shape=shape)
                )
            elif f.attrs.get("edge_weight_encoding") == "one_sparse_v1":
                A = OneSparseMatrix(
                    indptr=np.asarray(f["indptr"][:], dtype=np.int32),
                    indices=np.asarray(f["indices"][:], dtype=np.int32),
                    nonunit_edge_indices=np.asarray(f["nonunit_edge_indices"][:], dtype=np.int32),
                    nonunit_values=np.asarray(f["nonunit_values"][:], dtype=np.int32),
                    shape=shape,
                )
            else:
                raise ValueError("LinearARG block has no recognized edge-weight encoding")
            variant_indices = f["variant_indices"][:]
            flip = f["flip"][:]
            n_samples = f.attrs["n_samples"]
            n_individuals = f.attrs.get("n_individuals", None)
            nonunique_indices = f["nonunique_indices"][:] if "nonunique_indices" in f else None

            if load_metadata:
                v_info = LinearARG.read_variant_info(h5_fname, block)
            else:
                v_info = None

            if "allele_counts" in f:
                allele_counts = f["allele_counts"][:]
            else:
                allele_counts = None

        linarg = LinearARG(
            A,
            variant_indices,
            flip,
            n_samples,
            n_individuals=n_individuals,
            variants=v_info,
            iids=iids,
            nonunique_indices=nonunique_indices,
        )
        if allele_counts is not None:
            linarg.set_allele_counts(allele_counts)
        return linarg

    def filter_variants_by_maf(self, maf_threshold: float) -> None:
        """Filter variants in place by minor-allele frequency.

        Let $f_j$ denote the allele frequency of variant $j$. A variant is kept
        when $\\min(f_j, 1-f_j) > \\text{maf_threshold}$.

        **Arguments:**

        - `maf_threshold`: MAF cutoff (for example `0.01` for 1%).

        **Returns:**

        - `None`. The instance is mutated in-place.
        """
        af = self.allele_frequencies
        maf = np.minimum(af, 1 - af)
        mask = maf > maf_threshold
        self.filter_variants_by_mask(mask)

    def filter_variants_by_mask(self, mask: npt.NDArray[np.bool_]) -> None:
        """Filter variants in place using an explicit keep-mask.

        !!! info

            The mask is applied to both `variant_indices` and `flip`, so those
            arrays remain aligned after filtering.

        **Arguments:**

        - `mask`: Boolean array with length equal to `len(self.variant_indices)`.

        **Returns:**

        - `None`. The instance is mutated in-place.

        **Raises:**

        - `ValueError`: If `mask` length does not match number of variants.
        """
        if len(mask) != len(self.variant_indices):
            raise ValueError(f"Mask length ({len(mask)}) must match number of variants ({len(self.variant_indices)})")
        self.variant_indices = self.variant_indices[mask]
        self.flip = self.flip[mask]
        if self.variants is not None:
            self.variants = self.variants.filter(pl.Series(mask))
        for name in ("allele_counts", "allele_frequencies"):
            if name in self.__dict__:
                self.__dict__[name] = self.__dict__[name][mask]

    def filter_variants_by_bed(
        self,
        bed_regions: "pl.DataFrame",
        maf_threshold: float = 0.0,
    ) -> None:
        """Filter variants in place to BED-overlapping loci above a MAF threshold.

        BED intervals are interpreted as UCSC-style half-open intervals
        $[\\mathrm{start}, \\mathrm{end})$.

        **Arguments:**

        - `bed_regions`: DataFrame with columns `chrom`, `chromStart`, `chromEnd`.
        - `maf_threshold`: MAF threshold applied to BED-overlapping variants.

        **Returns:**

        - `None`. The instance is mutated in-place.

        **Raises:**

        - `ValueError`: If variant metadata is not available on this
          [`linear_dag.core.lineararg.LinearARG`][].
        """
        if self.variants is None:
            raise ValueError("LinearARG must have variant metadata to filter by BED regions")

        variant_info = self.variants.collect()
        chrom = variant_info["CHROM"].to_numpy().astype(str)
        pos = variant_info["POS"].to_numpy()

        in_bed = variants_in_bed_regions(chrom, pos, bed_regions)

        af = self.allele_frequencies
        maf = np.minimum(af, 1 - af)
        maf_ok = maf > maf_threshold

        mask = in_bed & maf_ok
        self.filter_variants_by_mask(mask)

    def calculate_nonunique_indices(self) -> None:
        """Compute and cache non-unique index compression metadata.

        **Returns:**

        - `None`. Updates `self.nonunique_indices` in-place when absent.
        """
        if self.nonunique_indices is None:
            if self.n_individuals is None:
                individual_indices = None
            else:
                individual_indices = self.individual_indices

            self.nonunique_indices = get_nonunique_indices_csc(
                self.A.indices,
                self.A.indptr,
                self.sample_indices,
                self.variant_indices,
                individual_indices=individual_indices,
            )
            self.nonunique_indices = np.asarray(self.nonunique_indices)
            self.__dict__.pop("num_nonunique_indices", None)

    @cached_property
    def num_nonunique_indices(self) -> Optional[int]:
        """Return number of compressed non-unique indices if available.

        **Returns:**

        - Integer count or `None` when non-unique indices are not initialized.
        """
        if self.nonunique_indices is None:
            return None
        return np.max(self.nonunique_indices, initial=-1) + 1

    def add_individual_nodes(self, sex: npt.NDArray[np.uint] = None) -> "LinearARG":
        """Return a copy with explicit individual nodes appended to the graph.

        !!! info

            Individual nodes are required for methods that distinguish
            heterozygotes from homozygotes, such as non-HWE GWAS denominator
            calculations.

        **Arguments:**

        - `sex`: Optional per-individual sex coding used to choose haploid vs diploid attachment.

        **Returns:**

        - New [`linear_dag.core.lineararg.LinearARG`][] instance that includes individual nodes.
        """
        if sex is None:
            sex = self.sex
        A, individual_indices = add_individuals_to_graph(self.A.tocsc(copy=False), self.sample_indices, sex=sex)
        individuals_graph = DiGraph.from_csr(A)  # edges are defined the other way around
        A = csc_matrix(linearize_brick_graph(individuals_graph))
        linarg = LinearARG(
            A,
            self.variant_indices,
            self.flip,
            len(self.sample_indices),
            len(individual_indices),
            self.variants,
            iids=self.iids,
            nonunique_indices=None,
            sex=None if sex is None else sex.copy(),
        )
        linarg.calculate_nonunique_indices()

        return linarg


def _keep_mask(mask, length, name):
    if mask is None:
        return np.ones(length, dtype=bool)
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (length,):
        raise ValueError(f"{name} must be a one-dimensional boolean mask of length {length}")
    return mask


def _subset_graph(adjacency, variants, samples, individuals):
    # A signed sum of retained inputs can vanish even when their individual
    # contributions differ, so propagate support only. Share the original
    # topology read-only until the surviving edges have been copied.
    if isinstance(adjacency, OneSparseMatrix):
        has_zeros = np.any(adjacency.nonunit_values == 0)
    else:
        has_zeros = np.any(adjacency.data == 0)
    if has_zeros:
        adjacency = adjacency.tocsc(copy=True)
        adjacency.eliminate_zeros()
    endpoints = np.concatenate((samples[::-1], individuals))
    original_variants = variants
    a, variants, outputs = _prune_graph(adjacency, original_variants, endpoints)

    protected = np.zeros(a.shape[0], dtype=np.uint8)
    protected[variants] = protected[outputs] = 1
    try:
        changed = _contract_paths(a.indptr, a.indices, a.data, protected)
    except OverflowError:
        # Rebuild the exact pruned graph only on overflow.
        return _prune_graph(adjacency, original_variants, endpoints)[:2]
    if not changed:
        return a, variants
    a.eliminate_zeros()
    a.has_sorted_indices = False
    a.sort_indices()
    # Bypassed nodes have no remaining inputs. Cancellation can also
    # disconnect other nodes, so repeat reachability after merging edges.
    compact, variants, _ = _prune_graph(a, variants, outputs)
    return compact, variants


def _prune_graph(a, variants, outputs):
    sources = np.zeros(a.shape[0], dtype=np.uint8)
    sinks = np.zeros_like(sources)
    sources[variants] = 1
    sinks[outputs] = 1
    protected = sources | sinks
    _path_nodes(a.indptr, a.indices, sources, sinks)
    on_path = sources & sinks
    # Keep isolated endpoints (including fixed sites) and restore the required
    # tail layout even if a discarded haplotype also holds a retained variant.
    keep = on_path | protected
    keep[outputs] = 0
    order = np.concatenate((np.flatnonzero(keep).astype(np.int32), outputs))
    remap = np.empty(a.shape[0], dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    a = _compact_paths(a.indptr, a.indices, a.data, on_path, order, remap)
    variants = remap[variants]
    return a, variants, remap[outputs]


def list_blocks(h5_fname: Union[str, PathLike]) -> pl.DataFrame:
    """List HDF5 block groups and their metadata attributes.

    **Arguments:**

    - `h5_fname`: Path to HDF5 file (`.h5` suffix is optional).

    **Returns:**

    - Polars DataFrame with one row per block, sorted by chromosome/start.
      Returns `None` when no block groups are present.
    """
    if not str(h5_fname).endswith(".h5"):
        h5_fname = str(h5_fname) + ".h5"
    block_data = []

    def parse_block_name(block_name):
        if len(block_name.split("_")) == 3:  # chr1_start_end
            chrom, start, _ = block_name.split("_")
        else:  # chr1:start-end
            chrom = block_name.split(":")[0]
            start = block_name.split(":")[1].split("-")[0]

        chrom = str(chrom)
        if chrom.startswith("chr"):
            chrom = chrom[3:]

        try:
            chrom_key = (0, int(chrom))
        except ValueError:
            # Put non-numeric chromosomes (e.g. X/Y/MT) after numeric chromosomes,
            # and sort lexicographically within that group.
            chrom_key = (1, chrom)

        try:
            start_key = int(float(start))
        except ValueError:
            start_key = float("inf")

        return (*chrom_key, start_key)

    with h5py.File(h5_fname, "r") as f:
        block_names = [
            name for name, group in f.items()
            if isinstance(group, h5py.Group) and name != "iids"
            and group.attrs.get("string_encoding") != PACKED_STRING_ENCODING
        ]
        block_names = sorted(block_names, key=parse_block_name)

        if not block_names:
            return None
        else:
            for block_name in block_names:
                group = f[block_name]
                attrs = group.attrs
                block_info = {key: value for key, value in attrs.items()}
                block_info["block_name"] = block_name
                block_data.append(block_info)

    return pl.DataFrame(block_data)


def list_iids(h5_fname: Union[str, PathLike]) -> pl.Series:
    """Load IID labels from the root of a linear-ARG HDF5 file.

    **Arguments:**

    - `h5_fname`: Path to HDF5 file (`.h5` suffix is optional).

    **Returns:**

    - Polars Series named `iids`.

    **Raises:**

    - `ValueError`: If the `iids` dataset is missing.
    """
    if not str(h5_fname).endswith(".h5"):
        h5_fname = str(h5_fname) + ".h5"
    with h5py.File(h5_fname, "r") as h5f:
        if "iids" not in h5f.keys():
            raise ValueError("iids not found in HDF5 file")
        iids = pl.Series("iids", [v.decode("utf-8") for v in read_strings(h5f["iids"])], dtype=pl.String)
    return iids


def variants_in_bed_regions(
    chrom: npt.NDArray,
    pos: npt.NDArray,
    bed_regions: pl.DataFrame,
) -> npt.NDArray[np.bool_]:
    """Return a mask for variants that fall inside any BED interval.

    BED coordinates are interpreted as 0-based half-open ranges `[start, end)`.

    **Arguments:**

    - `chrom`: Chromosome label per variant.
    - `pos`: Position per variant.
    - `bed_regions`: DataFrame with columns `chrom`, `chromStart`, `chromEnd`.

    **Returns:**

    - Boolean mask with `True` for variants inside at least one BED interval.
    """
    mask = np.zeros(len(pos), dtype=bool)

    for row in bed_regions.iter_rows(named=True):
        bed_chrom = row["chrom"]
        bed_start = row["chromStart"]
        bed_end = row["chromEnd"]

        # Match chromosome and position range [start, end)
        chrom_match = chrom == bed_chrom
        pos_in_range = (pos >= bed_start) & (pos < bed_end)
        mask |= chrom_match & pos_in_range

    return mask


def compute_variant_filter_mask(
    hdf5_file: str,
    block_name: str,
    maf_threshold: float = 0.0,
    bed_regions: Optional[pl.DataFrame] = None,
    bed_maf_threshold: float = 0.0,
) -> npt.NDArray[np.bool_]:
    """Compute a boolean mask for variant filtering based on MAF and BED regions.

    Filtering logic:
    - If bed_regions is None: include variants with MAF > maf_threshold
    - If bed_regions is provided:
      - Variants inside BED regions: include if MAF > bed_maf_threshold
      - Variants outside BED regions: include if MAF > maf_threshold

    **Arguments:**

    - `hdf5_file`: Path to HDF5 file.
    - `block_name`: Block/group name to process.
    - `maf_threshold`: MAF threshold outside BED regions.
    - `bed_regions`: Optional DataFrame with BED regions.
    - `bed_maf_threshold`: MAF threshold inside BED regions.

    **Returns:**

    - Boolean inclusion mask with one entry per variant.

    **Raises:**

    - `KeyError`: If the requested block or required datasets are missing.
    """
    with h5py.File(hdf5_file, "r") as f:
        g = f[block_name]
        af = g["allele_counts"][:] / g.attrs["n_samples"]
        maf = np.minimum(af, 1 - af)

        if bed_regions is not None:
            chrom = np.array([v.decode("utf-8") for v in read_strings(g["CHROM"])], dtype=str)
            pos = g["POS"][:]
            in_bed = variants_in_bed_regions(chrom, pos, bed_regions)

            # Dual threshold: bed_maf_threshold inside BED, maf_threshold outside
            mask = (in_bed & (maf > bed_maf_threshold)) | (~in_bed & (maf > maf_threshold))
        else:
            mask = maf > maf_threshold

    return mask


def compute_filtered_variant_count(
    hdf5_file: str,
    block_name: str,
    maf_threshold: float = 0.0,
    bed_regions: Optional[pl.DataFrame] = None,
    bed_maf_threshold: float = 0.0,
) -> int:
    """Compute the number of variants that pass the filter criteria.

    **Arguments:**

    - `hdf5_file`: Path to HDF5 file.
    - `block_name`: Block/group name to process.
    - `maf_threshold`: MAF threshold outside BED regions.
    - `bed_regions`: Optional DataFrame with BED regions.
    - `bed_maf_threshold`: MAF threshold inside BED regions.

    **Returns:**

    - Number of variants that pass the active filter logic.
    """
    mask = compute_variant_filter_mask(hdf5_file, block_name, maf_threshold, bed_regions, bed_maf_threshold)
    return int(np.sum(mask))


def load_variant_info(
    h5_fname: str,
    block_names: Union[list[str], None] = None,
    columns: str = "id_only",
    maf_threshold: Optional[float] = None,
):
    """Load and optionally MAF-filter variant metadata across selected blocks.

    **Arguments:**

    - `h5_fname`: Path to HDF5 file (`.h5` suffix is optional).
    - `block_names`: Optional block names to include. Defaults to all blocks.
    - `columns`: One of `"id_only"`, `"no_id"`, or `"all"`.
    - `maf_threshold`: Optional MAF cutoff used per block before concatenation.

    **Returns:**

    - Polars `LazyFrame` with requested columns.

    **Raises:**

    - `KeyError`: If selected blocks or required datasets are missing.
    """
    if not str(h5_fname).endswith(".h5"):
        h5_fname = str(h5_fname) + ".h5"

    blocks_df = list_blocks(h5_fname)
    blocks = block_names or blocks_df.get_column("block_name").to_list()
    if block_names is not None:
        blocks_df = blocks_df.filter(pl.col("block_name").is_in(block_names))

    # Initialize lists to collect data
    chrom_list, pos_list, ref_list, alt_list, id_list = [], [], [], [], []

    with h5py.File(h5_fname, "r") as f:
        for block in blocks:
            g = f[block]

            # Calculate MAF mask
            if maf_threshold is not None:
                af = g["allele_counts"][:] / g.attrs["n_samples"]
                maf = np.minimum(af, 1 - af)
                mask = maf > maf_threshold
            else:
                mask = np.ones(g.attrs["n_variants"], dtype=bool)

            # Only process if any variants pass the filter
            if np.any(mask):
                if columns in ("all", "no_id"):
                    chrom_list.extend(read_strings(g["CHROM"])[mask])
                    pos_list.extend(g["POS"][:][mask])
                    ref_list.extend(read_strings(g["REF"])[mask])
                    alt_list.extend(read_strings(g["ALT"])[mask])
                if columns in ("all", "id_only"):
                    id_list.extend(read_strings(g["ID"])[mask])

    # Build LazyFrame from collected data
    data_dict = {}
    schema_list = []

    if columns in ("all", "no_id"):
        data_dict.update(
            {
                "CHROM": chrom_list,
                "POS": pos_list,
                "REF": ref_list,
                "ALT": alt_list,
            }
        )
        schema_list.extend(
            [
                ("CHROM", pl.Binary),
                ("POS", pl.Int32),
                ("REF", pl.Binary),
                ("ALT", pl.Binary),
            ]
        )

    if columns in ("all", "id_only"):
        data_dict["ID"] = id_list
        schema_list.append(("ID", pl.Binary))

    return pl.LazyFrame(data_dict, schema=schema_list)


def add_individuals_to_graph(
    A: csc_matrix,
    samples_idx: npt.NDArray[np.uint],
    sex: npt.NDArray[np.uint] = None,
) -> tuple:
    """Add individual nodes that connect to their constituent sample haplotypes.

    Assumes each individual corresponds to adjacent haplotypes in `samples_idx`.
    If `sex` is provided, entries with value `1` are treated as haploid.

    **Arguments:**

    - `A`: Existing adjacency matrix.
    - `samples_idx`: Sample-node indices in haplotype order.
    - `sex`: Optional per-individual sex coding array.

    **Returns:**

    - Tuple `(A_updated, individual_indices)`.
    """
    A_csr = csr_matrix(A)
    indices_list = []
    indptr_list = [A_csr.indptr[-1]]

    if sex is None:
        haplotype_counts = np.full(len(samples_idx) // 2, 2, dtype=int)
    else:
        haplotype_counts = np.array([1 if s == 1 else 2 for s in sex], dtype=int)

    haplotype_offsets = np.concatenate(([0], np.cumsum(haplotype_counts)))

    for i in range(len(haplotype_counts)):
        start = haplotype_offsets[i]
        end = haplotype_offsets[i + 1]
        haps = samples_idx[start:end]
        indices_list.append(haps)
        indptr_list.append(indptr_list[-1] + len(haps))

    indices = np.concatenate([A_csr.indices] + indices_list)
    indptr = np.array(list(A_csr.indptr) + indptr_list[1:], dtype=np.int32)
    data = np.ones(len(indices), dtype=np.int32)

    n_nodes = len(indptr) - 1
    A_updated = csc_matrix(csr_matrix((data, indices, indptr), shape=(n_nodes, n_nodes)))
    individual_indices = np.arange(A.shape[0], A_updated.shape[0], dtype=np.int32)

    return A_updated, individual_indices


def remove_degree_zero_nodes(
    A: csc_matrix, variant_indices: npt.NDArray[np.uint], sample_indices: npt.NDArray[np.uint]
) -> tuple:
    """Remove degree-zero internal nodes while keeping variant/sample nodes.

    **Arguments:**

    - `A`: Input adjacency matrix.
    - `variant_indices`: Variant-node indices that must be retained.
    - `sample_indices`: Sample-node indices that must be retained.

    **Returns:**

    - Tuple `(A_filtered, variant_indices_reindexed, sample_indices_reindexed)`.

    **Raises:**

    - `AssertionError`: If provided indices are out of bounds.
    """
    node_degree = A.getnnz(axis=0) + A.getnnz(axis=1)
    nonzero_indices = set(np.where(node_degree > 0)[0])
    required_indices = set(variant_indices).union(sample_indices)
    assert all(idx < A.shape[0] for idx in nonzero_indices)
    assert all(idx < A.shape[0] for idx in variant_indices)
    assert all(idx < A.shape[0] for idx in sample_indices)
    indices_to_keep = np.array(sorted(nonzero_indices.union(required_indices)), dtype=int)

    index_map = -np.ones(A.shape[0], dtype=int)
    index_map[indices_to_keep] = np.arange(len(indices_to_keep))

    A_filt = A[indices_to_keep, :][:, indices_to_keep]
    variant_indices_reindexed = index_map[variant_indices]
    sample_indices_reindexed = index_map[sample_indices]

    return A_filt, variant_indices_reindexed, sample_indices_reindexed


def make_triangular(
    A: csc_matrix, variant_indices: npt.NDArray[np.uint], sample_indices: npt.NDArray[np.uint]
) -> tuple:
    """Topologically reorder graph nodes and reindex variant nodes accordingly.

    Sample/leaf nodes are placed at the tail in reverse sample order.

    **Arguments:**

    - `A`: Input adjacency matrix.
    - `variant_indices`: Variant-node indices for `A`.
    - `sample_indices`: Sample-node indices for `A`.

    **Returns:**

    - Tuple `(A_triangular, variant_indices_reordered)`.
    """
    A_csr = csr_matrix(A)
    order = np.asarray(topological_sort(A_csr, nodes_to_ignore=set(sample_indices)))[: -len(sample_indices)]
    order = np.append(order, sample_indices[::-1])
    inv_order = np.argsort(order).astype(np.int32)

    A_triangular = A[order, :][:, order]
    variant_indices_reordered = inv_order[variant_indices]

    return A_triangular, variant_indices_reordered
