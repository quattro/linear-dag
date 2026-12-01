import gzip
import logging
import os
import resource
import subprocess
import sys
import time

from os import PathLike
from typing import Optional, Union

import h5py
import numpy as np
import polars as pl
import scipy.sparse as sp

from .core.brick_graph import (
    BrickGraph,
    get_graph_statistics,
    merge_brick_graphs,
    merge_brick_graphs_into,
    read_graph_from_disk,
)
from .core.lineararg import LinearARG, make_triangular, remove_degree_zero_nodes
from .core.one_summed_cy import linearize_brick_graph
from .core.recombination_methods import _recombination_class
from .genotype import write_vcf_to_hdf5
from .memory_logger import MemoryLogger


def _compression_ratio(numerator, denominator):
    """Return a compression ratio without failing for an edge-free graph."""
    if denominator == 0:
        return np.inf if numerator else 1.0
    return numerator / denominator


def _coerce_logger(
    logger: Optional[Union[logging.Logger, MemoryLogger]],
    *,
    log_file: Optional[Union[str, PathLike]] = None,
) -> logging.Logger:
    if isinstance(logger, MemoryLogger):
        return logger.logger
    if logger is not None:
        return logger
    return MemoryLogger(__name__, log_file=log_file).logger


def _peak_memory_mb() -> float:
    maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum_rss / (1024 * 1024) if sys.platform == "darwin" else maximum_rss / 1024


def _check_cached_recombination_method(path, method):
    with h5py.File(path, "r") as handle:
        saved_method = handle.attrs.get("recombination_method", "legacy")
    if saved_method != method:
        raise ValueError(
            f"Existing output {path} uses recombination method {saved_method!r}, "
            f"but {method!r} was requested. Use a separate output directory to change algorithms."
        )


def compress_vcf(
    input_vcf: Union[str, PathLike],
    output_h5: Union[str, PathLike],
    region: Optional[str] = None,
    keep_path: Optional[Union[str, PathLike]] = None,
    flip_minor_alleles: bool = False,
    maf_filter: Optional[float] = None,
    remove_indels: bool = False,
    remove_multiallelics: bool = False,
    add_individual_nodes: bool = False,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    split_multiallelics: bool = False,
    recombination_method: str = "legacy",
):
    """Compress a VCF file into a [`linear_dag.core.lineararg.LinearARG`][] HDF5 file.

    This is the single-step compression entry point: it loads genotype calls
    from one VCF/BCF region, infers a LinearARG, optionally adds individual
    nodes, and writes the result to the package HDF5 schema.

    !!! info

        When `region` is provided, the written HDF5 uses block metadata derived
        from that region so the output can participate in multi-block workflows.

    **Arguments:**

    - `recombination_method`: "legacy" (default) or "msbf".
    - `input_vcf`: Input VCF/BCF path.
    - `output_h5`: Output HDF5 destination.
    - `region`: Optional `chrom:start-end` region string.
    - `keep_path`: Optional file containing sample IDs to keep.
    - `flip_minor_alleles`: Whether to minor-allele flip genotypes while loading.
    - `maf_filter`: Optional MAF filter during VCF loading.
    - `remove_indels`: Whether to remove indel variants.
    - `remove_multiallelics`: Whether to exclude multiallelic sites instead of
      raising an error.
    - `split_multiallelics`: Whether to emit one variant column per ALT allele.
      For multi-step compression, keep the multiallelic choice fixed for the run.
    - `add_individual_nodes`: Whether to append individual nodes before writing.

    **Returns:**

    - `None`.
    """
    _recombination_class(recombination_method)
    logger = _coerce_logger(logger, log_file="memory_usage.log")
    logger.info("Starting compression")

    if keep_path is not None:
        include_samples = load_sample_ids(keep_path)
    else:
        include_samples = None

    linarg = LinearARG.from_vcf(
        path=input_vcf,
        recombination_method=recombination_method,
        region=region,
        include_samples=include_samples,
        flip_minor_alleles=flip_minor_alleles,
        logger=logger,
        maf_filter=maf_filter,
        snps_only=remove_indels,
        remove_multiallelics=remove_multiallelics,
        split_multiallelics=split_multiallelics,
    )
    logger.info(f"Number of variants: {linarg.shape[1]}")
    logger.info(f"Number of samples: {linarg.shape[0]}")
    logger.info(f"Number of nonzeros: {linarg.nnz}")
    num_minor_alleles = linarg.shape[0] * np.sum(np.minimum(linarg.allele_frequencies, 1 - linarg.allele_frequencies))
    logger.info(f"Number of minor alleles: {num_minor_alleles}")
    logger.info(f"Compression ratio: {num_minor_alleles / linarg.nnz}")

    if add_individual_nodes:
        linarg = linarg.add_individual_nodes()
    else:
        logger.info("Computing nonunique indices")
        linarg.calculate_nonunique_indices()
        logger.info(f"Non-unique indices: {linarg.num_nonunique_indices} vs. {linarg.A.shape[0]}")

    if region:
        chrom, pos = region.split(":")
        start, end = pos.split("-")
        block_info = {"chrom": chrom.strip("chr"), "start": int(start), "end": int(end)}
    else:
        block_info = None

    logger.info("Writing to disk")
    linarg.write(output_h5, block_info=block_info)
    logger.info("Done!")


def msc_step0(
    vcf_metadata: Union[str, PathLike],
    large_partition_size: int,
    n_small_blocks: int,
    out: Union[str, PathLike],
    flip_minor_alleles: bool = False,
    keep: Optional[Union[str, PathLike]] = None,
    maf: Optional[float] = None,
    remove_indels: bool = False,
    remove_multiallelics: bool = False,
    sex_path: Optional[Union[str, PathLike]] = None,
    mount_point: Optional[Union[str, PathLike]] = None,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    split_multiallelics: bool = False,
):
    """Plan jobs for the multi-step compression pipeline.

    For each chromosome listed in `vcf_metadata`, this routine queries the first
    and last variant positions, partitions that span into large blocks, and then
    subdivides each large block into `n_small_blocks` smaller regions.

    !!! info

        `bcftools` is required because genomic extents are discovered by shelling
        out to `bcftools query`.

        Choose the multiallelic behavior when creating the run and keep it fixed
        while resuming later steps. Start a new output directory to change between
        rejection, removal, and ALT-specific splitting.

    **Arguments:**

    - `vcf_metadata`: Path to the metadata table describing per-chromosome VCF inputs.
    - `large_partition_size`: Target width of each large genomic partition.
    - `n_small_blocks`: Number of small partitions nested inside each large block.
    - `out`: Output directory for planning metadata and derived artifacts.
    - `flip_minor_alleles`: Whether downstream jobs should flip minor alleles on load.
    - `keep`: Optional sample-ID keep file propagated to downstream steps.
    - `maf`: Optional MAF threshold propagated to downstream steps.
    - `remove_indels`: Whether downstream jobs should exclude indels.
    - `remove_multiallelics`: Whether downstream jobs should exclude multiallelic sites.
    - `split_multiallelics`: Whether downstream jobs should emit one column per ALT.
    - `sex_path`: Optional path to sex annotations propagated to downstream steps.
    - `mount_point`: Optional path prefix prepended to discovered VCF paths.
    - `logger`: Optional logger.

    **Returns:**

    - `None`. Planning metadata are written to disk under `out`.
    """
    logger = _coerce_logger(logger)
    if remove_multiallelics and split_multiallelics:
        raise ValueError("remove_multiallelics and split_multiallelics are mutually exclusive")
    os.makedirs(out, exist_ok=True)

    vcf_meta = pl.read_csv(vcf_metadata, separator=" ")
    # Initialize with proper dtypes
    job_meta = pl.DataFrame(
        {
            "small_job_id": pl.Series(dtype=pl.Int64),
            "large_job_id": pl.Series(dtype=pl.Int64),
            "small_region": pl.Series(dtype=pl.Utf8),
            "large_region": pl.Series(dtype=pl.Utf8),
            "vcf_path": pl.Series(dtype=pl.Utf8),
        }
    )

    n_large_jobs = 0
    for chrom in vcf_meta["chr"].unique():
        chrom_meta = vcf_meta.filter(pl.col("chr") == chrom)

        # accept chrom as either 22 or chr22 as cyvcf2 requires 'chr' as a prefix
        if chrom[:3] != "chr":
            chrom_name = f"chr{chrom}"
        else:
            chrom_name = chrom

        vcf_path = chrom_meta["vcf_path"].item()

        first_coord = subprocess.check_output(
            f"bcftools query -f '%POS\\n' \"{vcf_path}\" | head -n 1", shell=True, text=True
        ).strip()

        # bcftools might not be installed!
        if first_coord == "":
            raise FileNotFoundError("bcftools not found! bcftools is required to run this pipeline.")

        first_coord = int(first_coord)
        # if we made it here, then bcftools is installed
        last_coord = int(
            subprocess.check_output(
                f"bcftools query -f '%POS\\n' \"{vcf_path}\" | tail -n 1", shell=True, text=True
            ).strip()
        )

        large_partitions = get_partitions(first_coord, last_coord, large_partition_size)
        small_partition_size = int(large_partition_size / n_small_blocks)
        small_partitions = [get_partitions(start, end, small_partition_size) for start, end in large_partitions]

        for i, (large_start, large_end) in enumerate(large_partitions):
            for small_start, small_end in small_partitions[i]:
                new_row = pl.DataFrame(
                    {
                        "small_job_id": [job_meta.height],
                        "large_job_id": [n_large_jobs],
                        "small_region": [f"{chrom_name}:{small_start}-{small_end}"],
                        "large_region": [f"{chrom_name}:{large_start}-{large_end}"],
                        "vcf_path": [vcf_path],
                    }
                )
                job_meta = pl.concat([job_meta, new_row])
            n_large_jobs += 1

    params = {
        "large_partition_size": str(large_partition_size),
        "n_small_blocks": str(n_small_blocks),
        "out": str(out),
        "flip_minor_alleles": str(flip_minor_alleles),
        "keep": str(keep),
        "maf": str(maf),
        "remove_indels": str(remove_indels),
        "remove_multiallelics": str(remove_multiallelics),
        "split_multiallelics": str(split_multiallelics),
        "sex_path": str(sex_path),
        "mount_point": "" if mount_point is None else str(mount_point),
    }

    logger.info(f"n_small_jobs: {job_meta.height}, n_large_jobs: {n_large_jobs}")
    job_meta.write_parquet(f"{out}/job_metadata.parquet", metadata=params)


def msc_step1(
    jobs_metadata: Union[str, PathLike],
    small_job_id: int,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
):
    """Run multi-step compression step 1 for one small partition.

    This step streams genotype columns into an on-disk CSC artifact, then builds
    forward and backward graph files from bounded carrier-index batches.

    !!! info

        Step 1 is idempotent with respect to its on-disk outputs. Existing
        genotype matrices or forward/backward graphs are detected and skipped.

    **Arguments:**

    - `jobs_metadata`: Path to `job_metadata.parquet` emitted by `msc_step0`.
    - `small_job_id`: Small-partition job identifier.

    **Returns:**

    - `None`.
    """

    logger = _coerce_logger(logger)
    job_meta = pl.read_parquet(jobs_metadata)
    job = job_meta.filter(pl.col("small_job_id") == small_job_id)
    vcf_path = job["vcf_path"].item()
    region = job["small_region"].item()

    params = pl.read_parquet_metadata(jobs_metadata)
    flip_minor_alleles = params["flip_minor_alleles"] == "True"
    keep = None if params["keep"] == "None" else params["keep"]
    maf = None if params["maf"] == "None" else float(params["maf"])
    remove_indels = params["remove_indels"] == "True"
    remove_multiallelics = params.get("remove_multiallelics", "False") == "True"
    split_multiallelics = params.get("split_multiallelics", "False") == "True"
    sex_path = None if params["sex_path"] == "None" else params["sex_path"]
    mount_point = params["mount_point"]
    out = params["out"]

    genotype_path = f"{mount_point}{out}/genotype_matrices/{small_job_id}_{region}.h5"
    if os.path.exists(genotype_path):
        logger.info(f"Genotype matrix for {small_job_id}_{region} already exists. Skipping.")
    else:
        make_genotype_matrix(
            vcf_path=vcf_path,
            out=out,
            region=region,
            partition_number=small_job_id,
            flip_minor_alleles=flip_minor_alleles,
            samples_path=keep,
            maf_filter=maf,
            remove_indels=remove_indels,
            remove_multiallelics=remove_multiallelics,
            split_multiallelics=split_multiallelics,
            sex_path=sex_path,
            logger=logger,
        )

    forward_graph_path = f"{mount_point}{out}/forward_backward_graphs/{small_job_id}_{region}_forward_graph.h5"
    if os.path.exists(forward_graph_path):
        logger.info(f"Forward backward graph for {small_job_id}_{region} already exists. Skipping.")
    else:
        run_forward_backward(
            out,
            "",
            f"{small_job_id}_{region}",
            logger=logger,
        )  # no mount point needed since matrices are generated in the same job


def msc_step2(
    jobs_metadata: Union[str, PathLike],
    small_job_id: int,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    recombination_method: str = "legacy",
):
    """Run multi-step compression step 2 for one small partition.

    This step builds the brick graph partition from step-1 forward/backward output.

    !!! info

        The output is a recombination-aware brick-graph partition stored under
        `brick_graph_partitions/` for later large-block merging.

    **Arguments:**

    - `recombination_method`: "legacy" (default) or "msbf".
    - `jobs_metadata`: Path to `job_metadata.parquet` emitted by `msc_step0`.
    - `small_job_id`: Small-partition job identifier.

    **Returns:**

    - `None`.

    **Raises:**

    - `FileNotFoundError`: If required step-1 artifacts are missing.
    """
    _recombination_class(recombination_method)

    logger = _coerce_logger(logger)
    job_meta = pl.read_parquet(jobs_metadata)
    job = job_meta.filter(pl.col("small_job_id") == small_job_id)
    region = job["small_region"].item()

    params = pl.read_parquet_metadata(jobs_metadata)
    mount_point = params["mount_point"]
    out = params["out"]

    if not os.path.exists(f"{mount_point}{out}/forward_backward_graphs/{small_job_id}_{region}_forward_graph.h5"):
        raise FileNotFoundError(
            (
                f"{mount_point}{out}/forward_backward_graphs/{small_job_id}_{region}_forward_graph.h5 does not exist.",
                "Please run step 1 before step 2.",
            )
        )
    if os.path.exists(f"{mount_point}{out}/brick_graph_partitions/{small_job_id}_{region}.h5"):
        _check_cached_recombination_method(
            f"{mount_point}{out}/brick_graph_partitions/{small_job_id}_{region}.h5", recombination_method
        )
        logger.info(f"Brick graph for {small_job_id}_{region} already exists. Skipping.")
    else:
        reduction_union_recom(
            out,
            mount_point,
            f"{small_job_id}_{region}",
            logger=logger,
            recombination_method=recombination_method,
        )


def msc_step3(
    jobs_metadata: Union[str, PathLike],
    large_job_id: int,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    recombination_method: str = "legacy",
):
    """Run multi-step compression step 3 for one large partition.

    This step merges small brick-graph partitions and infers a large-partition
    [`linear_dag.core.lineararg.LinearARG`][].

    !!! info

        Empty small partitions are skipped. If every contributing partition is
        empty, the large-partition output is written as an empty HDF5 marker.

    **Arguments:**

    - `recombination_method`: "legacy" (default) or "msbf".
    - `jobs_metadata`: Path to `job_metadata.parquet` emitted by `msc_step0`.
    - `large_job_id`: Large-partition job identifier.

    **Returns:**

    - `None`.

    **Raises:**

    - `FileNotFoundError`: If required step-2 brick-graph artifacts are missing.
    """
    _recombination_class(recombination_method)

    logger = _coerce_logger(logger)
    job_meta = pl.read_parquet(jobs_metadata)
    jobs = job_meta.filter(pl.col("large_job_id") == large_job_id)
    large_region = jobs["large_region"].to_list()[0]

    params = pl.read_parquet_metadata(jobs_metadata)
    mount_point = params["mount_point"]
    out = params["out"]

    if os.path.exists(f"{mount_point}{out}/linear_args/{large_job_id}_{large_region}.h5"):
        _check_cached_recombination_method(
            f"{mount_point}{out}/linear_args/{large_job_id}_{large_region}.h5", recombination_method
        )
        logger.info(f"Linear ARG for {large_job_id}_{large_region} already exists. Skipping.")
        return

    # check that all brick graphs have been generated before merging
    partition_identifiers = []
    for row in jobs.iter_rows(named=True):
        small_job_id = row["small_job_id"]
        small_region = row["small_region"]
        partition_identifier = f"{small_job_id}_{small_region}"
        if not os.path.exists(f"{mount_point}{out}/brick_graph_partitions/{partition_identifier}.h5"):
            raise FileNotFoundError(
                (
                    f"{mount_point}{out}/brick_graph_partitions/{partition_identifier}.h5 does not exist. ",
                    "Please run step 2 on all partitions before step 3.",
                )
            )
        with h5py.File(f"{mount_point}{out}/brick_graph_partitions/{partition_identifier}.h5", "r") as f:
            is_empty = f.attrs.get("is_empty", False)
        if is_empty:
            continue
        partition_identifiers.append(partition_identifier)
    large_partition_identifier = f"{large_job_id}_{large_region}"

    if len(partition_identifiers) == 0:
        with h5py.File(f"{out}/linear_args/{large_partition_identifier}.h5", "w") as f:
            f.attrs["is_empty"] = True
            f.attrs["recombination_method"] = recombination_method
        return

    merge(
        out,
        mount_point,
        partition_identifiers,
        large_partition_identifier,
        logger=logger,
        recombination_method=recombination_method,
    )


def msc_step4(
    jobs_metadata: Union[str, PathLike],
    large_job_id: int,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
):
    """Run multi-step compression step 4 for one large partition.

    This step adds individual nodes to the large-partition
    [`linear_dag.core.lineararg.LinearARG`][] built in step 3.

    !!! info

        As in step 3, empty upstream partitions short-circuit to an empty
        marker file rather than attempting node augmentation.

    **Arguments:**

    - `jobs_metadata`: Path to `job_metadata.parquet` emitted by `msc_step0`.
    - `large_job_id`: Large-partition job identifier.

    **Returns:**

    - `None`.

    **Raises:**

    - `FileNotFoundError`: If required step-2 brick-graph artifacts are missing.
    """

    logger = _coerce_logger(logger)
    job_meta = pl.read_parquet(jobs_metadata)
    jobs = job_meta.filter(pl.col("large_job_id") == large_job_id)
    large_region = jobs["large_region"].to_list()[0]
    large_partition_identifier = f"{large_job_id}_{large_region}"

    params = pl.read_parquet_metadata(jobs_metadata)
    mount_point = params["mount_point"]
    out = params["out"]

    if os.path.exists(f"{mount_point}{out}/individual_linear_args/{large_job_id}_{large_region}.h5"):
        logger.info(f"Individual linear ARG for {large_job_id}_{large_region} already exists. Skipping.")
        return

    partition_identifiers = []
    for row in jobs.iter_rows(named=True):
        small_job_id = row["small_job_id"]
        small_region = row["small_region"]
        p_id = f"{small_job_id}_{small_region}"
        if not os.path.exists(f"{mount_point}{out}/brick_graph_partitions/{p_id}.h5"):
            raise FileNotFoundError(
                (
                    f"{mount_point}{out}/brick_graph_partitions/{p_id}.h5 does not exist. ",
                    "Please run step 2 on all partitions before step 4.",
                )
            )
        with h5py.File(f"{mount_point}{out}/brick_graph_partitions/{p_id}.h5", "r") as f:
            is_empty = f.attrs.get("is_empty", False)
        if is_empty:
            continue
        partition_identifiers.append(p_id)

    if len(partition_identifiers) == 0:
        with h5py.File(f"{out}/individual_linear_args/{large_partition_identifier}.h5", "w") as f:
            f.attrs["is_empty"] = True
        return

    add_individuals_to_linarg(out, mount_point, partition_identifiers, large_partition_identifier, logger=logger)


def msc_step5(
    jobs_metadata: Union[str, PathLike],
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
):
    """Finalize the multi-step pipeline by merging large-partition outputs.

    This stage merges all non-empty large-partition LinearARG files into a
    single project-level HDF5. If individual-node outputs exist, it performs an
    analogous merge for those files as well.

    **Arguments:**

    - `jobs_metadata`: Path to the jobs metadata parquet file.

    **Returns:**

    - `None`.
    """
    params = pl.read_parquet_metadata(jobs_metadata)
    mount_point = params["mount_point"]
    out = params["out"]

    os.makedirs(f"{out}/logs", exist_ok=True)
    logger = _coerce_logger(logger, log_file=f"{out}/logs/msc_step5.log")
    logger.info("Starting merge of LinearARG partitions")

    job_meta = pl.read_parquet(jobs_metadata)

    partition_identifiers = set(
        f"{i}_{region}" for i, region in zip(job_meta["large_job_id"].to_list(), job_meta["large_region"].to_list())
    )

    params = pl.read_parquet_metadata(jobs_metadata)
    mount_point = params["mount_point"]
    out = params["out"]

    final_merge(out, mount_point, partition_identifiers, logger=logger)
    if os.path.exists(f"{mount_point}{out}/individual_linear_args/"):
        final_merge(out, mount_point, partition_identifiers, logger=logger, individual=True)


def final_merge(
    out,
    mount_point,
    partition_identifiers,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    individual=False,
):
    """Merge partitioned [`linear_dag.core.lineararg.LinearARG`][] HDF5 files.

    !!! info

        Each non-empty partition is validated with its stats sidecar before merge.
        Merge fails fast if allele-count checks do not pass.

    **Arguments:**

    - `out`: Output directory containing partition artifacts.
    - `mount_point`: Optional mount prefix used for reading partition files.
    - `partition_identifiers`: Partition IDs to merge.
    - `logger`: Logger used for progress reporting.
    - `individual`: If `True`, merge individual-node
      [`linear_dag.core.lineararg.LinearARG`][] partitions.

    **Returns:**

    - `None`.

    **Raises:**

    - `FileNotFoundError`: If a required partition/stat file is missing.
    - `ValueError`: If allele-count checks fail or no IID dataset is found.
    """

    logger = _coerce_logger(logger)
    non_empty_partition_identifiers = []

    # check that all linear ARGs have been inferred and are correct
    for part_id in partition_identifiers:
        stats_path = f"{mount_point}{out}/linear_args/{part_id}_stats.txt"
        linarg_path = f"{mount_point}{out}/linear_args/{part_id}.h5"
        if not os.path.exists(linarg_path):
            raise FileNotFoundError(
                f"Linear ARG not found: {linarg_path}. Please run step 4 on all partitions before step 5."
            )
        with h5py.File(f"{mount_point}{out}/linear_args/{part_id}.h5", "r") as f:
            is_empty = f.attrs.get("is_empty", False)
        if is_empty:
            continue
        non_empty_partition_identifiers.append(part_id)
        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"Stats file not found: {stats_path}. Please run step 4 on all partitions before step 5."
            )
        if not is_allele_count_correct(stats_path):
            raise ValueError(f"Allele counts do not match for partition {part_id}.")

    if individual:
        output_path = f"{out}/linear_arg_individual.h5"
    else:
        output_path = f"{out}/linear_arg.h5"
    logger.info(f"Merging {len(non_empty_partition_identifiers)} partitions into {output_path}")
    with h5py.File(output_path, "w") as merged:
        iids_saved = False

        for part_id in non_empty_partition_identifiers:
            if individual:
                src_path = f"{mount_point}{out}/individual_linear_args/{part_id}.h5"
            else:
                src_path = f"{mount_point}{out}/linear_args/{part_id}.h5"

            with h5py.File(src_path, "r") as src:
                # handle iids specially
                if not iids_saved and "iids" in src:
                    merged.create_dataset("iids", data=src["iids"][:], compression="gzip", shuffle=True)
                    iids_saved = True

                # Copy everything except 'iids' using the recursive function
                for key in src.keys():
                    if key == "iids":
                        continue

                    if key not in merged:
                        merged.create_group(key)
                    copy_h5_group(src[key], merged[key])

        if not iids_saved:
            raise ValueError("No 'iids' dataset found in any of the input files")
    logger.info("Successfully merged all partitions")


def copy_h5_group(src_group, dest_group):
    """Recursively copy datasets, subgroups, and attributes between HDF5 groups.

    **Arguments:**

    - `src_group`: Source `h5py.Group` or subgroup to copy from.
    - `dest_group`: Destination `h5py.Group` receiving copied contents.

    **Returns:**

    - `None`.
    """
    for key in src_group.keys():
        if isinstance(src_group[key], h5py.Dataset):
            if key in dest_group:
                del dest_group[key]  # Remove if exists to avoid conflicts
            src_group.copy(key, dest_group, name=key)
        elif isinstance(src_group[key], h5py.Group):
            # Recursively copy subgroups
            if key not in dest_group:
                dest_group.create_group(key)
            copy_h5_group(src_group[key], dest_group[key])

    # Copy attributes
    for attr_key, attr_val in src_group.attrs.items():
        dest_group.attrs[attr_key] = attr_val


def get_partitions(interval_start, interval_end, partition_size):
    """Partition an inclusive integer interval into fixed-width subintervals.

    !!! info

        Returned tuples use inclusive coordinates `(start, end)`, matching how
        `msc_step0` currently records job regions before converting them to
        region strings.

    **Arguments:**

    - `interval_start`: Inclusive interval start.
    - `interval_end`: Inclusive interval end.
    - `partition_size`: Target width of each partition.

    **Returns:**

    - List of `(start, end)` tuples covering the input interval.
    """
    num_partitions = int((interval_end - interval_start + 1) / partition_size)
    ticks = np.linspace(interval_start, interval_end + 1, num_partitions + 1).astype(int)
    ends = ticks[1:] - 1
    starts = ticks[:-1]
    intervals = [(start, end) for start, end in zip(starts, ends)]
    return intervals


def make_genotype_matrix(
    vcf_path: Union[str, PathLike],
    out: Union[str, PathLike],
    region: str,
    partition_number: int,
    phased: bool = True,
    flip_minor_alleles: bool = False,
    samples_path: Optional[Union[str, PathLike]] = None,
    maf_filter: Optional[float] = None,
    remove_indels: bool = False,
    remove_multiallelics: bool = False,
    sex_path=None,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    split_multiallelics: bool = False,
):
    """Stream one regional genotype matrix plus variant metadata sidecars.

    This helper reads one genomic region from a VCF/BCF, appends bounded batches
    of sparse columns to HDF5, and writes variant metadata to a text sidecar used
    by later merge stages.

    !!! info

        Empty regions are represented explicitly by an `is_empty` HDF5 attribute
        and a sentinel metadata text file so downstream steps can skip them
        deterministically.

        Multiallelic variants raise an error unless removal or splitting is enabled.
        The setting comes from Step 0 and remains fixed for the run.
    """
    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/variant_metadata/", exist_ok=True)
    os.makedirs(f"{out}/genotype_matrices/", exist_ok=True)

    logger = _coerce_logger(logger, log_file=f"{out}/logs/{partition_number}_{region}_make_genotype_matrix.log")

    if samples_path is not None:
        samples = load_sample_ids(samples_path)
    else:
        samples = None

    if sex_path is None:
        sex = None
    else:
        with open(sex_path, "r") as f:
            sex = np.array([int(line.strip()) for line in f])

    logger.info("Streaming VCF columns to sparse genotype storage")
    t1 = time.time()
    genotype_path = f"{out}/genotype_matrices/{partition_number}_{region}.h5"
    v_info = write_vcf_to_hdf5(
        vcf_path,
        genotype_path,
        phased=phased,
        region=region,
        flip_minor_alleles=flip_minor_alleles,
        samples=samples,
        maf_filter=maf_filter,
        remove_indels=remove_indels,
        remove_multiallelics=remove_multiallelics,
        split_multiallelics=split_multiallelics,
        sex=sex,
        logger=logger,
    )
    if v_info is None:
        logger.info("No variants found")
        with open(f"{out}/variant_metadata/{partition_number}_{region}.txt", "w") as f:
            f.write("# No variants found in this region\n")

        return None

    t2 = time.time()
    with h5py.File(genotype_path, "r") as f:
        shape = tuple(f["shape"][:])
        nnz = int(f["data"].shape[0])
    logger.info(f"VCF streaming completed in {np.round(t2 - t1, 3)} seconds")
    logger.info(
        "Step-1 genotype audit: remove_multiallelics=%s split_multiallelics=%s "
        "shape=%s nnz=%s elapsed_seconds=%.3f peak_memory_mb=%.1f",
        remove_multiallelics,
        split_multiallelics,
        shape,
        nnz,
        t2 - t1,
        _peak_memory_mb(),
    )
    logger.info("Saving variant metadata")

    v_info.write_csv(f"{out}/variant_metadata/{partition_number}_{region}.txt", separator=" ")


def run_forward_backward(
    out,
    mount_point,
    partition_identifier,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
):
    """Run forward/backward brick-graph construction for one partition.

    **Arguments:**

    - `out`: Output directory for logs and graph artifacts.
    - `mount_point`: Optional mount prefix for remote/object storage.
    - `partition_identifier`: Partition key used to locate genotype inputs.

    **Returns:**

    - `None`. Writes forward/backward graph files and logs to disk.
    """
    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/forward_backward_graphs/", exist_ok=True)

    logger = _coerce_logger(logger, log_file=f"{out}/logs/{partition_identifier}_forward_backward.log")
    logger.info("Loading genotype shape")
    t1 = time.time()
    genotype_path = f"{mount_point}{out}/genotype_matrices/{partition_identifier}.h5"
    with h5py.File(genotype_path, "r") as f:
        is_empty = f.attrs.get("is_empty", False)
        if is_empty:
            with h5py.File(f"{out}/forward_backward_graphs/{partition_identifier}_forward_graph.h5", "w") as f:
                f.attrs["is_empty"] = True
            with h5py.File(f"{out}/forward_backward_graphs/{partition_identifier}_backward_graph.h5", "w") as f:
                f.attrs["is_empty"] = True
            with open(f"{out}/forward_backward_graphs/{partition_identifier}_sample_indices.txt", "w") as f:
                f.write("# No variants found in this region\n")
            logger.info("Genotype matrix is empty")
            return None
        shape = tuple(f["shape"][:])
    t2 = time.time()
    logger.info(f"Genotype shape {shape} loaded in {np.round(t2 - t1, 3)} seconds")
    logger.info("Running sequential forward and backward brick graph algorithms from disk")
    t3 = time.time()
    sample_indices = BrickGraph.forward_backward_from_hdf5(
        genotype_path,
        add_samples=True,
        out=f"{out}/forward_backward_graphs/{partition_identifier}",
        exclude_singletons=True,
    )
    np.savetxt(f"{out}/forward_backward_graphs/{partition_identifier}_sample_indices.txt", sample_indices)
    t4 = time.time()
    logger.info(f"Forward and backward brick graph algorithms completed in {np.round(t4 - t3, 3)} seconds")


def reduction_union_recom(
    out,
    mount_point,
    partition_identifier,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    recombination_method: str = "legacy",
):
    """Build one recombination-aware brick-graph partition from step-1 artifacts.

    The routine reads the genotype shape plus forward/backward graphs, forms the
    reduction-union graph, inserts recombination nodes, and writes the resulting
    adjacency plus index arrays to disk. Genotype column pointers are loaded only
    after graph serialization for final statistics.

    !!! info

        Empty genotype partitions short-circuit to an empty output marker under
        `brick_graph_partitions/`.

    `recombination_method` selects "legacy" (default) or "msbf".
    """
    recombination_cls = _recombination_class(recombination_method)
    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/brick_graph_partitions/", exist_ok=True)

    logger = _coerce_logger(logger, log_file=f"{out}/logs/{partition_identifier}_reduction_union_recom.log")

    logger.info("Loading forward and backward graphs and sample indices")
    t1 = time.time()
    with h5py.File(f"{mount_point}{out}/genotype_matrices/{partition_identifier}.h5", "r") as f:
        is_empty = f.attrs.get("is_empty", False)
        if is_empty:
            with h5py.File(f"{out}/brick_graph_partitions/{partition_identifier}.h5", "w") as f:
                f.attrs["is_empty"] = True
                f.attrs["recombination_method"] = recombination_method
            return None
        n, m = f["shape"][:]
        genotype_indptr = f["indptr"][:]
        allele_counts = np.diff(genotype_indptr)
        singleton_columns = np.flatnonzero(allele_counts == 1)
        inference_columns = np.flatnonzero(allele_counts != 1)
        singleton_carriers = (
            f["indices"][genotype_indptr[singleton_columns]] if len(singleton_columns) > 0 else np.array([], dtype=int)
        )
    forward_graph = read_graph_from_disk(
        f"{mount_point}{out}/forward_backward_graphs/{partition_identifier}_forward_graph.h5"
    )
    backward_graph = read_graph_from_disk(
        f"{mount_point}{out}/forward_backward_graphs/{partition_identifier}_backward_graph.h5"
    )
    sample_indices = np.loadtxt(f"{mount_point}{out}/forward_backward_graphs/{partition_identifier}_sample_indices.txt")
    t2 = time.time()
    logger.info(f"Loaded in {np.round(t2 - t1, 3)} seconds")

    logger.info("Combining nodes and computing reduction union")
    t3 = time.time()
    combine = BrickGraph.combine_graphs_packed if recombination_method == "legacy" else BrickGraph.combine_graphs
    graph_input, inference_variant_indices = combine(
        forward_graph,
        backward_graph,
        len(inference_columns),
    )
    # Restore the original column order after inference on the compact matrix.
    variant_indices = np.empty(m, dtype=np.int64)
    variant_indices[inference_columns] = np.asarray(inference_variant_indices)
    variant_indices[singleton_columns] = np.asarray(sample_indices, dtype=int)[singleton_carriers]
    del forward_graph, backward_graph
    t4 = time.time()
    logger.info(f"Combined nodes and computed reduction union in {np.round(t4 - t3, 3)} seconds")

    logger.info("Finding recombinations (%s)", recombination_method)
    t5 = time.time()
    if recombination_method == "legacy":
        recom = recombination_cls.from_packed_edges(graph_input)
    else:
        recom = recombination_cls.from_graph(graph_input)
    del graph_input
    for i in sample_indices:
        assert len(list(recom.successors(int(i)))) == 0
    recom.find_recombinations()
    t6 = time.time()
    logger.info(f"Found recombinations in {np.round(t6 - t5, 3)} seconds")

    for i in sample_indices:
        assert len(list(recom.successors(int(i)))) == 0

    indptr, indices, data, num_nodes = recom.to_csc_arrays()
    del recom
    brickgraph_nnz = len(data)

    logger.info("Saving brick graph")
    with h5py.File(f"{out}/brick_graph_partitions/{partition_identifier}.h5", "w") as f:
        f.attrs["recombination_method"] = recombination_method
        f.attrs["n"] = num_nodes
        f.create_dataset("indptr", data=indptr, compression="gzip", shuffle=True)
        f.create_dataset("indices", data=indices, compression="gzip", shuffle=True)
        f.create_dataset("data", data=data, compression="gzip", shuffle=True)
        f.create_dataset("variant_indices", data=np.array(variant_indices), compression="gzip", shuffle=True)
        f.create_dataset("sample_indices", data=np.array(sample_indices), compression="gzip", shuffle=True)

    del indptr, indices, data
    af = np.diff(genotype_indptr) / n
    geno_nnz = np.sum(n * np.minimum(af, 1 - af))
    nnz_ratio = _compression_ratio(geno_nnz, brickgraph_nnz)
    logger.info(
        "Stats - n: %s, m: %s, geno_nnz: %s, brickgraph_nnz: %s, nnz_ratio: %s",
        n,
        m,
        geno_nnz,
        brickgraph_nnz,
        nnz_ratio,
    )


def infer_brick_graph(
    out,
    mount_point,
    partition_identifier,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    recombination_method: str = "legacy",
):
    """Infer a brick graph directly from one genotype-matrix partition.

    This is a single-shot alternative to the forward/backward plus
    reduction-union route. It loads the partition genotype matrix, infers a
    brick graph, inserts recombinations, and writes the resulting partition.

    `recombination_method` selects "legacy" (default) or "msbf".
    """
    recombination_cls = _recombination_class(recombination_method)
    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/brick_graph_partitions/", exist_ok=True)

    logger = _coerce_logger(logger, log_file=f"{out}/logs/{partition_identifier}_infer_brick_graph.log")
    logger.info("Loading genotype matrix")
    t1 = time.time()
    with h5py.File(f"{mount_point}{out}/genotype_matrices/{partition_identifier}.h5", "r") as f:
        genotypes = sp.csc_matrix((f["data"][:], f["indices"][:], f["indptr"][:]), shape=f["shape"][:])
    n, m = genotypes.shape
    t2 = time.time()
    logger.info(f"Genotype matrix loaded in {np.round(t2 - t1, 3)} seconds")
    logger.info("Inferring brick graph")
    brick_graph, sample_indices, variant_indices = BrickGraph.from_genotypes(genotypes)
    t3 = time.time()
    logger.info(f"Brick graph inferred in {np.round(t3 - t2, 3)} seconds")
    logger.info("Finding recombinations (%s)", recombination_method)
    recom = recombination_cls.from_graph(brick_graph)
    recom.find_recombinations()
    t4 = time.time()
    logger.info(f"Recombinations found in {np.round(t4 - t3, 3)} seconds")
    adj_mat = recom.to_csc()

    logger.info("Saving brick graph")
    with h5py.File(f"{out}/brick_graph_partitions/{partition_identifier}.h5", "w") as f:
        f.attrs["recombination_method"] = recombination_method
        f.attrs["n"] = adj_mat.shape[0]
        f.create_dataset("indptr", data=adj_mat.indptr, compression="gzip", shuffle=True)
        f.create_dataset("indices", data=adj_mat.indices, compression="gzip", shuffle=True)
        f.create_dataset("data", data=adj_mat.data, compression="gzip", shuffle=True)
        f.create_dataset("variant_indices", data=np.array(variant_indices), compression="gzip", shuffle=True)
        f.create_dataset("sample_indices", data=np.array(sample_indices), compression="gzip", shuffle=True)

    af = np.diff(genotypes.indptr) / n
    geno_nnz = np.sum(n * np.minimum(af, 1 - af))
    nnz_ratio = _compression_ratio(geno_nnz, adj_mat.nnz)
    logger.info(f"Stats - n: {n}, m: {m}, geno_nnz: {geno_nnz}, brickgraph_nnz: {adj_mat.nnz}, nnz_ratio: {nnz_ratio}")


def merge(
    out,
    mount_point,
    partition_identifiers,
    partition_identifier,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
    recombination_method: str = "legacy",
):
    """Merge brick-graph partitions into one large-partition LinearARG.

    This stage merges non-empty brick-graph partitions for a large region,
    reinfers recombinations on the merged graph, linearizes the result, loads
    variant metadata and flip vectors, and writes the final large-partition
    [`linear_dag.core.lineararg.LinearARG`][].

    `recombination_method` selects "legacy" (default) or "msbf".
    """
    recombination_cls = _recombination_class(recombination_method)

    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/linear_args/", exist_ok=True)

    logger = _coerce_logger(logger, log_file=f"{out}/logs/merge.log")
    logger.info("Merging brick graphs")
    t1 = time.time()

    brick_graph_dir = f"{mount_point}{out}/brick_graph_partitions"
    num_samples, number_of_nodes, number_of_edges = get_graph_statistics(brick_graph_dir, partition_identifiers)
    edge_capacity = max(number_of_edges + 2, (5 * number_of_edges + 3) // 4)
    node_capacity = number_of_nodes + number_of_edges // 4 + 1
    if recombination_method == "legacy":
        merged_graph_recom = recombination_cls(node_capacity, edge_capacity)
        merged_graph_recom._limit_initial_edge_capacity(number_of_edges + 2)
        variant_indices, num_samples, merged_number_of_nodes, merged_number_of_edges = merge_brick_graphs_into(
            merged_graph_recom, brick_graph_dir, partition_identifiers, num_samples, number_of_nodes
        )
        if merged_number_of_nodes != number_of_nodes or merged_number_of_edges != number_of_edges:
            raise ValueError("Merged graph size does not match partition metadata")
    else:
        merged_graph, variant_indices, num_samples, _ = merge_brick_graphs(brick_graph_dir, partition_identifiers)
        edge_capacity = merged_graph.max_edges
    t2 = time.time()
    logger.info(f"Brick graphs merged in {np.round(t2 - t1, 3)} seconds")
    logger.info(
        "Step 3 graph capacity - active_edges: %s, reserved_edges: %s, fill_ratio: %.3f",
        number_of_edges,
        edge_capacity,
        number_of_edges / edge_capacity if edge_capacity else 0.0,
    )

    logger.info("Finding recombinations (%s)", recombination_method)
    t3 = time.time()
    if recombination_method == "legacy":
        merged_graph_recom.compute_cliques()
        merged_graph_recom.collect_cliques(number_of_edges + 2)
    else:
        merged_graph_recom = recombination_cls.from_graph(merged_graph)
        del merged_graph
    merged_graph_recom.find_recombinations()
    if recombination_method == "legacy" and merged_graph_recom.max_edges != number_of_edges + 2:
        raise RuntimeError("Recombination exceeded its two-edge working reserve")
    t4 = time.time()
    logger.info(f"Recombinations found in {np.round(t4 - t3, 3)} seconds")
    if recombination_method == "legacy":
        merged_graph_recom.release_workspace()
        merged_graph_recom._activate_initial_edge_reserve()
    logger.info("Linearizing brick graph")
    t5 = time.time()
    A = sp.csc_matrix(linearize_brick_graph(merged_graph_recom))
    t6 = time.time()
    logger.info(f"Linearized brick graph in {np.round(t6 - t5, 3)} seconds")
    logger.info(
        "Step 3 final graph capacity - active_edges: %s, edge_capacity: %s, fallback_expanded: %s",
        merged_graph_recom.number_of_edges,
        merged_graph_recom.max_edges,
        merged_graph_recom.max_edges > edge_capacity,
    )
    del merged_graph_recom
    sample_indices = np.arange(num_samples)

    logger.info("Reading variant metadata and flip")

    df_list = [
        pl.read_csv(f"{mount_point}{out}/variant_metadata/{p_id}.txt", separator=" ") for p_id in partition_identifiers
    ]
    df = pl.concat(df_list)
    var_info = df.lazy()
    flip = []
    iids = None
    sex = None
    for p_id in partition_identifiers:
        with h5py.File(f"{mount_point}{out}/genotype_matrices/{p_id}.h5", "r") as f:
            flip_partition = list(f["flip"][:])
            if iids is None:
                iids = [iid.decode("utf-8") for iid in list(f["iids"][:])]
            if "sex" in f and sex is None:
                sex = f["sex"][:]
        flip += flip_partition
    flip = np.array(flip)
    iids = pl.Series("iids", iids)

    logger.info("Triangularizing and computing nonunique indices")
    A_filt, variant_indices_reindexed, sample_indices_reindexed = remove_degree_zero_nodes(
        A, variant_indices, sample_indices
    )
    A_tri, variant_indices_tri = make_triangular(A_filt, variant_indices_reindexed, sample_indices_reindexed)
    linarg = LinearARG(A_tri, variant_indices_tri, flip, len(sample_indices), variants=var_info, sex=sex, iids=iids)
    linarg.calculate_nonunique_indices()
    logger.info(f"Non-unique indices: {linarg.num_nonunique_indices} vs. {linarg.A.shape[0]}")
    logger.info("Saving linear ARG")

    block = {
        "chrom": partition_identifier.split("_")[1].split(":")[0],
        "start": partition_identifier.split("_")[1].split(":")[1].split("-")[0],
        "end": partition_identifier.split("_")[1].split(":")[1].split("-")[1],
    }

    linarg.write(f"{out}/linear_args/{partition_identifier}.h5", block_info=block)
    with h5py.File(f"{out}/linear_args/{partition_identifier}.h5", "a") as f:
        f.attrs["recombination_method"] = recombination_method
    logger.info("Computing linear ARG stats")
    get_linarg_stats(out, mount_point, partition_identifiers, partition_identifier, linarg)

    return


def _read_genotype_partition_stats(filename):
    """Read per-column counts without materializing a SciPy sparse matrix."""
    with h5py.File(filename, "r") as f:
        num_rows, num_columns = map(int, f["shape"][:])
        indptr = np.asarray(f["indptr"][:], dtype=np.int64)
        data = f["data"][:]

    column_nnz = np.diff(indptr)
    folded_nnz = int(np.minimum(column_nnz, num_rows - column_nnz).sum(dtype=np.int64))
    sum_dtype = np.float64 if np.issubdtype(data.dtype, np.floating) else np.int64
    allele_counts = np.zeros(num_columns, dtype=sum_dtype)
    nonempty_columns = np.flatnonzero(column_nnz)
    if nonempty_columns.size:
        allele_counts[nonempty_columns] = np.add.reduceat(
            data,
            indptr[nonempty_columns],
            dtype=sum_dtype,
        )
    return folded_nnz, allele_counts


def get_linarg_stats(out, mount_point, partition_identifiers, partition_identifier, linarg=None):
    """Compute and persist validation stats for a large-partition LinearARG.

    The current checks compare allele counts derived from the LinearARG against
    allele counts recomputed from the contributing genotype partitions.

    **Arguments:**

    - `out`: Output directory containing partition artifacts.
    - `mount_point`: Optional mount prefix for genotype and LinearARG reads.
    - `partition_identifiers`: Small-partition IDs contributing to this partition.
    - `partition_identifier`: Large-partition identifier being validated.
    - `linarg`: Optional in-memory [`linear_dag.core.lineararg.LinearARG`][].

    **Returns:**

    - `None`. A stats sidecar text file is written under `linear_args/`.
    """
    if linarg is None:
        linarg = LinearARG.read(
            f"{mount_point}{out}/linear_args/{partition_identifier}.h5", block=partition_identifier.split("_")[1]
        )

    linarg.flip = np.zeros(linarg.shape[1], dtype=bool)

    v = np.ones(linarg.shape[0])
    allele_count_from_linarg = v @ linarg

    genotypes_nnz = 0
    allele_counts = []
    for p_id in partition_identifiers:
        partition_nnz, partition_allele_counts = _read_genotype_partition_stats(
            f"{mount_point}{out}/genotype_matrices/{p_id}.h5"
        )
        genotypes_nnz += partition_nnz
        allele_counts.append(partition_allele_counts)
    allele_counts_from_genotype = np.concatenate(allele_counts)

    stats = [
        linarg.shape[0],
        linarg.shape[1],
        genotypes_nnz,
        linarg.nnz,
        np.round(_compression_ratio(genotypes_nnz, linarg.nnz), 3),
        np.all(allele_counts_from_genotype == allele_count_from_linarg),
    ]
    stats = [str(x) for x in stats]
    with open(f"{out}/linear_args/{partition_identifier}_stats.txt", "w") as file:
        file.write(
            " ".join(
                [
                    "n",
                    "m",
                    "genotypes_nnz",
                    "linarg_nnz",
                    "linarg_nnz_ratio",
                    "correct_allele_counts",
                ]
            )
            + "\n"
        )
        file.write(" ".join(stats) + "\n")

    return


def is_allele_count_correct(stats_file_path):
    """Read a stats sidecar file and return whether allele-count validation passed.

    **Arguments:**

    - `stats_file_path`: Path to `*_stats.txt` file written by pipeline steps.

    **Returns:**

    - `True` when `correct_allele_counts` is present and set to true, else `False`.
    """

    with open(stats_file_path, "r") as f:
        # Read header and data lines
        header = f.readline().strip().split()
        data = f.readline().strip().split()

        # Find the index of 'correct_allele_counts' in the header
        try:
            idx = header.index("correct_allele_counts")
            # Convert the string to boolean
            return data[idx].lower() == "true"
        except (ValueError, IndexError):
            return False


def add_individuals_to_linarg(
    out,
    mount_point,
    partition_identifiers,
    partition_identifier,
    logger: Optional[Union[logging.Logger, MemoryLogger]] = None,
):
    """Load a partition [`linear_dag.core.lineararg.LinearARG`][], add individual nodes, and write output stats.

    **Arguments:**

    - `out`: Output directory containing partition artifacts.
    - `mount_point`: Optional mount prefix for input partition reads.
    - `partition_identifiers`: Small-partition IDs used for downstream stats checks.
    - `partition_identifier`: Large-partition identifier being processed.

    **Returns:**

    - `None`.
    """

    os.makedirs(f"{out}/logs/", exist_ok=True)
    os.makedirs(f"{out}/individual_linear_args/", exist_ok=True)
    logger = _coerce_logger(logger, log_file=f"{out}/logs/add_individual_nodes.log")

    logger.info("Loading linear ARG")
    t1 = time.time()
    with h5py.File(str(f"{mount_point}{out}/linear_args/{partition_identifier}.h5"), "r") as f:
        block_name = list(f.keys())[0]
    temp = LinearARG.read(f"{mount_point}{out}/linear_args/{partition_identifier}.h5", block=block_name)
    t2 = time.time()
    logger.info(f"Linear ARG loaded in {np.round(t2 - t1, 3)} seconds")

    logger.info("Adding individual nodes to the linear ARG")
    t3 = time.time()
    linarg = temp.add_individual_nodes()
    t4 = time.time()
    logger.info(f"Individual nodes added in {np.round(t4 - t3, 3)} seconds")

    logger.info("Saving linear ARG")
    block_info = {
        "chrom": block_name.split(":")[0],
        "start": block_name.split(":")[1].split("-")[0],
        "end": block_name.split(":")[1].split("-")[1],
    }

    linarg.write(f"{out}/individual_linear_args/{partition_identifier}", block_info=block_info)

    logger.info("Computing linear ARG stats")
    get_linarg_individual_stats(out, mount_point, partition_identifiers, partition_identifier, linarg)


def get_linarg_individual_stats(out, mount_point, partition_identifiers, partition_identifier, linarg=None):
    """Compute and persist summary stats for an individual-node [`linear_dag.core.lineararg.LinearARG`][] partition.

    **Arguments:**

    - `out`: Output directory containing partition artifacts.
    - `mount_point`: Optional mount prefix for genotype matrix reads.
    - `partition_identifiers`: Small-partition IDs contributing to this partition.
    - `partition_identifier`: Large-partition identifier being validated.
    - `linarg`: Optional in-memory [`linear_dag.core.lineararg.LinearARG`][];
      when omitted, it is loaded from disk.

    **Returns:**

    - `None`.
    """

    if linarg is None:
        linarg = LinearARG.read(
            f"{out}/individual_linear_args/{partition_identifier}.h5", block=partition_identifier.split("_")[1]
        )

    linarg.flip = np.zeros(linarg.shape[1], dtype=bool)

    v = np.ones(linarg.shape[0])
    allele_count_from_linarg = v @ linarg

    genotypes_nnz = 0
    allele_counts = []
    carrier_counts = []
    for p_id in partition_identifiers:
        with h5py.File(f"{mount_point}{out}/genotype_matrices/{p_id}.h5", "r") as f:
            genotypes = sp.csc_matrix((f["data"][:], f["indices"][:], f["indptr"][:]), shape=f["shape"][:])

        genotypes_nnz += np.sum(
            [
                np.minimum(genotypes[:, i].nnz, genotypes.shape[0] - genotypes[:, i].nnz)
                for i in range(genotypes.shape[1])
            ]
        )

        v_0 = np.ones(genotypes.shape[0])
        allele_counts.append(v_0 @ genotypes)
        carrier_counts.append(get_carrier_counts(genotypes, sex=linarg.sex))

    allele_counts_from_genotype = np.concatenate(allele_counts)
    carrier_counts_from_genotype = np.concatenate(carrier_counts)

    stats = [
        linarg.shape[0],
        linarg.shape[1],
        genotypes_nnz,
        linarg.nnz,
        np.round(genotypes_nnz / linarg.nnz, 3),
        np.allclose(allele_counts_from_genotype, allele_count_from_linarg),
        np.allclose(carrier_counts_from_genotype, linarg.number_of_carriers()),
    ]
    stats = [str(x) for x in stats]
    with open(f"{out}/individual_linear_args/{partition_identifier}_stats.txt", "w") as file:
        file.write(
            " ".join(
                [
                    "n",
                    "m",
                    "genotypes_nnz",
                    "linarg_nnz",
                    "linarg_nnz_ratio",
                    "correct_allele_counts",
                    "correct_carrier_counts",
                ]
            )
            + "\n"
        )
        file.write(" ".join(stats) + "\n")


def get_carrier_counts(genotypes, sex=None):
    """Compute per-variant carrier counts at the individual level.

    !!! info

        When `sex` is provided, males (`1`) are treated as haploid and females (`0`)
        as diploid while constructing the haplotype-to-individual projection matrix.

    **Arguments:**

    - `genotypes`: Haplotype-by-variant sparse genotype matrix.
    - `sex`: Optional sex vector (`0` female / `1` male).

    **Returns:**

    - NumPy array with number of carriers per variant.

    **Raises:**

    - `AssertionError`: If `sex` is omitted and haplotype count is odd.
    """

    n_haplotypes, n_variants = genotypes.shape

    if sex is None:
        assert n_haplotypes % 2 == 0, "Expected even number of haplotypes for diploid individuals"
        sex = np.zeros(n_haplotypes // 2, dtype=np.uint8)  # Treat all as female (diploid)

    n_individuals = sex.shape[0]
    row_indices = []
    col_indices = []
    data = []

    haplo_idx = 0
    for i in range(n_individuals):
        if sex[i] == 0:
            row_indices += [i, i]
            col_indices += [haplo_idx, haplo_idx + 1]
            data += [1, 1]
            haplo_idx += 2
        else:
            row_indices.append(i)
            col_indices.append(haplo_idx)
            data.append(1)
            haplo_idx += 1

    P = sp.csc_matrix((data, (row_indices, col_indices)), shape=(n_individuals, n_haplotypes))
    individual_genotypes = P @ genotypes
    carriers = (individual_genotypes > 0).sum(axis=0).A1

    return carriers


def load_sample_ids(sample_path: Union[str, PathLike]) -> list[str]:
    """Load sample identifiers from a plain-text or gzipped keep file.

    !!! info

        The file may be headerless only when it contains exactly one
        whitespace-delimited column. Multi-column inputs must include `IID` or
        `#IID` in the header row.

    **Arguments:**

    - `sample_path`: Path to the sample-ID file.

    **Returns:**

    - List of sample identifiers as strings, in file order.
    """
    opener = gzip.open if str(sample_path).endswith(".gz") else open

    sample_ids = []
    with opener(sample_path, "rt") as f:
        first_line = f.readline().rstrip("\n")
        cols = first_line.split()
        # check if "IID" is in the first row
        if "IID" not in cols and "#IID" not in cols:
            if len(cols) == 1:
                # there is exactly 1 column, no header, first_line contains the first sample id
                iid_idx = 0
                sample_ids.append(first_line)
            elif len(cols) > 1:
                # we have multiple columns and none of them are denoted with `IID`
                raise ValueError("Multi-column sample ID file does not contain `IID` column")
            else:
                # we have no columns
                raise ValueError("Empty line in sample ID file")
        else:
            # Header mode: find the IID column index
            if "IID" in cols:
                iid_idx = cols.index("IID")
            elif "#IID" in cols:
                iid_idx = cols.index("#IID")

        # read each line and extract the IID column
        # iid_idx should be defined by here
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) > iid_idx:
                sample_ids.append(parts[iid_idx])
            else:
                # malformed line
                raise ValueError(f"Sample ID file contains misshaped row: {line}")

    return sample_ids
