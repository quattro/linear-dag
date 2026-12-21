"""Compare physical LinearARG subsetting with fresh inference on a phased 1kGP VCF.

Run with an installed checkout, matplotlib and the indexed high coverage chr22 VCF:
    python benchmarks/benchmark_subset.py INPUT.vcf.gz OUTPUT_DIRECTORY
"""

import argparse
import csv
import hashlib
import json
import sys

from importlib.metadata import version
from pathlib import Path
from time import process_time

import cyvcf2
import numpy as np
import polars as pl

from scipy.sparse import csc_matrix

from linear_dag import LinearARG

REGION = "chr22:20000001-24000000"
SEED = 3610
FRACTIONS = (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def load_panel(path):
    vcf = cyvcf2.VCF(str(path))
    iids = np.repeat(vcf.samples, 2)
    n = len(iids) // 2
    columns, records, flips = [], [], []
    for v in vcf(REGION):
        if not (20000000 < v.POS <= 24000000 and v.is_snp and len(v.ALT) == 1):
            continue
        gt = v.genotype.array()
        if gt.shape != (n, 3) or not gt[:, 2].all():
            raise ValueError(f"Expected phased diploids at {v.POS}")
        alt = gt[:, :2].ravel()
        if alt.min() < 0 or alt.max() > 1:
            raise ValueError(f"Expected complete biallelic calls at {v.POS}")
        count = alt.sum()
        if count == 0 or count == len(alt):
            continue
        flip = count > len(alt) / 2
        columns.append(np.flatnonzero(alt != int(flip)).astype(np.int32))
        records.append((v.CHROM, v.POS, v.ID or ".", v.REF, v.ALT[0]))
        flips.append(flip)
    info = pl.DataFrame(records, schema=["CHROM", "POS", "ID", "REF", "ALT"], orient="row")
    indices = np.concatenate(columns)
    ptr = np.cumsum([0] + [len(c) for c in columns])
    x = csc_matrix((np.ones(len(indices), dtype=np.int8), indices, ptr), (len(iids), len(records)))
    return x, np.array(flips), info, iids


def infer(panel):
    x, flips, info, iids = panel
    return LinearARG.from_genotypes(x, flips, info, iids=iids)


def verify(graph, panel):
    x, flips, info, iids = panel
    np.testing.assert_array_equal(graph.flip, flips)
    np.testing.assert_array_equal(graph.iids.to_numpy(), iids)
    if not graph.variants.collect().equals(info) or graph.shape != x.shape:
        raise AssertionError("Misaligned subset")
    # Extract every haplotype in bounded batches. Compare in original ALT coding.
    rows = x.tocsr()
    for start in range(0, x.shape[0], 256):
        expected = rows[start : start + 256].toarray()
        expected[:, flips] = 1 - expected[:, flips]
        basis = np.eye(len(expected), x.shape[0], k=start)
        actual = graph.rmatmat(basis.T).T
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Genotype mismatch in batch starting at {start}")
    canonical = graph.A.to_csc()
    canonical.sum_duplicates()
    canonical.eliminate_zeros()
    if canonical.nnz != graph.A.nnz:
        raise AssertionError("Duplicate or explicit zero counted as an edge")


def masks(panel, axis, fraction):
    x, _, _, _ = panel
    n, m = x.shape[0] // 2, x.shape[1]
    individuals = np.ones(n, dtype=bool)
    variants = np.ones(m, dtype=bool)
    rng = np.random.default_rng(SEED)
    order_i, order_v = rng.permutation(n), rng.permutation(m)
    if axis == "individuals":
        individuals[order_i[: round(fraction * n)]] = False
        counts = np.asarray(x.T @ individuals.repeat(2).astype(np.int32))
        variants = (counts > 0) & (counts < 2 * individuals.sum())
    else:
        variants[order_v[: round(fraction * m)]] = False
    return individuals, variants


def compare(panel, full, axis, fraction):
    x, flips, info, iids = panel
    individuals, variants = masks(panel, axis, fraction)
    rows = individuals.repeat(2)
    sliced = (x[:, variants][rows, :].tocsc(), flips[variants], info.filter(variants), iids[rows])
    mask = individuals if axis == "individuals" else variants
    result = dict(
        axis=axis,
        target=fraction,
        discarded=1 - mask.mean(),
        individuals=individuals.sum(),
        variants=variants.sum(),
        fixed_removed=(~variants).sum() if axis == "individuals" else 0,
    )
    if axis == "individuals":
        kwargs = dict(individual_mask=individuals, remove_monomorphic=True)
    else:
        kwargs = dict(variant_mask=variants)
    # Include metadata and the index used by matrix products in both timings.
    # The input graph and the matched, sliced genotypes are already in memory.
    for method in ("pruned", "inferred"):
        times = []
        for rep in range(3):
            start = process_time()
            graph = full.subset(**kwargs) if method == "pruned" else infer(sliced)
            graph.calculate_nonunique_indices()
            graph.variants.collect()
            times.append(process_time() - start)
            if rep == 0:
                verify(graph, sliced)
                result[method + "_nodes"] = graph.A.shape[0]
                result[method + "_nnz"] = graph.A.nnz
            del graph
        result[method + "_seconds"] = np.median(times)
        for i, t in enumerate(times):
            result[f"{method}_rep{i + 1}"] = t
    result["verified_per_graph"] = int(rows.sum() * variants.sum())
    print(axis, fraction, result["pruned_seconds"], result["inferred_seconds"], flush=True)
    return result


def plot(out):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    with (out / "pruning.csv").open() as f:
        data = list(csv.DictReader(f))
    styles = {
        "pruned": ("Pruning", "#007780", "o", "-"),
        "inferred": ("Fresh inference", "#32364d", "^", ":"),
    }
    mpl.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#83888d",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 5.35), sharex=True, sharey="row", gridspec_kw={"height_ratios": [1, 1]}
    )
    fig.subplots_adjust(left=0.105, right=0.986, bottom=0.11, top=0.86, wspace=0.14, hspace=0.27)
    for col, axis in enumerate(("individuals", "variants")):
        upper, lower = axes[:, col]
        subset = [r for r in data if r["axis"] == axis]
        x = np.array([float(r["discarded"]) for r in subset])
        for key, (label, color, marker, line) in styles.items():
            nnz = np.array([int(r[key + "_nnz"]) for r in subset])
            style = dict(
                color=color,
                marker=marker,
                ms=3.7,
                lw=1.4,
                linestyle=line,
                label=label,
                markerfacecolor="white" if key == "pruned" else color,
                markeredgewidth=0.8,
            )
            upper.plot(x, nnz / 1e6, **style)
            lower.plot(x, [float(r[key + "_seconds"]) for r in subset], **style)
        upper.set_title(["Individual filtering", "Variant filtering"][col], fontsize=9.5, pad=6)
        upper.text(-0.12, 1.045, "ab"[col], transform=upper.transAxes, fontsize=11, weight="bold")
        upper.set(ylim=(0, 1.56), yticks=np.arange(0, 1.6, 0.3))
        lower.text(-0.12, 1.045, "cd"[col], transform=lower.transAxes, fontsize=11, weight="bold")
        lower.set_yscale("log")
        lower.set(
            xlabel=f"Fraction of {axis} discarded",
            xlim=(-0.022, 1.015),
            xticks=np.linspace(0, 1, 6),
            ylim=(0.004, 70),
            yticks=[0.01, 0.1, 1, 10],
            yticklabels=["0.01", "0.1", "1", "10"],
        )
        for ax in (upper, lower):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e4e6e9", lw=0.5)
    axes[0, 0].set_ylabel("Adjacency NNZ (millions)")
    axes[1, 0].set_ylabel("CPU time (seconds)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.54, 1),
        handlelength=3,
    )
    for fmt in ("png", "pdf"):
        fig.savefig(out / f"pruning.{fmt}", dpi=300)
    plt.close(fig)


def main():
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcf", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    panel = load_panel(args.vcf)
    full = infer(panel)
    print("Full graph", full, flush=True)
    with args.vcf.open("rb") as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
        digest = sha.hexdigest()
    provenance = dict(
        input=args.vcf.name,
        sha256=digest,
        region=REGION,
        seed=SEED,
        workers=args.workers,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=sys.version,
        versions={k: version(k) for k in ("linear-dag", "numpy", "scipy", "polars", "cyvcf2", "matplotlib")},
        flipped=int(panel[1].sum()),
    )
    (args.out / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    tasks = [(a, f) for f in FRACTIONS for a in ("individuals", "variants")]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(compare, panel, full, a, f) for a, f in tasks]
        results = [job.result() for job in jobs]
    with (args.out / "pruning.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    plot(args.out)


if __name__ == "__main__":
    main()
