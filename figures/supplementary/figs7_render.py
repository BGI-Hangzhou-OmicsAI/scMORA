"""Plot the shared human cPeaks and cross-study pseudobulk correlations."""

import os
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables"
SOURCE = Path(os.environ.get("SCMORA_PROJECTION_INTERSECTION", str(PAPER / "projection_intersection"))).resolve()
OUT = Path(os.environ.get("SCMORA_S7_ROOT", str(Path(__file__).resolve().parent / "figs7_assets" / "figures"))).resolve()
NAME = "Figure_S7_projection_intersection"
CLASSES = ["T cell", "B cell", "Myeloid cell"]
INK = "#172D39"
MUTED = "#506673"
TEAL = "#08796F"
PALE = "#BFD2D8"


def draw(coverage, cells, correlations):
    lib_a, = correlations.library_a.unique()
    lib_b, = correlations.library_b.unique()
    coverage = coverage.set_index("library_accession", verify_integrity=True).loc[[lib_a, lib_b]]
    counts = cells.pivot(index="library_accession", columns="cell_class", values="cells")
    counts = counts.loc[[lib_a, lib_b], CLASSES]
    shared, = coverage.intersection_intervals.unique()
    reference, = coverage.reference_intervals.unique()
    totals = coverage.structural_intervals
    fractions = shared / totals
    union = totals.sum() - shared
    assert 0 < shared <= totals.min() and totals.max() <= reference
    assert np.allclose(fractions, coverage.intersection_over_structural)
    assert np.allclose(shared / union, coverage.jaccard)
    assert coverage.study_id.nunique() == 2 and (counts >= 50).all().all()
    assert len(correlations) == 9

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    fig.text(.055, .960, "Supplementary Figure S7", fontsize=15, weight="bold")
    fig.text(.055, .931, "Shared cPeaks and cross-study accessibility in human PBMCs",
             fontsize=13, color=MUTED)

    fig.text(.055, .906, "Each native peak must cover at least 40% of a reference interval. Contributions to the same interval are averaged.", fontsize=8.3, color=MUTED)
    fig.text(.055, .872, "A   Structural coverage of hg38 cPeaks", fontsize=12, weight="bold")
    fig.text(.055, .846, f"Of {reference:,} reference intervals, {shared:,} were hit by native peaks in both libraries.")
    ax = fig.add_axes([.29, .703, .61, .10])
    ax.barh([1, 0], [shared, shared], height=.33, color=TEAL)
    ax.barh([1, 0], totals - shared, left=shared, height=.33, color=PALE)
    for y, total in zip([1, 0], totals):
        ax.annotate(f"{total:,}", (total, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set(yticks=[1, 0], yticklabels=[f"{row.study_id}\n{key}" for key, row in coverage.iterrows()],
           ylim=(-.5, 1.6), xlim=(0, totals.max() * 1.18), xlabel="Structurally covered reference intervals")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.locator_params(axis="x", nbins=5)
    ax.tick_params(axis="both", labelsize=8, length=0, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(PALE)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE8EA", linewidth=.6)
    fig.legend(handles=[Patch(facecolor=TEAL, label="Covered in both libraries"),
                        Patch(facecolor=PALE, label="Covered only in this library")],
               loc="center left", bbox_to_anchor=(.285, .816), frameon=False, ncol=2, fontsize=8)
    fraction_a, fraction_b = fractions
    study_a, study_b = coverage.study_id
    fig.text(.055, .646, f"The two libraries share {fraction_a:.1%} of the intervals covered in {study_a} and "
             f"{fraction_b:.1%} of those covered in {study_b}.")
    fig.text(.055, .621, f"The shared intervals comprise {shared / union:.1%} of the {union:,} intervals "
             "covered in either library.", color=MUTED)

    fig.text(.055, .554, "B   Correlation of major-class profiles across studies",
             fontsize=12, weight="bold")
    fig.text(.055, .527, f"Rows show {study_a} ({lib_a}) and columns show {study_b} ({lib_b}).")
    fig.text(.055, .504, "Axis labels give the number of retained cells contributing to each pseudobulk.", color=MUTED)
    values = correlations[["spearman", "pearson"]].to_numpy()
    assert np.isfinite(values).all() and (np.abs(values) <= 1 + 1e-12).all()
    low = min(.9, np.floor(values.min() * 10) / 10)
    norm = Normalize(vmin=low, vmax=1)
    cmap = LinearSegmentedColormap.from_list("accessibility", ["#F3F6F5", "#86BCB6", "#00584F"])
    for x, field, title in [(.153, "spearman", "Spearman ρ"), (.622, "pearson", "Pearson r")]:
        ax = fig.add_axes([x, .220, .31, .224])
        mat = correlations.pivot(index="class_a", columns="class_b", values=field).loc[CLASSES, CLASSES]
        heat = ax.imshow(mat, norm=norm, cmap=cmap, interpolation="nearest")
        for i, j in np.ndindex(mat.shape):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=11,
                    weight="bold" if i == j else "normal",
                    color="white" if norm(v) > .68 else INK)
        ax.set_xticks(range(3), [f"{c}\n{counts.loc[lib_b, c]:,}" for c in CLASSES])
        ax.set_yticks(range(3), [f"{c}\n{counts.loc[lib_a, c]:,}" for c in CLASSES])
        ax.tick_params(axis="both", labelsize=8, length=0, pad=5)
        ax.set_xticks(np.arange(.5, 2.5), minor=True)
        ax.set_yticks(np.arange(.5, 2.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10, weight="bold", pad=8, color=INK)
    cb = fig.colorbar(heat, cax=fig.add_axes([.33, .141, .35, .013]),
                      orientation="horizontal", ticks=np.linspace(low, 1, 5), format="%.2f")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2.5, labelsize=8)
    cb.set_label("Cross-study correlation", fontsize=8)
    fig.text(.055, .069, "Each profile sums projected signal by class across shared intervals, then applies "
             "CP10k and log1p.", fontsize=8.5, color=MUTED)
    fig.text(.055, .047, "All shared intervals enter each correlation, including intervals with zero signal "
             "in both profiles.", fontsize=8.5, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--latex", type=Path)
    args = parser.parse_args()
    coverage, cells, correlations = [pd.read_csv(args.source / f"{name}.tsv", sep="\t") for name in
                                     ("pair_coverage", "class_counts", "correlations")]
    figure = draw(coverage, cells, correlations)
    args.out.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        figure.savefig(args.out / f"{NAME}.{suffix}", dpi=300)
    plt.close(figure)
    if args.latex:
        from shutil import copyfile
        copyfile(args.out / f"{NAME}.pdf", args.latex / f"{NAME}.pdf")


if __name__ == "__main__":
    main()
