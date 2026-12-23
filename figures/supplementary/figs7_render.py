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

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4), facecolor="white")

    # Panel A: Compact structural coverage bars
    fig.text(.055, .935, "A", fontsize=14, weight="bold")
    fig.text(.092, .936, f"Shared hg38 cPeaks ({shared:,} shared · Jaccard {shared / union:.1%})", fontsize=9.2, weight="bold", color=MUTED)
    ax = fig.add_axes([.26, .745, .64, .125])
    ax.barh([1, 0], [shared, shared], height=.38, color=TEAL)
    ax.barh([1, 0], totals - shared, left=shared, height=.38, color=PALE)
    for y, (total, frac) in zip([1, 0], zip(totals, fractions)):
        ax.annotate(f"{total:,} ({frac:.1%} shared)", (total, y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8.0, color=INK)
    ax.set(yticks=[1, 0], yticklabels=[f"{row.study_id}\n{key}" for key, row in coverage.iterrows()],
           ylim=(-.55, 1.55), xlim=(0, totals.max() * 1.35), xlabel="Structurally covered hg38 cPeaks")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.locator_params(axis="x", nbins=5)
    ax.tick_params(axis="both", labelsize=8.0, length=0, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(PALE)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE8EA", linewidth=.6)
    fig.legend(handles=[Patch(facecolor=TEAL, label="Shared"),
                        Patch(facecolor=PALE, label="Library-specific")],
               loc="center left", bbox_to_anchor=(.64, .892), frameon=False, ncol=2, fontsize=8.0)

    # Panel B: Side-by-side Spearman & Pearson heatmaps
    study_a, study_b = coverage.study_id
    fig.text(.055, .645, "B", fontsize=14, weight="bold")
    fig.text(.092, .646, f"Cross-study pseudobulk correlation ({study_a} vs. {study_b})", fontsize=9.2, weight="bold", color=MUTED)
    values = correlations[["spearman", "pearson"]].to_numpy()
    assert np.isfinite(values).all() and (np.abs(values) <= 1 + 1e-12).all()
    low = min(.9, np.floor(values.min() * 10) / 10)
    norm = Normalize(vmin=low, vmax=1)
    cmap = LinearSegmentedColormap.from_list("accessibility", ["#F3F6F5", "#86BCB6", "#00584F"])
    for x, field, title in [(.155, "spearman", "Spearman ρ"), (.615, "pearson", "Pearson r")]:
        ax = fig.add_axes([x, .355, .31, .225])
        mat = correlations.pivot(index="class_a", columns="class_b", values=field).loc[CLASSES, CLASSES]
        heat = ax.imshow(mat, norm=norm, cmap=cmap, interpolation="nearest")
        for i, j in np.ndindex(mat.shape):
            v = mat.iat[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=11,
                    weight="bold" if i == j else "normal",
                    color="white" if norm(v) > .68 else INK)
        ax.set_xticks(range(3), [f"{c}\n({counts.loc[lib_b, c]:,})" for c in CLASSES])
        ax.set_yticks(range(3), [f"{c}\n({counts.loc[lib_a, c]:,})" for c in CLASSES])
        ax.tick_params(axis="both", labelsize=8.0, length=0, pad=5)
        ax.set_xticks(np.arange(.5, 2.5), minor=True)
        ax.set_yticks(np.arange(.5, 2.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=10, weight="bold", pad=8, color=INK)
    cb = fig.colorbar(heat, cax=fig.add_axes([.33, .265, .35, .014]),
                      orientation="horizontal", ticks=np.linspace(low, 1, 5), format="%.2f")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2.2, labelsize=8.0)
    cb.set_label("Cross-study correlation", fontsize=8.2)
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
