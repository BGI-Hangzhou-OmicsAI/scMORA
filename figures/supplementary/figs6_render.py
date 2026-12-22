"""Build the projection QC plate and its unweighted library-level summary."""

import os
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


RELEASE_ROOT = Path(os.environ.get("SCMORA_RELEASE_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
PAPER = RELEASE_ROOT / "source_tables" / "paper"
TABLE = Path(os.environ.get("SCMORA_PROJECTION_TABLE", str(PAPER / "Table_S_projection_QC.tsv"))).resolve()
FIGURE_DIR = Path(os.environ.get("SCMORA_S6_ROOT", str(Path(__file__).resolve().parent / "figs6_assets"))).resolve()
NAME = "Figure_S6_projection_QC"
METRICS = [
    ("source_peak_mapped_fraction", "Native peaks mapped", "Native peaks (%)"),
    ("source_count_mapped_fraction", "Native counts mapped", "Native counts (%)"),
    ("projected_to_native_signal_ratio", "Projected signal / native counts", "Ratio"),
    ("multi_target_peak_fraction", "Native peaks with multiple targets", "Native peaks (%)"),
    ("mean_reference_targets_per_mapped_peak", "Targets per mapped peak", "Mean targets per mapped peak"),
    ("reference_structural_coverage", "Reference intervals covered", "Reference intervals (%)"),
    ("projected_nonzero_column_fraction", "Reference intervals with signal", "Reference intervals (%)"),
]
LOSS = ["projection_liftover_loss_fraction", "upstream_liftover_loss_fraction"]
EXPECTED = {
    ("Human", "All"): 909, ("Human", "Direct"): 882,
    ("Human", "At projection"): 10, ("Human", "Upstream"): 17,
    ("Mouse", "All"): 412, ("Mouse", "Direct"): 402, ("Mouse", "At projection"): 10,
}
Y = [6.7, 5.7, 4.7, 3.7, 2.0, 1.0, 0.0]
INK, GRAY = "#172D39", "#536973"
COLOR = {"Human": "#326BAA", "Mouse": "#007C70"}


def summarize(data):
    names = {"Homo_sapiens": "Human", "Mus_musculus": "Mouse"}
    species = data.species.map(names)
    projected = data.projection_liftover.isin(["hg19_to_hg38", "mm39_to_mm10"])
    upstream = data.upstream_native_liftover.eq("replayed_hg19_to_hg38")
    assert data.projection_liftover.isin(["none", "hg19_to_hg38", "mm39_to_mm10"]).all()
    assert data.upstream_native_liftover.isin(["none", "replayed_hg19_to_hg38"]).all()
    assert len(data) == 1321 and data.library_accession.is_unique
    assert not species.isna().any() and not (projected & upstream).any()
    assert data[LOSS[0]].notna().equals(projected)
    assert data[LOSS[1]].notna().equals(upstream)
    assert data.projected_nonzero_column_fraction.le(data.reference_structural_coverage).all()
    groups = {"All": pd.Series(True, index=data.index), "Direct": ~(projected | upstream),
              "At projection": projected, "Upstream": upstream}
    records = []
    for (sp, group), expected_n in EXPECTED.items():
        subset = data.loc[species.eq(sp) & groups[group]]
        assert len(subset) == expected_n
        for field in [key for key, _, _ in METRICS] + LOSS:
            vals = subset[field].dropna()
            if field not in LOSS:
                assert len(vals) == expected_n and np.isfinite(vals).all()
            if vals.empty:
                continue
            quantiles = vals.quantile([0, .25, .5, .75, 1]).to_list()
            records.append([sp, group, expected_n, field, len(vals), *quantiles])
    return pd.DataFrame(records, columns=[
        "species", "coordinate_history", "group_libraries", "metric", "libraries_measured",
        "min", "q25", "median", "q75", "max",
    ])


def plot(summary, data, destination):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.edgecolor": "#B8C8CB", "text.color": INK,
                         "axes.labelcolor": GRAY, "xtick.color": GRAY,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(4, 2, figsize=(210 / 25.4, 297 / 25.4))
    fig.subplots_adjust(left=.179, right=.951, bottom=.118, top=.844, hspace=.60, wspace=.28)
    fig.text(.045, .969, "Supplementary Figure S6", weight="bold", fontsize=15)
    fig.text(.045, .944, "ATAC projection with 40% reference overlap and per-target averaging",
             fontsize=11, color=GRAY)
    fig.text(.045, .912, "Human  ·  909 libraries on hg38 cPeaks", color=COLOR["Human"], weight="bold")
    fig.text(.485, .912, "Mouse  ·  412 libraries on mm10 ENCODE4 cCREs",
             color=COLOR["Mouse"], weight="bold")
    fig.text(.045, .890, "One measurement per library. Points show medians, thick lines show the interquartile range,")
    fig.text(.045, .875, "and thin lines span the minimum and maximum.")
    fields = METRICS + [("loss", "Peaks lost during liftOver", "Peaks entering that liftOver step (%)")]
    summary = summary.set_index(["species", "coordinate_history", "metric"])
    for i, (ax, (key, title, unit)) in enumerate(zip(axes.flat, fields)):
        ax.set_title(f"{chr(65 + i)}   {title}", x=0, loc="left", pad=6, fontweight="bold", fontsize=9.3)
        for ((sp, group), y) in zip(EXPECTED, Y):
            field = key
            if key == "loss":
                if group not in ["At projection", "Upstream"]:
                    continue
                field = LOSS[int(group == "Upstream")]
            row = summary.loc[(sp, group, field)]
            scale = 100 if "%" in unit else 1
            lo, q1, med, q3, hi = scale * row[["min", "q25", "median", "q75", "max"]].to_numpy(dtype=float)
            color = COLOR[sp]
            ax.plot([lo, hi], [y, y], lw=1.05, alpha=.55, color=color)
            ax.plot([q1, q3], [y, y], lw=3.5, color=color, solid_capstyle="butt")
            ax.scatter(med, y, s=24, color=color, edgecolor="white", linewidth=.45, zorder=3)
        ax.set_ylim(-.65, 7.35)
        ax.axhline(2.85, c="#D8E2E2", lw=.6)
        if key == "projected_to_native_signal_ratio":
            ax.axvline(1, ls="--", lw=.8, color=GRAY, zorder=0)
        ax.set_yticks(Y)
        if i % 2 == 0:
            labels = [f"{sp if group == 'All' else group} ({n:,})" for (sp, group), n in EXPECTED.items()]
            ax.set_yticklabels(labels, fontsize=7.4)
            for lab, (sp, group) in zip(ax.get_yticklabels(), EXPECTED):
                lab.set_color(COLOR[sp] if group == "All" else GRAY)
                if group == "All":
                    lab.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(unit, fontsize=7.4, labelpad=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis="x", length=2.5, pad=1.5, labelsize=7.1)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#E0E7E7", linewidth=.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        if "%" in unit or key == "projected_to_native_signal_ratio":
            ax.set_xlim(left=0)
        if key in ["reference_structural_coverage", "projected_nonzero_column_fraction"]:
            ax.set_xlim(0, 105 * data.reference_structural_coverage.max())
    fig.text(.045, .071, "Direct denotes projection in the target assembly without a recorded upstream liftOver.", fontsize=8)
    fig.text(.045, .054, "Panel H uses pre-conversion peak counts for the indicated step. Direct libraries have no such step.", fontsize=8)
    fig.text(.045, .037, "The projection-stage liftOver libraries came from one human study and two mouse studies.", fontsize=8)
    example = data.set_index("library_accession").loc["SCMORA-L001232"]
    fig.text(.045, .016, f"SCMORA-L001232 mapped {example.source_peak_mapped_fraction:.1%} of its native peaks, "
             f"which carried {example.source_count_mapped_fraction:.1%} of its native counts.", fontsize=8)
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(destination / f"{NAME}.{suffix}", dpi=300,
                    metadata={"Creator": "scMORA"} if suffix == "pdf" else None)
    plt.close(fig)


def main():
    data = pd.read_csv(TABLE, sep="\t")
    assert data.projection_rule.eq("ref40_mean_20261217").all()
    summary = summarize(data)
    supporting = FIGURE_DIR / "supporting_info"
    supporting.mkdir(parents=True, exist_ok=True)
    summary.to_csv(supporting / "S6_projection_QC_summary.tsv", sep="\t", index=False)
    output = FIGURE_DIR / "figures"
    plot(summary, data, output)
    export_dir = os.environ.get("SCMORA_FIGURE_OUTPUT_DIR")
    if export_dir:
        Path(export_dir).mkdir(parents=True, exist_ok=True)
        copyfile(output / f"{NAME}.pdf", Path(export_dir) / f"{NAME}.pdf")


if __name__ == "__main__":
    main()
