"""Vector-first rebuild of scMORA Figure 3.

The page keeps high-resolution crops only for the scientific plots. Portal chrome,
labels, tables, legends, compare bubbles and download cards are drawn as vectors.
"""
import os
from pathlib import Path
from math import sqrt
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "portal_screenshots" / "clean"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FONT_MAP = {"R": "Helvetica", "B": "Helvetica-Bold", "I": "Helvetica-Oblique"}
font_dir = Path(os.environ.get("SCMORA_FONT_DIR", ""))
font_files = {"R": font_dir / "arial.ttf", "B": font_dir / "arialbd.ttf", "I": font_dir / "ariali.ttf"}
if all(path.is_file() for path in font_files.values()):
    for key, path in font_files.items():
        pdfmetrics.registerFont(TTFont(key, str(path)))
    FONT_MAP = {key: key for key in font_files}

W, H = A4
INK = "#172E3B"
MUTED = "#466271"
LINE = "#C8D7DB"
TEAL = "#067E76"
BLUE = "#285581"
PALE = "#EFF5F6"
PALE_BLUE = "#F2F6FA"
PURPLE = "#8A4A9B"
NEGATIVE = "#A44E79"
UMAP_COLORS = ["#D68540", "#BE536D", "#407AA4", "#858E51", "#358E7E", "#61A5BA"]


def image_crop(name, crop):
    path = next(SHOTS.glob(f"{name}*.png"))
    with Image.open(path) as im:
        return im.crop(crop).convert("RGB")


def main():
    c = Canvas(str(OUT / "scMORA_Figure3_portal.pdf"), pagesize=A4)
    c.setTitle("scMORA | Figure 3. Web portal and data access")
    c.setAuthor("scMORA")

    def txt(x, y, value, size=8.3, font="R", color=INK, align="l"):
        c.setFont(FONT_MAP.get(font, font), size)
        c.setFillColor(HexColor(color))
        draw = {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[align]
        draw(x, H - y, str(value))

    def rule(x, y, x2, y2=None, color=LINE, width=.55):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, H - y, x2, H - (y if y2 is None else y2))

    def fill_rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def outline_rect(x, y, w, h, color=LINE, width=.55):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.rect(x, H - y - h, w, h, stroke=1, fill=0)

    def plot(name, crop, x, y, w, h):
        img = image_crop(name, crop)
        ratio = min(w / img.width, h / img.height)
        iw, ih = img.width * ratio, img.height * ratio
        c.drawImage(ImageReader(img), x + (w - iw) / 2, H - y - (h + ih) / 2, iw, ih, preserveAspectRatio=True, mask="auto")

    def heading(y, letter, title, subtitle=None):
        txt(17, y, letter, 15, "B")
        txt(37, y + 1, title, 10.8, "B")
        if subtitle:
            txt(577, y + 2, subtitle, 8.2, "R", MUTED, "r")
        rule(18, y + 8, 577, color="#80A8A7", width=.7)

    def colorbar(x, y, w, h, start="#E9F5F3", end=TEAL, n=40):
        import colorsys
        a = HexColor(start); b = HexColor(end)
        ar, ag, ab = a.red, a.green, a.blue
        br, bg, bb = b.red, b.green, b.blue
        for i in range(n):
            t = i / (n - 1)
            c.setFillColorRGB(ar + (br-ar)*t, ag + (bg-ag)*t, ab + (bb-ab)*t)
            c.rect(x + i * w/n, H-y-h, w/n + .3, h, stroke=0, fill=1)

    def bubble(x, y, radius, color):
        c.setFillColor(HexColor(color))
        c.circle(x, H-y, radius, stroke=0, fill=1)
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(.45)
        c.circle(x, H-y, radius, stroke=1, fill=0)

    # A. linked embeddings
    heading(19, "A", "Linked embeddings and cell-class composition", "Mouse atria  /  SCMORA-L001399  /  8,966 paired cells")
    for j, (left, name) in enumerate(zip([40, 352, 664], ["RNA", "ATAC", "Joint WNN"])):
        center = 74 + j * 116
        txt(center, 43, name, 8.8, "B", INK, "c")
        # The portal labels are redrawn above as vectors. Crop below them so
        # no residual browser text remains inside the UMAP panels.
        plot("03_home_umap_preview", (left, 182, left+309, 457), center-56, 51, 112, 111)
        if j < 2:
            rule(center+58, 51, center+58, 157)
    rule(367, 38, 367, 182)
    fill_rect(378, 36, 199, 16, PALE)
    for x, label, align in [(385, "Cell type", "l"), (516, "Cells", "r"), (570, "Share", "r")]:
        txt(x, 47, label, 8.1, "B", INK, align)
    labels = ["Mesenchymal", "Muscle", "Endothelial", "Myeloid", "B cell", "T cell"]
    counts = [2602, 2255, 1742, 1545, 430, 392]
    for j, (label, color, n) in enumerate(zip(labels, UMAP_COLORS, counts)):
        y = 65 + j * 14.5
        fill_rect(385, y-6.4, 6.4, 6.4, color)
        txt(397, y, label, 8.0)
        txt(516, y, f"{n:,}", 8.0, align="r")
        txt(570, y, f"{100*n/8966:.1f}%", 8.0, align="r")
        rule(378, y+4, 577)
    txt(379, 159, "Mesenchymal cells", 8.4, "B")
    txt(577, 159, "Median per cell", 8.0, "R", MUTED, "r")
    txt(379, 176, "RNA genes", 8.0, color=MUTED)
    txt(428, 176, "868.5", 8.9, "B", TEAL)
    txt(472, 176, "ATAC peaks", 8.0, color=MUTED)
    txt(576, 176, "4,315", 8.9, "B", TEAL, "r")

    # B. expression, marker table and legends
    heading(204, "B", "Pomc expression in the mouse pituitary", "SCMORA-L001214  /  16,270 paired cells")
    txt(19, 228, "Joint WNN", 8.8, "B")
    plot("06_analysis_gene_expr", (238, 237, 630, 589), 22, 232, 170, 150)
    colorbar(32, 389, 96, 6)
    txt(28, 394.5, "0", 7.8, align="r")
    txt(132, 394.5, "8.4", 7.8, align="l")
    txt(20, 410, "Pomc RNA (log1p CP10k)", 8.2, color=MUTED)
    rule(201, 223, 201, 404)
    txt(216, 228, "Expression by cell type", 8.8, "B")
    txt(577, 228, "Vertical lines indicate medians", 8.0, color=MUTED, align="r")
    plot("07_analysis_gene_dist", (171, 136, 472, 249), 305, 234, 186, 70)
    plot("07_analysis_gene_dist", (790, 155, 821, 263), 528, 234, 20, 70)
    for j, label in enumerate(["Endocrine", "Neuron", "Myeloid", "Mesenchymal"]):
        txt(216, 247+j*16.2, label, 8.0)
    for j, label in enumerate(["0", "2.1", "4.2", "6.3", "8.4"]):
        txt(306+j*48, 312, label, 7.7, color=MUTED, align="c")
    txt(539, 312, "Mean RNA", 7.7, color=MUTED, align="c")
    # dot-size legend required for the portal glyphs
    txt(451, 320, "% cells detected", 7.6, "B", MUTED)
    for x, r, lab in [(458, 2.7, "25%"), (490, 4.1, "50%"), (530, 5.7, "100%")]:
        bubble(x, 330, r, "#2E9E98")
        txt(x, 342, lab, 7.0, color=MUTED, align="c")

    txt(216, 348, "Source-cluster markers and queried feature", 8.4, "B")
    txt(577, 348, "Cluster 4: Endocrine", 7.7, color=MUTED, align="r")
    fill_rect(215, 354, 362, 12, PALE)
    cols = [220, 298, 370, 438, 500, 574]
    for x, v in zip(cols, ["Gene", "Cluster", "Mean log1p", "Detected", "Approx. log2FC", "q-value"]):
        txt(x, 363, v, 7.1, "B", INK, "l" if x == 220 else "r")
    marker_rows = [
        ["Reln", "0", "2.771", "97.3%", "2.717", "0.00e+0"],
        ["Nrg1", "1", "3.641", "95.9%", "0.618", "2.48e-71"],
        ["Car10", "2", "1.856", "81.6%", "3.053", "0.00e+0"],
        ["Lsamp", "3", "2.606", "84.0%", "0.967", "2.07e-58"],
        ["Pomc (query)", "4", "4.264", "97.0%", "0.727", "1.26e-30"],
    ]
    for j, row in enumerate(marker_rows):
        y = 370 + j * 8.7
        if j == 4:
            fill_rect(215, y-7.2, 362, 9.2, "#E5F4F1")
        for x, v in zip(cols, row):
            txt(x, y, v, 6.8, "I" if x == 220 else "R", TEAL if x == 220 and j == 4 else (BLUE if x == 220 else INK), "l" if x == 220 else "r")
        rule(215, y+2.8, 577)

    # C. locus and paired scatter
    heading(423, "C", "Pomc accessibility and peak-to-gene links", "mm10 ENCODE4 cCREs")
    txt(18, 444, "Chromosome 12", 8.8, "B")
    txt(354, 444, "Accessibility scale  0–58.4 CPM", 7.8, color=MUTED, align="r")
    txt(376, 444, "Same-cell RNA and ATAC", 8.8, "B")
    txt(577, 444, "EM10E1328349", 8.0, "B", TEAL, "r")
    rule(365, 438, 365, 610)
    plot("09_analysis_locus_tracks", (180, 166, 960, 441), 18, 455, 335, 132)
    # Add vector labels and link sign legend over the plot margin.
    txt(20, 594, "+ρ", 7.9, "B", TEAL)
    txt(46, 594, "positive link", 7.6, color=MUTED)
    rule(111, 591, 129, color=TEAL, width=1.3)
    txt(143, 594, "−ρ", 7.9, "B", NEGATIVE)
    txt(169, 594, "negative link", 7.6, color=MUTED)
    rule(241, 591, 259, color=NEGATIVE, width=1.3)
    txt(18, 610, "3 mapped cCREs", 7.8, "B", TEAL)
    txt(103, 610, "3 tested links across 16,270 cells", 7.6, color=MUTED)
    plot("10_analysis_paired_scatter", (78, 268, 479, 468), 374, 455, 202, 132)
    # Compact vector axis labels make the paired scatter interpretable after
    # the high-resolution crop is placed on the page.
    txt(475, 586, "EM10E1328349 ATAC", 7.1, "R", MUTED, "c")
    c.saveState()
    c.setFillColor(HexColor(MUTED))
    c.setFont("R", 7.1)
    c.translate(368, H - 521)
    c.rotate(90)
    c.drawCentredString(0, 0, "Pomc RNA")
    c.restoreState()
    txt(376, 603, "Spearman ρ = 0.170", 8.2, "B", TEAL)
    txt(577, 603, "Pearson r = 0.207", 8.0, "R", INK, "r")
    txt(376, 618, "3,254 cells plotted", 7.7, color=MUTED)
    txt(577, 618, "16,270 tested", 7.7, color=MUTED, align="r")

    # D. fully vector compare and download cards
    heading(628, "D", "Cross-library comparison and release downloads", "Pomc  /  pituitary and atria")
    txt(18, 650, "Pomc across libraries", 8.8, "B")
    txt(286, 650, "Mean log1p CP10k", 7.8, color=MUTED, align="r")
    txt(18, 664, "Cell type", 7.5, "B", MUTED)
    txt(166, 664, "Pituitary", 7.5, "B", MUTED, "c")
    txt(248, 664, "Atria", 7.5, "B", MUTED, "c")
    # static values returned by the portal Compare endpoint for Pomc
    compare_rows = [
        ("Endocrine", 3.6340, .9798, None, None),
        ("Neuron", 6.7321, 1.0000, None, None),
        ("Myeloid", 3.9832, .9954, .0024, .0013),
        ("Mesenchymal", 3.7335, 1.0000, .0017, .0012),
        ("Muscle", None, None, .0025, .0053),
        ("Endothelial", None, None, .0021, .0017),
        ("B cell", None, None, 0.0, 0.0),
        ("T cell", None, None, 0.0, 0.0),
    ]
    max_value = 6.8
    for j, row in enumerate(compare_rows):
        y = 679 + j * 14.0
        label, pmean, pdet, amean, adet = row
        txt(18, y+3, label, 7.6)
        rule(84, y, 286, color="#DFEAEC", width=.4)
        for x, mean, det in [(166, pmean, pdet), (248, amean, adet)]:
            if mean is None:
                continue
            # area represents detected-cell percentage, color represents mean log1p CP10k
            radius = 2.2 + 6.0 * sqrt(max(0.0, min(1.0, det)))
            t = max(0.0, min(1.0, mean / max_value))
            # light teal to dark teal
            light = (0.77, 0.92, 0.90); dark = (0.02, 0.49, 0.46)
            rgb = tuple(light[k] + (dark[k]-light[k]) * t for k in range(3))
            bubble(x, y+3, radius, "#%02X%02X%02X" % tuple(round(v*255) for v in rgb))
    txt(18, 806, "Area = % cells detected", 7.5, color=MUTED)
    for x, r, lab in [(184, 3.2, "25%"), (219, 4.5, "50%"), (264, 6.0, "100%")]:
        bubble(x, 802, r, "#2E9E98")
        txt(x, 817, lab, 6.9, color=MUTED, align="c")
    colorbar(180, 821, 72, 5)
    txt(18, 828, "Color = mean log1p CP10k", 7.5, color=MUTED)
    txt(176, 825.5, "0", 6.9, color=MUTED, align="r")
    txt(256, 825.5, "6.8", 6.9, color=MUTED, align="l")

    rule(301, 645, 301, 828)
    txt(316, 650, "Download scMORA data", 8.8, "B")
    txt(577, 650, "1,520 libraries", 8.0, color=MUTED, align="r")
    # cards
    for x, col, bg, source, suffix, title, body in [
        (316, "#096858", "#F0F8F6", "Sparse NPZ", "Hugging Face", "Paired matrices and indexes", ["RNA and ATAC matrices", "Human and mouse projections", "Cell and feature Parquet files"]),
        (449, "#193B5B", "#F2F6FA", "Portal H5MU", "Direct", "Paired multiomics objects", ["RNA and ATAC profiles", "Cell labels and embeddings", "Retained-cell flag"]),
    ]:
        fill_rect(x, 659, 128, 94, bg)
        rule(x, 659, x+128, color=col, width=1.5)
        txt(x+7, 673, source, 7.7, "B", col)
        txt(x+121, 673, suffix, 7.3, "B", col, "r")
        txt(x+7, 688, title, 8.0, "B")
        for i, v in enumerate(body):
            txt(x+7, 701+i*11, v, 7.3)
        fill_rect(x+7, 730, 114, 16, col)
        txt(x+64, 741, "Download", 7.5, "B", "#FFFFFF", "c")
    txt(316, 767, "Human and mouse ATAC projections in NPZ files", 8.3, "B", TEAL)
    txt(316, 779, "Each source peak must overlap ≥40% of the reference interval length.", 7.7)
    txt(316, 790, "Per-target arithmetic mean across mapped source peaks, including zeros.", 7.7)
    txt(316, 802, "Mouse projected/native signal ratio", 7.5, "B")
    txt(577, 802, "Median 1.956    Maximum 11.902", 7.5, "B", TEAL, "r")
    rule(316, 808, 577)
    txt(316, 818, "Human  /  hg38 cPeaks  ·  909 libraries  ·  1,657,194 columns", 7.25, "B", MUTED)
    txt(316, 829, "Mouse  /  mm10 ENCODE4 cCREs  ·  412 libraries  ·  926,843 columns", 7.25, "B", MUTED)

    c.showPage()
    c.save()


if __name__ == "__main__":
    main()
