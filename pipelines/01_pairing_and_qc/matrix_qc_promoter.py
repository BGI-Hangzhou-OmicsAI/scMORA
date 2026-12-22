"""Mask native ATAC peaks intersecting a RefSeq TSS +/-2 kb on the reviewed build.

The entire count axis remains the denominator, including peaks on unannotated
contigs. These fractions summarize deposited peak counts, not raw fragments.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


# Pinned to Fig. 2D's existing reference_sha256.txt. Include all chromosomes
# and transcripts in each table, since this analysis is not marker-specific.
REFERENCES = {
    "hg19": ("hg19.refGene.txt.gz", "28e7fe22cf1923a6887c7b60e6004c75987f810b8374d4d396021a34ac0410d1"),
    "hg38": ("hg38.refGene.txt.gz", "58fbc18d60bcda5fd4635e71b99dffde09d6eb67995c7f9ded3af194eb789756"),
    "mm10": ("mm10.refGene.txt.gz", "fab8ea8282ea60cf6d9bd17ac3ef2c91bbf3abd47c3ca7c0054b3196a7276fa1"),
    "mm39": ("mm39.refGene.txt.gz", "7a8fd4392045198e85ef96f00da6427a6b9fa23b61bc6aa52cde1b3c09d61aed"),
    "rn7": ("rn7_ncbiRefSeq.txt.gz", "d2a97b3c900fcb55483b8bcc8f4befd120d3fda6fef39de69a9078852673307c"),
    "rheMac10": ("rheMac10_ncbiRefSeq.txt.gz", "568602de1fc0046304c13f3022bb55e405ba7f23c28690e193242fa9b2313d8e"),
    "felCat9": ("felCat9_ncbiRefSeq.txt.gz", "b9108c347e511b4defa43571f7b1b114464f2fc9e0595683b150dedbff61532d"),
    "bosTau9": ("bosTau9_ncbiRefSeq.txt.gz", "5087d3f08ff6a8293327a94e26ad34ea16a5b6d2e3ed6961e179826fb86b9dea"),
}
BUILDS = {
    ("Homo_sapiens", "GRCh37"): "hg19",
    ("Homo_sapiens", "GRCh38"): "hg38",
    ("Mus_musculus", "GRCm38"): "mm10",
    ("Mus_musculus", "GRCm39"): "mm39",
    ("Macaca_mulatta", "Mmul_10/rheMac10"): "rheMac10",
    ("Rattus_norvegicus", "mRatBN7"): "rn7",
}
# These four library-specific builds were reviewed in the Result 4 extension.
REVIEWED_LIBRARIES = {
    ("Bos_taurus", "DATASET_6884415e41240629090d"): "bosTau9",
    ("Felis_catus", "DATASET_cb9222378f8fbbffbcc4"): "felCat9",
    ("Felis_catus", "DATASET_deb5548fa13dedb47286"): "felCat9",
    ("Felis_catus", "DATASET_f5919a42a8627e126225"): "felCat9",
}


def chromosome_names(series):
    return series.astype(str).str.removeprefix("chr").replace({"MT": "M"})


@lru_cache(maxsize=8)
def _reference(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Promoter reference checksum mismatch: {path}")
    genes = pd.read_csv(path, sep="\t", header=None, usecols=[2, 3, 4, 5],
                        dtype={2: str}, keep_default_na=False)
    if not (genes[3].isin(["+", "-"]) & (genes[4] >= 0) & (genes[5] > genes[4])).all():
        raise ValueError(f"Invalid RefSeq transcript intervals: {path}")
    genes["tss"] = np.where(genes[3] == "+", genes[4], genes[5] - 1)
    return {chrom: np.unique(group.tss.to_numpy())
            for chrom, group in genes.groupby(chromosome_names(genes[2]), sort=False)}


def _overlap(chrom, starts, ends, reference):
    assigned = np.zeros(len(starts), dtype=bool)
    n_annotated = 0
    for name, indices in chrom.groupby(chrom, sort=False).indices.items():
        tss = reference.get(name)
        if tss is None:
            continue
        n_annotated += len(indices)
        # [start,end) overlaps [tss-2000,tss+2001) exactly when this
        # half-open range contains at least one TSS. Multiple hits count once.
        lower = np.searchsorted(tss, starts[indices] - 2000)
        upper = np.searchsorted(tss, ends[indices] + 2000)
        assigned[indices] = upper > lower
    return assigned, n_annotated


def promoter_mask(var, record, resource_root, ref_dir):
    """Return a Boolean mask aligned to the native feature rows and audit fields.

    resource_root is the canonical 07_resource/v1 release. ref_dir may contain
    the pinned reference files directly; defaults also search the source archive.
    A known build whose reference file is missing or corrupt is a run error.
    """
    species = record["species"]
    build = REVIEWED_LIBRARIES.get((species, record["dataset_id"]))
    if build is None:
        build = BUILDS.get((species, record["atac_assembly_label_reviewed"]))
    details = dict(promoter_status="no_matching_frozen_reference", promoter_build=build,
                   promoter_reference=None, promoter_reference_sha256=None,
                   n_atac_peaks=len(var), n_peaks_on_annotated_contigs=None,
                   n_promoter_peaks=None)
    if build is None:
        return None, details
    convention = record["atac_coordinate_convention_verified"]
    if (record["reference_label_conflict"] or not record["reuse_coordinates_verified"]
            or convention not in ("0_based_half_open", "1_based_closed")):
        details["promoter_status"] = "unresolved_coordinate_evidence"
        return None, details
    filename, digest = REFERENCES[build]
    data_root = Path(resource_root).parents[1]
    reference_dirs = (Path(ref_dir), data_root / "references")
    path = next((d / filename for d in reference_dirs if (d / filename).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing pinned reference {filename}")
    reference = _reference(path, digest)
    details.update(promoter_reference=filename, promoter_reference_sha256=digest)

    # Match the release peak_intervals API: prefer the archived author ranges
    # when present, otherwise parse the coordinate-bearing native feature IDs.
    key = "feature_id" if "feature_id" in var else "original_feature_id"
    ids = var[key].astype(str)
    author_path = record.get("author_range_table")
    if pd.notna(author_path) and author_path:
        source = Path(resource_root) / author_path
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["author_range_table_sha256"]:
            raise ValueError("Author range table checksum mismatch")
        ranges = pd.read_csv(source, sep="\t", keep_default_na=False)
        if not np.array_equal(ranges.feature_id.astype(str).to_numpy(), ids.to_numpy()):
            raise ValueError("Author ranges and ATAC feature axis disagree")
        chrom, starts, ends = ranges.source_range_seqname, ranges.source_range_start, ranges.source_range_end
    else:
        parsed = ids.str.extract(r"^(.+?)(?::|_)(\d+)[-_](\d+)$")
        if parsed.isna().any().any():
            raise ValueError(f"Invalid native peak coordinates in {record['dataset_id']}")
        chrom, starts, ends = parsed[0], parsed[1], parsed[2]
    starts = starts.to_numpy(dtype=np.int64) - int(convention == "1_based_closed")
    ends = ends.to_numpy(dtype=np.int64)
    if np.any((starts < 0) | (ends <= starts)):
        raise ValueError("Invalid genomic interval after coordinate conversion")
    mask, n_annotated = _overlap(chromosome_names(chrom), starts, ends, reference)
    details["n_peaks_on_annotated_contigs"] = n_annotated
    if not n_annotated:
        details["promoter_status"] = "no_matching_annotated_contig"
        return None, details
    details.update(promoter_status="available", n_promoter_peaks=int(mask.sum()))
    return mask, details
