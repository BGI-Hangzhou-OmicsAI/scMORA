"""Identify mitochondrial-genome features on a released, native RNA feature axis.

Return None if no mitochondrial feature can be identified. This status does
not establish that the submitter removed mitochondrial genes. Counts from the
full native RNA feature axis belong in the denominator.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


REFERENCE = "matrix_qc_mito_reference.tsv"
MITO_CONTIGS = {"M", "MT", "CHRM", "CHRMT", "MITOCHONDRION_GENOME",
                "MITOCHONDRION", "MITOCHONDRIAL_GENOME", "MITOCHONDRIA"}
VERTEBRATES = {
    "Homo_sapiens", "Mus_musculus", "Rattus_norvegicus", "Danio_rerio",
    "Macaca_mulatta", "Macaca_fascicularis", "Bos_taurus", "Felis_catus",
    "Gallus_gallus", "Oryctolagus_cuniculus", "Anolis_carolinensis",
    "Equus_caballus", "Canis_lupus_familiaris", "Cricetulus_griseus",
    "Taeniopygia_guttata", "Lonchura_striata", "Ambystoma_mexicanum",
    "Pleurodeles_waltl",
}
ID_COLUMNS = ("feature_index", "feature_id", "original_feature_id", "gene_ids", "gene_id", "gene_name",
              "feature_name", "gene_symbol", "gene_symbols", "symbol", "gene_short_name")


@lru_cache(maxsize=8)
def load_reference(ref_dir, filename=REFERENCE):
    locations = (Path(ref_dir) / filename, Path(__file__).parent / filename,
                 Path(__file__).resolve().parents[1] / "tables" / filename)
    path = next((p for p in locations if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(filename)
    return pd.read_table(path, dtype=str, keep_default_na=False)


def _strings(values):
    return pd.Series(np.asarray(values)).fillna("").astype(str).str.strip()


def mito_mask(var, record, ref_dir):
    """Return (native-column Boolean selection or None, per-library evidence)."""
    species = str(record["species"]).strip().replace(" ", "_")
    reference = load_reference(str(ref_dir))
    rows = reference.loc[reference.species.eq(species)]
    aliases = load_reference(str(ref_dir), "matrix_qc_mito_aliases.tsv")
    aliases = aliases.loc[aliases.species.eq(species)]
    accession_names = set(aliases.loc[aliases.kind.eq("contig"), "alias"])
    ids = set(rows.gene_id.str.upper())
    # Restrict symbol-only evidence to explicit mitochondrial namespaces. Bare
    # plant symbols (e.g. rrn genes) may also occur on the plastid genome.
    names = set(rows.gene_symbol.str.upper())
    names = {s for s in names if s.startswith(("MT-", "MT:", "ATMG"))}
    # For bare symbols, the companion table checks the species' official
    # NCBI Gene records or verifies exclusive mitochondrial placement across
    # the entire annotated rice genome, including the plastid.
    names.update(aliases.loc[aliases.kind.eq("symbol"), "alias"])
    if species in VERTEBRATES:
        human = reference.loc[reference.species.eq("Homo_sapiens"), "gene_symbol"]
        names.update(s for s in human.str.upper() if s.startswith("MT-"))
        # Some references use the COX / CYTB form of the protein symbol.
        names.update(("MT-COX1", "MT-COX2", "MT-COX3", "MT-CYTB"))

    lengths = len(var)
    chrom_match = np.zeros(lengths, dtype=bool)
    non_mito_locus = np.zeros(lengths, dtype=bool)
    id_match = np.zeros(lengths, dtype=bool)
    symbol_match = np.zeros(lengths, dtype=bool)
    for key in ("chromosome", "chrom", "seqname", "seqnames", "seq_region_name",
                "interval", "author_feature_column_4"):
        if key not in var:
            continue
        contig = _strings(var[key]).str.upper()
        if key == "author_feature_column_4":
            if not {"author_feature_column_5", "author_feature_column_6"} <= set(var):
                continue
            start = pd.to_numeric(_strings(var["author_feature_column_5"]), errors="coerce")
            end = pd.to_numeric(_strings(var["author_feature_column_6"]), errors="coerce")
            contig = contig.where(start.ge(0) & end.ge(start), "")
        if key == "interval":
            contig = contig.str.extract(r"^([^:]+):\d+(?:-|\.\.)\d+$", expand=False).fillna("")
        present = ~contig.isin(("", ".", "NA", "N/A", "NAN", "NONE", "UNKNOWN", "-", "NULL"))
        accession = contig.str.extract(r"^(?:CHR(?:MT|M)?_?)?(NC_\d+)(?:\.\d+)?$", expand=False)
        hit = contig.isin(MITO_CONTIGS) | accession.isin(accession_names)
        chrom_match |= hit.to_numpy()
        non_mito_locus |= (present & ~hit).to_numpy()

    axes = [var.index] + [var[k] for k in ID_COLUMNS if k in var]
    for values in axes:
        tokens = _strings(values).str.upper()
        # Strip stable-ID version numbers only, preserving FlyBase/AGI names
        # and biologically meaningful periods in other identifiers.
        if ids:
            stable = tokens.str.replace(r"^(ENS[A-Z]*G\d+)\.\d+$", r"\1", regex=True)
            id_match |= stable.isin(ids).to_numpy()
        symbol_match |= tokens.isin(names).to_numpy()

    conflict = non_mito_locus & (chrom_match | id_match | symbol_match)
    mask = (chrom_match | id_match | symbol_match) & ~non_mito_locus
    evidence = [(label, int(np.count_nonzero(h & mask))) for label, h in (
        ("mitochondrial_contig", chrom_match), ("mitochondrial_reference_id", id_match),
        ("mitochondrial_symbol", symbol_match))]
    if mask.any():
        status = "measurable"
    elif (chrom_match | non_mito_locus).all() and lengths:
        status = "no_mito_features_on_annotated_axis"
    elif ids or names:
        status = "no_recognized_mito_features"
    else:
        status = "insufficient_feature_annotation"
    return (mask if mask.any() else None), {
        "mito_status": status, "n_mito_features": int(mask.sum()),
        "mito_evidence": "|".join(label for label, n in evidence if n),
        "mito_reference_assembly": "|".join(sorted(set(rows.assembly))),
        "n_mito_reference_id_matches": evidence[1][1],
        "n_mito_coordinate_conflicts": int(conflict.sum()),
    }
