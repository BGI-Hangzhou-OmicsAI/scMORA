"""Verify the frozen glial result tables without loading source matrices.

This command checks the public numerical denominators used for the five-study
human/mouse discovery, the five-species extension, the eight-library extension
cohort and the two-rat-library Trpm3 summary. The original rat locus test uses
20,000 cell-label permutations. Re-running those permutations requires the raw
rat count matrices, so this lightweight check verifies the frozen output shape
and records the permutation setting without claiming a new matrix-level test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

N_PERM = 20_000


def verify(root: Path) -> dict:
    discovery = root / "source_tables" / "glial_discovery"
    extension = root / "source_tables" / "glial_extension"
    sensitivity = root / "source_tables" / "glial_sensitivity"
    support = root / "figures" / "main" / "fig4_assets" / "supporting_info"

    gene = pd.read_csv(discovery / "gene_preference_all_studies.tsv", sep="\t")
    if gene.human_symbol.nunique() != len(gene):
        raise AssertionError("discovery gene table has duplicated human symbols")
    joint_268 = int(gene.both_modalities_same_preference_all_studies.sum())
    if joint_268 != 268:
        raise AssertionError(f"expected 268 joint human/mouse genes, found {joint_268}")

    fixed = pd.read_csv(extension / "five_species_fixed_program_genes.tsv", sep="\t")
    strict_93 = int(fixed.strict_same_preference_all_five_species.sum())
    if strict_93 != 93:
        raise AssertionError(f"expected 93 strict five-species genes, found {strict_93}")
    required_species = ["Rat", "Cat", "Cow"]
    required_columns = [f"{sp}_{mod}_preferred_type" for sp in required_species for mod in ("rna", "atac")]
    missing = [c for c in required_columns if c not in fixed.columns]
    if missing:
        raise AssertionError(f"five-species table is missing comparable species columns {missing}")
    strict = fixed[fixed.strict_same_preference_all_five_species].copy()
    if strict[required_columns].isna().any().any():
        raise AssertionError("strict five-species genes contain missing species calls")

    cohort = pd.read_csv(extension / "cohort.tsv", sep="\t")
    if len(cohort) != 8:
        raise AssertionError(f"expected eight extension libraries, found {len(cohort)}")
    macaque = int(cohort.species.eq("Macaca_mulatta").sum())
    if macaque != 2:
        raise AssertionError(f"expected two fetal macaque libraries, found {macaque}")
    if not set(cohort.species) >= {"Rattus_norvegicus", "Felis_catus", "Bos_taurus", "Macaca_mulatta"}:
        raise AssertionError("extension cohort does not contain rat, cat, cow and macaque")

    profiles = pd.read_csv(support / "TRPM3_class_profiles.tsv", sep="\t")
    membership = pd.read_csv(support / "TRPM3_TSS_peak_membership.tsv", sep="\t")
    tests = pd.read_csv(support / "TRPM3_native_peak_tests.tsv", sep="\t")
    replication = pd.read_csv(support / "TRPM3_peak_replication.tsv", sep="\t")
    accessions = sorted(profiles.accession.unique())
    tss_sites = sorted(membership.site.unique())
    if len(accessions) != 2 or len(tss_sites) != 2:
        raise AssertionError("Trpm3 frozen tables do not contain two rat libraries and two TSS sites")
    if set(membership.accession) != set(accessions):
        raise AssertionError("Trpm3 TSS membership is missing one rat library")
    if set(tests.accession) != set(accessions) or not set(replication.accession).issubset(set(accessions)):
        raise AssertionError("Trpm3 test tables contain an unexpected rat library")
    if tests.cell_type.nunique() != 2 or profiles.cell_type.nunique() != 3:
        raise AssertionError("Trpm3 tables do not contain the expected glial classes")

    return {
        "human_mouse_joint_genes": joint_268,
        "strict_five_species_genes": strict_93,
        "strict_species_columns": required_species,
        "extension_libraries": len(cohort),
        "fetal_macaque_libraries": macaque,
        "trpm3_rat_libraries": accessions,
        "trpm3_tss_sites": tss_sites,
        "trpm3_native_test_rows": len(tests),
        "trpm3_replication_rows": len(replication),
        "permutation_replicates_declared_by_matrix_level_script": N_PERM,
        "permutation_replay": "requires raw rat RNA and ATAC matrices",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.release_root.resolve())
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
