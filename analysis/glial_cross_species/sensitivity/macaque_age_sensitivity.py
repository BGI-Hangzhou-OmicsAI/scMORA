import os
"""Replay the frozen glial quantifier using the pre-hierarchy cell tables.

On the data host run with --work <fresh temporary directory>. The study files
are read-only inputs. The generated published tables are under work/results.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(os.environ.get('SCMORA_DATA_ROOT', '.')).resolve()
RELEASE = Path(os.environ.get('SCMORA_RESOURCE_ROOT', str(DATA / '07_resource' / 'v1'))).resolve()
REPORT = Path(os.environ.get('SCMORA_REPORT_ROOT', '.')).resolve()
CASE = Path(os.environ.get('SCMORA_GLIAL_CASE_ROOT', str(REPORT))).resolve()
OLD = Path(os.environ.get('SCMORA_LEGACY_RESOURCE_ROOT', str(RELEASE))).resolve()
TYPES = ["Astrocyte", "OPC"]
OPC = "Oligodendrocyte precursor cell"


def read(path):
    return pd.read_csv(path, sep="\t")


def preferences(profile, program):
    subset = profile[profile.human_symbol.isin(program.index)]
    df = program.to_frame("target")
    eligible = pd.Series(True, index=df.index)
    for mod, threshold in [("rna", 0.05), ("atac", 0.01)]:
        x = subset.pivot(index="human_symbol", columns="cell_type", values=mod + "_mean_log1p").reindex(index=df.index, columns=TYPES)
        det = subset.pivot(index="human_symbol", columns="cell_type", values=mod + "_detected_fraction").reindex(index=df.index, columns=TYPES)
        eligible &= x.notna().all(axis=1) & det.max(axis=1).ge(threshold)
        top = x.max(axis=1)
        target = x.Astrocyte.where(df.target.eq("Astrocyte"), x.OPC)
        other = x.OPC.where(df.target.eq("Astrocyte"), x.Astrocyte)
        df[mod + "_signed_margin"] = (target - other) / top.clip(lower=1e-12)
    df["assessable"] = eligible
    df["joint_direction"] = (df.rna_signed_margin.gt(0) & df.atac_signed_margin.gt(0)).astype("boolean").where(eligible)
    df["joint_strict"] = (df.rna_signed_margin.ge(0.15) & df.atac_signed_margin.ge(0.10)).astype("boolean").where(eligible)
    return df


def run(work, workers):
    (work / "results").mkdir()
    (work / "discovery").symlink_to(CASE / "discovery")
    (work / "references").symlink_to(CASE / "references")
    script = work / "analysis/scripts/brain_extension_quantify_v1.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(CASE / "analysis/scripts" / script.name, script)
    spec = importlib.util.spec_from_file_location("quant", script)
    quant = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quant)
    source = pd.read_parquet(RELEASE / "catalog/datasets.parquet").query('study_id == "GSE235493"')
    inventory = read(CASE / "brain_library_extension_inventory.tsv").set_index("dataset_id")
    endpoints = set(read(CASE / "analysis/selected_new_libraries.tsv").query('species == "Macaca_mulatta"').dataset_id)
    summary = []
    records = []
    for rec in source.to_dict("records"):
        did = rec["dataset_id"]
        original = OLD / rec["cell_table"]
        cells = pd.read_parquet(original)
        counts = cells.loc[cells.label_eligible, "display_cell_type"].value_counts()
        a, o = int(counts.get("Astrocyte", 0)), int(counts.get(OPC, 0))
        assert a == inventory.at[did, "Astrocyte"] and o == inventory.at[did, OPC]
        role = "original endpoint" if did in endpoints else "additional eligible"
        if min(a, o) < 50:
            role = "ineligible"
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        if did in endpoints:
            assert digest == json.loads((CASE / "analysis/logs" / (did + ".json")).read_text())["cell_table_sha256"]
        summary.append(dict(dataset_id=did, library=rec["library_id"], pcd=int(rec["library_id"].split("pcd")[1].split("_")[0]),
                            role=role, astrocytes=a, opc=o, label_table_sha256=digest))
        if role != "ineligible":
            records.append(dict(rec, cell_table=str(original)))
    assert len(summary) == 10 and len(records) == 8 and len(endpoints) == 2
    table = pd.DataFrame(summary).sort_values(["pcd", "library"])
    table.to_csv(work / "results/macaque_inventory.tsv", sep="\t", index=False)
    # The archived process reads the native H5MU layers, checks IDs and totals
    # against the frozen cell table, and normalizes before averaging classes.
    import sys
    sys.modules["quant"] = quant
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(quant.run_one, records))
    fixed = read(CASE / "discovery/tables/gene_preference_all_studies.tsv")
    program = fixed[fixed.both_modalities_same_preference_all_studies].set_index("human_symbol").GSE193688_rna_preferred_type
    results = []
    for rec in records:
        did = rec["dataset_id"]
        name = did + ".parquet"
        profile = pd.read_parquet(work / "analysis/profiles" / name)
        if did in endpoints:
            old = pd.read_parquet(CASE / "analysis/profiles" / name)
            pd.testing.assert_frame_equal(profile, old, check_dtype=False, rtol=1e-11, atol=1e-13)
        score = preferences(profile, program[program.isin(TYPES)]).reset_index()
        score["dataset_id"] = did
        results.append(score)
    scores = pd.concat(results)
    common = set(scores.groupby("human_symbol").assessable.all().loc[lambda v: v].index)
    scores["assessable_in_all_eight"] = scores.human_symbol.isin(common)
    scores.to_csv(work / "results/macaque_gene_preferences.tsv", sep="\t", index=False)
    old_transfer = read(CASE / "analysis/tables/fixed_program_transfer.tsv")
    rows = []
    for (did, target), group in scores.groupby(["dataset_id", "target"]):
        for scope, flag in [("library", "assessable"), ("all_eight", "assessable_in_all_eight")]:
            data = group[group[flag]]
            hits, strict = int(data.joint_direction.sum()), int(data.joint_strict.sum())
            if did in endpoints and scope == "library":
                archived = old_transfer[(old_transfer.dataset_id == did) & (old_transfer.cell_type == target)].iloc[0]
                assert (len(data), hits, strict) == (archived.assessable_program, archived.joint_matches, archived.strict_joint_matches)
            rows.append(dict(dataset_id=did, target=target, denominator=scope, genes=len(data),
                             joint_direction=hits, fraction=hits/len(data), joint_strict=strict, strict_fraction=strict/len(data)))
    table.merge(pd.DataFrame(rows), on="dataset_id", validate="one_to_many").to_csv(work / "results/macaque_retention.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.work.resolve(), args.workers)
