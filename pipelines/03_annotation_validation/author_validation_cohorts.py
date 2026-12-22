"""Author vocabulary and barcode/sample keys fixed before scoring scMORA calls."""
from pathlib import Path
import pandas as pd

FILES = {
    "GSE268807": ("GSE268807_author_obs.tsv.gz", "author_cell_type"),
    "GSE270788": ("GSE270788_metadata.csv.gz", "cell.type.l1"),
    "GSE319044": ("GSE319044_snRNA_cluster_labels.csv.gz", "CellType"),
    "GSE290616": ("GSE290616_metadata.tsv.gz", "celltype_label"),
    "GSE317321": ("GSE317321_SLX22004_5_cell_type_annotations.tsv.gz", "annotation"),
    "GSE268494": ("GSE268494_PKDaggr_GEO_metadata.csv.gz", "celltype"),
    "GSE287551": ("GSE287551_metadata.tsv.gz", "CellID"),
}
RULES = {
    "GSE268807": {
        "Neuron": ["EN L2/3", "EN L5", "EN L6", "EN L5/6", "Sst", "Pvalb", "Vip", "Sncg/Lamp5", "Lamp5"],
        "Glial cell": ["Oligo", "Astro", "OPC", "OPC Diff."], "Myeloid cell": ["Microglia"],
        "Endothelial cell": ["Endo"], "Mesenchymal cell": ["VLMC"], "Unmappable": ["Unclassified"],
    },
    "GSE270788": {
        "Mesenchymal cell": ["Adipocytes", "Fibroblast", "Pericyte"],
        "Endothelial cell": ["Endothelium", "Endocardium", "Lymphatics"],
        "Muscle cell": ["Cardiomyocyte", "SMC"], "Myeloid cell": ["Myeloid", "Mast"],
        "B cell": ["Plasma"], "Glial cell": ["Glia"], "Epithelial cell": ["Epicardium"],
        "Unmappable": ["TNKCells"],
    },
    "GSE319044": {
        "T cell": ["CD4_T", "CD8_T", "Th17", "Treg"],
        "B cell": ["Memory_B", "Naive_B"], "Natural killer cell": ["NK"], "Unmappable": ["Other"],
    },
    "GSE290616": {"T cell": ["CCR7+ T", "IL10- Treg", "Cytotoxic CD8", "Cytotoxic CD4",
                             "Cytotoxic gdT", "IL10+ Treg", "PD1+ CD4", "PD1+ CD8"]},
    "GSE317321": {
        "Hematopoietic progenitor cell": ["Cycling_Progenitor", "HSC", "MEMP", "Early_GMP",
                                          "MPP-MyLy", "MPP-MkEry", "CLP"],
        "Myeloid cell": ["pDC"], "Unmappable": ["Ly"],
    },
    "GSE268494": {
        "Epithelial cell": "PTS1 PTS2 PTS3 TAL DCT CNT PC1 FRPTC_PEC DTL1 ICB ICA PC2 ATL DTL2 URO PODO".split(),
        "Endothelial cell": ["ENDO"], "Mesenchymal cell": ["FIB", "FAT"],
        "Myeloid cell": ["Myel"], "T cell": ["Tcell"], "B cell": ["Bcell"],
    },
    "GSE287551": {"Neuron": "NP1 PEP1.4 PEP1.1.b C-LTMR NP3 NP2.2 TRPM8.2 NP2.1 Abeta-RA-LTMR Adelta-LTMR TRPM8.1 Proprioceptor PEP1.2 PEP1.1.a PEP1.3.b PEP3.2 PEP1.3.a PEP3.1 Abeta-Field Rxfp1 PEP2.1 PEP2.2".split()},
}

CORTEX_SAMPLES = {
    "156f719c-1a9e-4492-923b-fad2af089a7d": "G133_N_FL", "187bf030-2e82-46f7-8626-4e1a8619e62e": "G133_D_FL",
    "231b61ad-6693-429e-9a8b-ec093303dae4": "G129_D", "4a637a7a-d4d3-4bd7-a38a-9bf32301839d": "G120_D_TL",
    "62ccb795-9734-4113-88e2-d82f7f76ceb6": "G120_F1_N", "64465c7b-120a-42e2-8c84-3dc8efa94842": "G159_D",
    "a27a7c14-a10f-4e68-8e1a-406771762a49": "G187_D", "a87863ad-ec49-41ab-9fdc-33b314e3e2f5": "G120_D_FL",
    "ceff5f47-9b7c-4d9f-af4e-6cfc7e832194": "G150_D", "d7234286-bde4-4805-ab33-3c6eef2ba754": "G210_D",
    "ff863aa3-d448-4f71-8519-ad4e51a3f1c7": "G171_D",
}


def donor_key(values):
    return values.str.replace(r"-(0+)(\d+)$", r"-\2", regex=True)


def author_frame(cache, study):
    name, column = FILES[study]
    data = pd.read_csv(cache / name, sep="," if ".csv." in name else "\t")
    label = data[column]
    barcode = data.iloc[:, 0]
    sample = pd.Series("", index=data.index)
    if study == "GSE268807":
        sample = data.sample_uuid.map(CORTEX_SAMPLES)
        assert sample.str.split("_").str[0].eq(data.donor_id).all()
        barcode = barcode.str.extract(r"^([ACGT]+-1)_\d+$", expand=False)
    elif study == "GSE268494":
        sample = data["orig.ident"]
        barcode = barcode.str.extract(r"^([ACGT]+-1)_\d+$", expand=False)
    elif study == "GSE270788":
        sample = data["sample"]
        barcode = barcode.str.extract(r"^s\d+_([ACGT]+-1)$", expand=False)
    elif study == "GSE319044":
        sample = data.cells + "-" + donor_key(data.library_id)
        barcode = barcode.str.extract(r"^([ACGT]+)-\d+_\d+$", expand=False) + "-1"
    elif study == "GSE317321":
        barcode, sample = barcode.str.split("___", expand=True).T.to_numpy()
    frame = pd.DataFrame({"sample_key": sample, "barcode_key": barcode, "author_label": label})
    if study == "GSE268807":
        frame["author_rna_counts"] = data.nCount_RNA
        frame["author_rna_genes"] = data.nFeature_RNA
        frame["sample_uuid"] = data.sample_uuid
    mapping = {source: target for target, sources in RULES[study].items() for source in sources}
    if not set(label.dropna()).issubset(mapping):
        raise ValueError((study, sorted(set(label.dropna()) - mapping.keys())))
    frame["author_major"] = label.map(mapping).fillna("Unmappable")
    return frame


def retained_frame(cache, study, catalogue):
    full = pd.read_parquet(cache / "retained" / f"{study}.parquet")
    full["barcode_key"] = full.original_barcode
    names = full.library_id.str.split("_", n=1).str[-1]
    if study == "GSE268494":
        titles = pd.read_csv(cache / "retained/kidney_titles.tsv", sep="\t").set_index("gsm").title
        full["sample_key"] = full.library_id.str.split("_").str[0].map(titles)
    elif study == "GSE319044":
        full["sample_key"] = donor_key(names)
    elif study in ("GSE317321", "GSE270788", "GSE268807"):
        full["sample_key"] = names
    else:
        full["sample_key"] = ""
    full = full.merge(catalogue[["dataset_id", "release_id", "species", "tissue_value"]], validate="many_to_one")
    return full.rename(columns={"tissue_value": "tissue"})


def source_url(study):
    if study == "GSE268807":
        return "https://datasets.cellxgene.cziscience.com/799e0777-8fe4-4d14-9183-01a7314923ec.h5ad"
    name = FILES[study][0]
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{study[:-3]}nnn/{study}/suppl/{name}"
