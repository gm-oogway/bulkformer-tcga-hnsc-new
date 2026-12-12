"""Steps 4 and 5 of the pipeline: select patients and build the raw counts table.

What this script does
---------------------
1. Patient selection (step 4):
   - keeps primary tumours only (sample type "Primary Tumor", barcode sample code 01);
   - keeps one sample per patient. If a patient has more than one primary-tumour
     aliquot, a fixed rule picks one: frozen (non-FFPE) before FFPE, then the
     alphabetically first aliquot barcode. [Inferred rule, disclosed in README];
   - keeps only patients whose vital status is known (Alive or Dead);
   - keeps only patients with a usable overall-survival time (os_days present and >= 0).
     Supervisor's decision (2026-12-12): the classifier, the gene panel and the survival
     curves all use this same cohort, so every analysis describes the same patients.
2. Counts table (step 5): reads the gene_id and unstranded columns of each selected
   STAR-Counts file into one table: rows = patients, columns = Ensembl gene IDs,
   values = raw integer counts. NO normalization, filtering or renaming happens here.
   Ensembl version suffixes, the GDC summary rows (N_unmapped, ...) and _PAR_Y IDs are
   left as they are: the official prepare_atlas_input strips the version suffixes
   itself, and IDs that are not in its vocabulary are simply not used.
3. Saves
   - data/processed/hnsc_counts.csv.gz   (input to notebook 03; not pushed to git)
   - data/processed/hnsc_patients.csv    (labels and survival; input to notebook 04)

Why one row per patient: prognosis is predicted per patient, so one row per patient
keeps the same person out of both training and test folds.

Run from the repository root, inside the conda environment:
    python scripts/02_build_counts.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
COUNTS_DIR = ROOT / "data" / "raw" / "star_counts"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(ROOT / "data" / "gdc_star_counts_manifest.tsv", sep="\t")
clinical = pd.read_csv(ROOT / "data" / "gdc_clinical.tsv", sep="\t")
print(f"Manifest: {len(manifest)} files from {manifest.patient_id.nunique()} patients")

# ---------------------------------------------------------------------------
# 1a. Primary tumours only. The GDC sample type and the barcode code must agree.
# ---------------------------------------------------------------------------
barcode_code = manifest["sample_barcode"].str.slice(13, 15)
is_primary = manifest["sample_type"].eq("Primary Tumor")
if not (is_primary == barcode_code.eq("01")).all():
    raise ValueError("GDC sample_type and barcode sample code disagree; check the manifest")
tumours = manifest[is_primary].copy()
print(f"Primary-tumour files: {len(tumours)} from {tumours.patient_id.nunique()} patients")

# ---------------------------------------------------------------------------
# 1b. One sample per patient, by a fixed rule (frozen first, then first aliquot barcode).
# ---------------------------------------------------------------------------
tumours["ffpe_flag"] = tumours["is_ffpe"].astype(str).str.lower().eq("true")
tumours = tumours.sort_values(["patient_id", "ffpe_flag", "aliquot_barcode"])
duplicated = tumours[tumours.duplicated("patient_id", keep=False)]
if len(duplicated):
    print(f"{duplicated.patient_id.nunique()} patients have more than one primary-tumour aliquot:")
    print(duplicated[["patient_id", "aliquot_barcode", "is_ffpe"]].to_string(index=False))
chosen = tumours.drop_duplicates("patient_id", keep="first")
print(f"After one-sample-per-patient: {len(chosen)} patients")

# ---------------------------------------------------------------------------
# 1c. Known vital status only, and the survival columns for the risk-group analysis.
# ---------------------------------------------------------------------------
patients = chosen.merge(clinical, on=["patient_id", "case_id"], how="left", validate="one_to_one")
unknown = ~patients["vital_status"].isin(["Alive", "Dead"])
print(f"Patients removed for unknown vital status: {int(unknown.sum())}")
patients = patients[~unknown].copy()

patients["dead"] = patients["vital_status"].eq("Dead").astype(int)   # classification label
patients["os_event"] = patients["dead"]                               # survival event
patients["os_days"] = np.where(patients["dead"] == 1,
                               patients["days_to_death"],
                               patients["days_to_last_follow_up"])
patients = patients.sort_values("patient_id").reset_index(drop=True)
no_time = ~(patients["os_days"] >= 0)          # True for missing (NaN) or negative times
print(f"Patients removed for missing or negative survival time: {int(no_time.sum())}")
patients = patients[~no_time].reset_index(drop=True)
print(f"Final cohort: {len(patients)} patients")
print(patients["vital_status"].value_counts().to_string())

# ---------------------------------------------------------------------------
# 2. Raw counts table: gene_id + unstranded columns only.
# ---------------------------------------------------------------------------
gene_ids = None
gene_model = None
columns = []
for file_name in tqdm(patients["file_name"], desc="Reading counts"):
    path = COUNTS_DIR / file_name
    with open(path) as stream:
        first_line = stream.readline().strip()     # "# gene-model: GENCODE v36"
    if not first_line.startswith("# gene-model:"):
        raise ValueError(f"Unexpected file header in {file_name}: {first_line}")
    table = pd.read_csv(path, sep="\t", skiprows=1, usecols=["gene_id", "unstranded"])
    if gene_ids is None:
        gene_ids, gene_model = table["gene_id"].to_numpy(), first_line
    elif first_line != gene_model or not np.array_equal(table["gene_id"].to_numpy(), gene_ids):
        raise ValueError(f"{file_name} has a different gene list or gene model")
    columns.append(table["unstranded"].to_numpy())

counts = pd.DataFrame(np.column_stack(columns).T, index=patients["patient_id"].to_numpy(),
                      columns=gene_ids)
counts.index.name = "patient_id"
if counts.isna().any().any() or (counts.to_numpy() < 0).any():
    raise ValueError("Counts must be complete and nonnegative")
print(f"{gene_model}; counts table: {counts.shape[0]} patients x {counts.shape[1]} gene rows")

counts.to_csv(OUT_DIR / "hnsc_counts.csv.gz")
keep = ["patient_id", "case_id", "sample_barcode", "aliquot_barcode", "file_id", "is_ffpe",
        "vital_status", "dead", "os_days", "os_event",
        "days_to_death", "days_to_last_follow_up"]
patients[keep].to_csv(OUT_DIR / "hnsc_patients.csv", index=False)
print(f"Saved {OUT_DIR / 'hnsc_counts.csv.gz'} and {OUT_DIR / 'hnsc_patients.csv'}")
print("Next: upload hnsc_counts.csv.gz to Google Drive and run notebooks/03_atlas_embeddings.ipynb on Colab")
