"""Step 3 of the pipeline: download TCGA-HNSC raw counts and clinical data from the GDC.

What this script does
---------------------
1. Asks the GDC API which STAR-Counts files exist for project TCGA-HNSC and saves
   that list as a manifest (data/gdc_star_counts_manifest.tsv). The manifest records
   every file's ID, md5 checksum, patient, sample and aliquot barcode.
2. Downloads every file into data/raw/star_counts/ and checks its md5 checksum.
   Files that are already present and correct are skipped, so the script can be
   rerun safely after an interrupted download.
3. Downloads the clinical fields needed for the survival label (vital status, days
   to death, days to last follow-up) and saves them as data/gdc_clinical.tsv.
4. Saves the GDC data-release name (data/gdc_release.json), so the exact data
   version is on record.

Why
---
BulkFormer's prepare_atlas_input(..., input_scale="counts") expects raw counts.
The GDC STAR-Counts files carry raw "unstranded" counts with Ensembl gene IDs
(GENCODE v36). The paper names the GDC as its TCGA expression and clinical source.

Nothing here changes expression values. Normalization happens later, once, inside
the official prepare_atlas_input.

Run from the repository root, inside the conda environment:
    python scripts/01_download_gdc.py
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

PROJECT = "TCGA-HNSC"
API = "https://api.gdc.cancer.gov"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
COUNTS_DIR = RAW_DIR / "star_counts"
MANIFEST_PATH = ROOT / "data" / "gdc_star_counts_manifest.tsv"
CLINICAL_PATH = ROOT / "data" / "gdc_clinical.tsv"
RELEASE_PATH = ROOT / "data" / "gdc_release.json"

# One HTTP session that retries temporary network or server errors automatically.
session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=6, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "POST"])))

COUNTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 0. Record which GDC data release we are downloading.
# ---------------------------------------------------------------------------
status = session.get(f"{API}/status", timeout=60)
status.raise_for_status()
RELEASE_PATH.write_text(json.dumps(status.json(), indent=2))
print("GDC status:", status.json().get("data_release"))

# ---------------------------------------------------------------------------
# 1. List the STAR-Counts files of TCGA-HNSC (open access).
# ---------------------------------------------------------------------------
file_filters = {"op": "and", "content": [
    {"op": "in", "content": {"field": "cases.project.project_id", "value": [PROJECT]}},
    {"op": "in", "content": {"field": "data_category", "value": ["Transcriptome Profiling"]}},
    {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
    {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
    {"op": "in", "content": {"field": "access", "value": ["open"]}},
]}
file_fields = ",".join([
    "file_id", "file_name", "md5sum", "file_size",
    "cases.case_id", "cases.submitter_id",
    "cases.samples.submitter_id", "cases.samples.sample_type", "cases.samples.is_ffpe",
    "associated_entities.entity_submitter_id",
])
response = session.post(f"{API}/files", timeout=120, json={
    "filters": file_filters, "fields": file_fields, "format": "JSON", "size": 5000})
response.raise_for_status()
hits = response.json()["data"]["hits"]
print(f"GDC lists {len(hits)} STAR-Counts files for {PROJECT}")

rows = []
for hit in hits:
    # Each counts file comes from exactly one patient, one sample and one aliquot.
    # If the GDC ever returns more, stop rather than guess.
    if len(hit["cases"]) != 1 or len(hit["cases"][0]["samples"]) != 1 \
            or len(hit["associated_entities"]) != 1:
        raise ValueError(f"File {hit['file_id']} is not linked to exactly one sample")
    case = hit["cases"][0]
    sample = case["samples"][0]
    rows.append({
        "file_id": hit["file_id"],
        "file_name": hit["file_name"],
        "md5sum": hit["md5sum"],
        "file_size": hit["file_size"],
        "case_id": case["case_id"],
        "patient_id": case["submitter_id"],              # e.g. TCGA-CV-7100
        "sample_barcode": sample["submitter_id"],        # e.g. TCGA-CV-7100-01A
        "sample_type": sample["sample_type"],            # e.g. Primary Tumor
        "is_ffpe": sample.get("is_ffpe"),
        "aliquot_barcode": hit["associated_entities"][0]["entity_submitter_id"],
    })
manifest = pd.DataFrame(rows).sort_values("aliquot_barcode").reset_index(drop=True)
manifest.to_csv(MANIFEST_PATH, sep="\t", index=False)
print(f"Manifest saved: {MANIFEST_PATH} ({len(manifest)} files)")
print(manifest["sample_type"].value_counts().to_string())

# ---------------------------------------------------------------------------
# 2. Download every file and verify its md5 checksum.
# ---------------------------------------------------------------------------
def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


for row in tqdm(manifest.itertuples(), total=len(manifest), desc="Downloading"):
    target = COUNTS_DIR / row.file_name
    if target.exists() and md5(target) == row.md5sum:
        continue                                   # already downloaded and correct
    partial = target.with_name(target.name + ".partial")
    with session.get(f"{API}/data/{row.file_id}", stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(partial, "wb") as out:
            for chunk in r.iter_content(chunk_size=1 << 20):
                out.write(chunk)
    if md5(partial) != row.md5sum:
        partial.unlink()
        raise ValueError(f"md5 mismatch for {row.file_name}; rerun the script")
    partial.replace(target)
print(f"All {len(manifest)} files present and verified in {COUNTS_DIR}")

# ---------------------------------------------------------------------------
# 3. Clinical data for the survival label.
# ---------------------------------------------------------------------------
case_filters = {"op": "in", "content": {"field": "project.project_id", "value": [PROJECT]}}
case_fields = ",".join([
    "case_id", "submitter_id",
    "demographic.vital_status", "demographic.days_to_death",
    "diagnoses.diagnosis_id", "diagnoses.days_to_last_follow_up",
])
response = session.post(f"{API}/cases", timeout=120, json={
    "filters": case_filters, "fields": case_fields, "format": "JSON", "size": 5000})
response.raise_for_status()
cases = response.json()["data"]["hits"]
(RAW_DIR / "gdc_clinical_cases.json").write_text(json.dumps(cases, indent=1))

clinical_rows = []
for case in cases:
    demographic = case.get("demographic") or {}
    follow_ups = [d.get("days_to_last_follow_up") for d in case.get("diagnoses") or []]
    follow_ups = [f for f in follow_ups if f is not None]
    clinical_rows.append({
        "patient_id": case["submitter_id"],
        "case_id": case["case_id"],
        "vital_status": demographic.get("vital_status"),
        "days_to_death": demographic.get("days_to_death"),
        # A patient can have more than one diagnosis record; the latest follow-up is kept.
        "days_to_last_follow_up": max(follow_ups) if follow_ups else None,
        "n_diagnosis_records": len(case.get("diagnoses") or []),
    })
clinical = pd.DataFrame(clinical_rows).sort_values("patient_id").reset_index(drop=True)
clinical.to_csv(CLINICAL_PATH, sep="\t", index=False)
print(f"Clinical table saved: {CLINICAL_PATH} ({len(clinical)} patients)")
print(clinical["vital_status"].value_counts(dropna=False).to_string())
print("Done. Next: python scripts/02_build_counts.py")
