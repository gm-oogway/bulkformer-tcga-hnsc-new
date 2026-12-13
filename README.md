# BulkFormer-Atlas on TCGA-HNSC: patient prognosis prediction

This repository predicts patient prognosis (alive vs dead) in TCGA head and neck squamous cell
carcinoma (TCGA-HNSC) from **BulkFormer-Atlas** sample embeddings, using the sample-level method of
Kang et al., *Cell Systems* 2026 ([DOI](https://doi.org/10.1016/j.cels.2026.101657)).

Only the official BulkFormer code touches expression values: the
[official repository](https://github.com/KangBoming/BulkFormer), pinned at commit
`cec8b90587691341f44e9ac6b46ce18c82c60bcd` (6 Nov 2026), package version 2.0.1, and its functions
`download_model`, `load_atlas`, `prepare_atlas_input`, `select_variable_genes` and `extract_atlas`.
Normalization happens exactly once, inside `prepare_atlas_input`. Data stay in pandas DataFrames and
NumPy arrays (`.csv`, `.npz`), as in the official Atlas tutorial.

## Pipeline

| Step | File | Where | What it does |
|---|---|---|---|
| 1 | `environment.yml` | laptop | pinned conda environment + official package at the pinned commit |
| 2 | (inside notebook 03) | Colab | `download_model("atlas")` + `load_atlas`, with SHA-256 checks |
| 3 | `scripts/01_download_gdc.py` | laptop | GDC STAR-Counts files, manifest, clinical data |
| 4–5 | `scripts/02_build_counts.py` | laptop | primary tumours, one sample per patient, known vital status and survival time; raw counts table |
| 6 | `notebooks/03_atlas_embeddings.ipynb` | Colab T4 | `prepare_atlas_input` (the only normalization) |
| 7 | `notebooks/03_atlas_embeddings.ipynb` | Colab T4 | `select_variable_genes(expression, 4096)` |
| 8 | `notebooks/03_atlas_embeddings.ipynb` | Colab T4 | `extract_atlas(..., precision="fp32")` → 1,024-d CLS per patient |
| 9 | `notebooks/04_prognosis.ipynb` | laptop | PCA → random forest, 10-fold CV, AUROC/AUPRC, tuning, risk groups (primary result) |
| 10 | `notebooks/05_prognosis_wide_search.ipynb` | laptop | sensitivity analysis: wider 60-trial nested search on the same folds |
| 11 | `notebooks/06_embedding_plots.ipynb` | laptop | 2D views of the embeddings (PCA, UMAP, t-SNE) coloured by vital status |
| 12 | `notebooks/07_repeated_cv.ipynb` | laptop | robustness check: 10 seeds × 5-fold CV, default and tuned, one row per run |
| 13 | `notebooks/08_convergence_check.ipynb` | laptop | convergence check of the random forest: OOB and test AUROC against the number of trees, and a 5-seed refit |
| 14 | `notebooks/09_split_models.ipynb` | laptop | 64/16/20 train, validation and test split over 10 seeds; random forest, logistic regression and SVM on the same test sets; ROC curves and scree plot |
| 15 | `notebooks/10_risk_gene_heatmap.ipynb` | laptop | heatmap of the 5 genes most positively and 5 most negatively correlated with the risk score, high vs low risk, training and test patients |

## How to run it, in order

### 1. Environment 

Open **Anaconda Prompt** (or Miniconda Prompt) and go to the folder where this repository is
(clone it with Git, or use *Code → Download ZIP* on GitHub and unzip it):

```bat
cd path\to\bulkformer-tcga-hnsc-new
conda env create -f environment.yml
conda activate bulkformer-hnsc
git clone https://github.com/KangBoming/BulkFormer.git external\BulkFormer
git -C external\BulkFormer checkout cec8b90587691341f44e9ac6b46ce18c82c60bcd
pip install -e external\BulkFormer --no-deps
python -c "import bulkformer, torch; print(bulkformer.__version__, torch.__version__)"
```

The last line should print `2.0.1 2.5.1+cpu`. Then record exactly what was installed, so the
supervisor can rebuild the same environment:

```bat
conda env export --no-builds | findstr /v /b /c:"prefix:" > environment.lock.yml
pip freeze > requirements-lock.txt
```

Commit both files.

### 2. Download TCGA-HNSC 

```bat
conda activate bulkformer-hnsc
python scripts\01_download_gdc.py
```

The script can be rerun if it stops; finished files are checked and skipped.
It writes `data/gdc_star_counts_manifest.tsv`, `data/gdc_clinical.tsv` and `data/gdc_release.json`
(small, commit them) and the raw files in `data/raw/` (large, not committed).

### 3. Build the counts table 

```bat
python scripts\02_build_counts.py
```

Writes `data/processed/hnsc_counts.csv.gz` (input to step 4, not committed) and
`data/processed/hnsc_patients.csv` (labels and survival, commit it). Read the printed summary: it shows
how many patients were kept at each filter.

### 4. Embeddings on Colab (T4 GPU)

1. In Google Drive, create `MyDrive/bulkformer-tcga-hnsc/data/processed/` and upload `hnsc_counts.csv.gz` there.
2. Open `notebooks/03_atlas_embeddings.ipynb` in Colab (*File → Upload notebook*), choose
   *Runtime → Change runtime type → T4 GPU*, and run the cells from the top. After the install cell,
   restart the session once as the notebook says.
3. Download the four files from `MyDrive/bulkformer-tcga-hnsc/outputs/` into this repository's `outputs/` folder:
   `sample_embeddings.npz`, `input_gene_panel.csv`, `coverage.csv`, `run_info_03.json`. Commit them.

### 5. Prognosis prediction 

```bat
conda activate bulkformer-hnsc
jupyter lab
```

Open `notebooks/04_prognosis.ipynb` and run all cells. Results go to `outputs/`
(`prognosis_summary.csv`, per-fold metrics, best parameters, out-of-fold predictions, figures).


### 6. Wider search, sensitivity analysis 

Open `notebooks/05_prognosis_wide_search.ipynb` in the same Jupyter Lab and run all cells. It reuses the
outer folds of notebook 04 and compares against `outputs/prognosis_fold_metrics.csv`. Notebook 04 stays the
primary result; notebook 05 is reported as a sensitivity analysis because its grid was widened after seeing
notebook 04's results.

### 7. Embedding plots 

Open `notebooks/06_embedding_plots.ipynb` and run all cells. It writes `outputs/embedding_*.png` and
`outputs/embedding_2d_coordinates.csv`. The plots use no labels for the layout and are descriptive only.

### 8. Repeated cross-validation 

Open `notebooks/07_repeated_cv.ipynb` and run all cells. It runs 10 seeds × 5 folds (80/20) twice: with the
paper-default model and with 20-trial nested tuning in every run. Every run is one row in
`outputs/repeated_cv_default_runs.csv` / `outputs/repeated_cv_tuned_runs.csv` (seed, fold, sizes, test
patients, PCs and forest settings, accuracy, AUROC, AUPRC); `outputs/repeated_cv_summary.csv` has mean ± SD.
Results are saved after each seed, so an interrupted run continues where it stopped when rerun.

### 9. Convergence check 

Open `notebooks/08_convergence_check.ipynb` and run all cells (about 10 to 20 minutes). It uses the same
10 folds and the settings chosen in notebook 04 (`outputs/prognosis_tuned_best_params.csv`), fits forests of
25 to 2,000 trees and records the out-of-bag (OOB) AUROC, OOB error and test-fold AUROC for each size, then
refits the chosen forest with 5 random seeds. It writes `outputs/convergence_curves.csv`,
`outputs/convergence_curves.png`, `outputs/convergence_seed_check.csv` and `outputs/convergence_summary.csv`.
It only checks notebook 04 and changes none of its results.

### 10. Train, validation and test split with four models

Open `notebooks/09_split_models.ipynb` and run all cells (about 5 to 15 minutes). For each of 10 seeds it keeps
20% of patients as a test set and splits the rest 80/20 into training and validation (stratified). Every model
is tuned on the validation set, refitted on training plus validation and scored once on the test set. Outputs:
`outputs/split_parts.csv`, `split_trials.csv`, `split_results.csv`, `split_predictions.csv`,
`split_model_summary.csv`, `split_roc_main_train_test.png`, `split_roc_models_test.png`, `prognosis_roc_10fold.png`, `split_scree.csv`
and `split_scree.png`.

### 11. Gene heatmap

Copy `gene_vocab.csv` and `normalization_vocab.csv` from `MyDrive/bulkformer-tcga-hnsc/model/atlas/` into
`model/atlas/` of the repository (the notebook checks their official SHA-256 hashes), then run
`notebooks/10_risk_gene_heatmap.ipynb`. It needs `data/processed/hnsc_counts.csv.gz` and notebook 09's outputs,
and writes `outputs/heatmap_genes.csv` and `outputs/heatmap_train_test.png`.

## Reproducing the results on another PC

Steps 1 and 5 are enough: the embeddings and the labels are committed, and with the pinned versions and
fixed seeds notebook 04 reproduces the same numbers. To re-check the embeddings themselves, rerun steps 2–4.
GPU and CPU runs of Atlas agree to about six decimal places, not bit for bit (see the official
`docs/input-guide.md`, "Precision and reproducibility").

The Atlas weights (970 MB, over GitHub's 100 MB limit) and the raw GDC files are not committed;
`download_model` and `scripts/01_download_gdc.py` fetch and verify them.

## Choices to disclose in the write-up

- **Model:** BulkFormer-Atlas, checkpoint `atlas-infonce-epoch10-update320000`. The *Cell Systems* paper
  describes the original BulkFormer models; Atlas was released later by the same authors and is their
  recommended model for patient-level prediction. The paper's 0.747 AUROC (pan-cancer, original model) is
  therefore not directly comparable.
- **Gene panel:** one 4,096-gene panel chosen once on the whole cohort, **without labels** (the authors'
  PRIMO protocol). The official input guide calls this transductive preprocessing and asks for disclosure.
- **Python on Colab:** the laptop environment uses Python 3.12 (the authors' validated version). Colab now runs
  Python 3.13 and its kernel cannot be changed, so the embedding step runs on 3.13 with the same pinned
  torch, numpy, pandas and bulkformer versions (recorded in `outputs/run_info_03.json`).
- **Precision:** `fp32` instead of the default `bf16` (the T4 has no native bf16; fp32 is more repeatable).
- **One sample per patient :** if a patient has more than one primary-tumour aliquot, the frozen
  (non-FFPE) one is kept, then the alphabetically first aliquot barcode.
- **Survival time:** `days_to_death` for deceased patients, otherwise the latest
  `days_to_last_follow_up` across the patient's diagnosis records.
- **Cohort :** only patients with both a known vital status and a survival time are
  analysed (script 02). The same patients are used for the gene panel, the embeddings, the classifier and the
  Kaplan-Meier analysis.
- **Tuning :** the paper's 20-trial recipe with class balancing, run as nested cross-validation
  (inner 5-fold inside each outer training fold), so reported scores never use tuning patients.
- **Risk groups:** median split of out-of-fold probabilities; patients exactly at the median go to low risk.
  The forest is trained on vital status, which is also the survival event, so the curves are descriptive.
- **Wider search (notebook 05):** 60 trials over a larger PCA + random-forest grid, inner 5-fold CV repeated
  twice, same outer folds. Designed after seeing notebook 04's results, so it is a sensitivity analysis,
  not the primary result.
- **Package additions:** `lifelines` for Kaplan-Meier, log-rank and Cox, so no survival statistics are
  hand-written; `umap-learn` 0.5.7 for the UMAP plot (newer releases need scikit-learn 1.6 or later, while the
  official pin is 1.5.2).

## Sources

- Kang, B. et al. BulkFormer: a large-scale foundation model for bulk transcriptomes. *Cell Systems* 17, 101657 (2026).
- Official repository [KangBoming/BulkFormer](https://github.com/KangBoming/BulkFormer) at `cec8b90`:
  README, `docs/input-guide.md`, `docs/models/atlas.md`, `notebooks/bulkformer-atlas_sample_embeddings.ipynb`,
  `src/bulkformer/preprocessing.py`, `src/bulkformer/inference.py`, `configs/inference.yaml`.
- [GDC mRNA expression pipeline](https://docs.gdc.cancer.gov/Data/Bioinformatics_Pipelines/Expression_mRNA_Pipeline/) and the [GDC API](https://docs.gdc.cancer.gov/API/Users_Guide/Getting_Started/).
