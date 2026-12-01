# Predicting Gene Expression Variability (MAV) from DNA Methylation Entropy & Promoter Sequence

An end-to-end computational genomics and machine learning pipeline investigating whether **promoter DNA methylation stochasticity (Normalized Methylation Entropy, NME)** and **mean methylation level (MML)** drive **single-cell gene expression variability (Mean-Adjusted Variability, MAV)** in Chronic Lymphocytic Leukemia (CLL) B-cells — inspired by **Fang et al. (2023), *Nucleic Acids Research* 51(5): 2046–2065**.

---

## Overview & Problem Statement

Genes expressed at the same average level can exhibit drastically different cell-to-cell variability. This project addresses two core questions on **5,629 clean human protein-coding genes** (`80% Train = 4,503` / `20% Unseen Test = 1,126`, stratified by MAV deciles with zero RNA/coverage leakage):

1. **Biological Hypothesis Testing:** Does promoter DNA methylation entropy (`NME`) significantly distinguish high-variability (`Q4`) genes from stable (`Q1`) genes?
2. **Predictive Modeling:** Using **only DNA-level features** (54 epigenetic + promoter sequence + JASPAR transcription factor motif features), can machine learning predict:
   - **Continuous MAV** (regression), and
   - **Variable (`Q4`) vs. Stable (`Q1`) regime** (binary classification) on unseen genes?

---

## Key Results (1,126 Unseen Test Genes)

### 1. Biological Proof
- High-variability (`Q4`) genes show significantly higher promoter methylation entropy (`NME_500`) than stable (`Q1`) genes (**Mann–Whitney U `p = 7.99 × 10⁻¹³`**).
- On the unseen test set, genes predicted in `Q4` have significantly higher actual scRNA-seq MAV than genes predicted in `Q1` (**`p = 3.04 × 10⁻¹⁴`**).

### 2. Continuous MAV Regression Benchmark

| Model | Test Pearson `r` | `p`-value | Test Spearman `ρ` | Winsorized `r` | Test `R²` | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline | `0.0000` | — | `0.0000` | `0.0000` | `-0.0030` | `0.02145` |
| Ridge Regression (Linear) | `0.1815` | `8.6 × 10⁻¹⁰` | `0.1890` | `0.2432` | `0.0297` | `0.02109` |
| HistGradientBoosting (Tuned) | `0.1702` | `9.2 × 10⁻⁹` | `0.2128` | `0.2518` | `0.0157` | `0.02124` |
| **Random Forest (Tuned, 500 trees)** | **`0.2231`** | **`3.61 × 10⁻¹⁴`** | **`0.2592`** | **`0.3007`** | **`0.0465`** | **`0.02090`** |

### 3. 4-Way Feature Ablation (Random Forest, Unseen Test)

| Feature Set | Test Pearson `r` | Test `R²` |
| :--- | :---: | :---: |
| 1. DNA Sequence Only | `0.1956` | `0.0342` |
| 2. Mean Methylation (`MML`) + Sequence | `0.2131` | `0.0425` |
| 3. Methylation Entropy (`NME`) + Sequence | `0.2183` | `0.0440` |
| **4. Full (`NME` + `MML` + Sequence)** | **`0.2231`** | **`0.0465`** |

### 4. Binary Classification (`High-MAV Q4` vs. `Stable Q1`, `n = 559` unseen extremes)

| Model | Validation Accuracy (5-Fold CV) | Unseen Test Accuracy | Validation ROC-AUC (5-Fold CV) | Unseen Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Dummy Baseline (Most Frequent) | `50.0% ± 0.1%` | `49.73%` | `0.500 ± 0.000` | `0.5000` |
| Logistic Regression | `61.0% ± 1.2%` | `63.86%` | `0.657 ± 0.024` | `0.6757` |
| **Random Forest Classifier** | **`62.2% ± 3.3%`** | `63.33%` | **`0.674 ± 0.032`** | **`0.7062`** |
| **HistGradientBoosting Classifier** | `61.7% ± 2.5%` | **`64.04%`** | `0.665 ± 0.026` | `0.7053` |

---

## Visual Summary

| MAV Cubic B-Spline Detrending | Biological Validation (`NME` vs. MAV) |
| :---: | :---: |
| ![MAV Spline](project_v2/results/fig1_mav_spline.png) | ![Biological Validation](project_v2/results/fig2_biological_validation_fig3c_fig6a.png) |

| Regression Benchmark & Ablation | Unseen Test Diagnostics & ROC |
| :---: | :---: |
| ![Regression & Ablation](project_v2/results/fig4_regression_benchmark_and_ablation.png) | ![Diagnostics & ROC](project_v2/results/fig6_test_diagnostics_and_roc.png) |

### Validation vs. Unseen Test Accuracy & ROC-AUC Comparison (3 Algorithms)

![Validation vs Test Accuracy](project_v2/results/fig7_validation_vs_test_accuracy.png)

---

## Repository Structure

```text
.
├── requirements.txt                        # Python dependencies
├── project_v2/
│   ├── src/
│   │   ├── 01_data_collection_and_tss.py   # GENCODE v45 protein-coding TSS & promoter windows
│   │   ├── 02_compute_mav_target.py        # CLL scRNA-seq MAV computation via cubic B-spline
│   │   ├── 03_extract_methylation_features.py # WGBS strand-merged NME & MML extraction
│   │   ├── 04_extract_sequence_features.py # hg38 CpG/GC/TATA + 31 JASPAR TF motif scores
│   │   └── 05_train_and_analyze.py         # 80/20 split, model tuning, ablation, plots & export
│   ├── data/                               # Processed feature tables & cached JASPAR PWMs
│   ├── results/                            # Trained models (.joblib), CSV metrics & 6 figures
│   ├── live_demo.py                        # Sub-second CLI inference on unseen test genes
│   └── Live_Working_Demo.ipynb             # End-to-end interactive walkthrough notebook
└── README.md
```

---

## Quick Start — Live Demo (No Raw Data Required)

All processed features and trained models (`project_v2/results/models_v2.joblib`) are included in this repository, so you can run live predictions immediately after cloning:

```bash
# 1. Clone and install dependencies
git clone https://github.com/harsh-8207/dna-methylation-mav-prediction.git
cd dna-methylation-mav-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Evaluate all 1,126 unseen test genes live (< 0.5s)
python project_v2/live_demo.py --evaluate-all

# 3. Predict specific unseen test genes (3 Variable + 3 Stable)
python project_v2/live_demo.py --genes AIF1 CTSW LGALS2 CHCHD2 COX6A1 ATP6V1F

# 4. Predict 10 randomly sampled unseen test genes
python project_v2/live_demo.py --random 10
```

You can also open and run `project_v2/Live_Working_Demo.ipynb` in VS Code or JupyterLab for the complete interactive walkthrough.

---

## Reproducing From Scratch (Raw Public Datasets)

Raw genomics files (`~4.9 GB`) are excluded from Git tracking. To re-run the full feature extraction pipeline (`01` → `05`), place the following public datasets in `data_raw/`:

1. **Human Reference Genome (`hg38.fa`):** UCSC Genome Browser (`GRCh38/hg38`)
2. **Gene Annotations (`gencode.v45.annotation.gtf.gz`):** GENCODE Release 45 (`GRCh38`)
3. **CLL Single-Cell RNA-seq (`GSE165087_RAW`):** NCBI GEO accession `GSE165087`
4. **B-Cell WGBS Methylation (`ENCFF867JRG.bed.gz`):** ENCODE Project accession `ENCFF867JRG`
5. **TF Binding Motifs:** Automatically fetched from JASPAR CORE Vertebrates API (cached in `project_v2/data/jaspar_v2_motifs.jaspar`)

Then run:
```bash
python project_v2/src/01_data_collection_and_tss.py
python project_v2/src/02_compute_mav_target.py
python project_v2/src/03_extract_methylation_features.py
python project_v2/src/04_extract_sequence_features.py
python project_v2/src/05_train_and_analyze.py
```

---

## Reference

- Fang, H., et al. (2023). *DNA methylation heterogeneity and gene expression variability*. **Nucleic Acids Research**, 51(5), 2046–2065.
