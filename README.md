# From Bench to Algorithm: Predicting *M. tuberculosis* Drug Resistance Using Genomic Variants and Machine Learning

> A machine learning pipeline for rapid WGS-based TB drug resistance prediction, built from wet-lab experience and clinical urgency.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-0.51-red)](https://shap.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-CRyPTIC%20Release%203-green)](https://doi.org/10.5281/zenodo.15680920)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## About Me & Motivation

I am a former medical student who left medical school with $400,000 in student debt. After two years of unemployment, I decided to rebuild myself through self-study in data science and machine learning.

Before leaving medicine, I spent years in the lab physically running MGIT phenotypic drug susceptibility tests for tuberculosis. I watched cultures incubate for weeks, waited for results that came back too late, and saw firsthand how that diagnostic delay affected clinical decisions. That frustration never left me.

This project is my answer to it. I wanted to know: **can a machine learning model trained on genomic mutations replace - or at least accelerate - what I spent weeks doing by hand?**

The short answer is yes, with the right clinical priorities built into the model.

---

## Problem & Goal

Tuberculosis kills over 1.2 million people per year. Multidrug-resistant TB (MDR-TB), defined as resistance to both isoniazid (INH) and rifampicin (RIF), is one of the most dangerous and costly outcomes in infectious disease medicine.

**The bottleneck:** Conventional phenotypic drug susceptibility testing (DST) takes 3 to 8 weeks and requires BSL-3 infrastructure. A patient placed on the wrong drug regimen during that wait window can deteriorate, spread resistant strains, or die.

Whole-genome sequencing (WGS) of *M. tuberculosis* can be completed in 24 to 48 hours. The challenge is translating thousands of genomic mutations into a reliable resistance call.

**My goal** was to build a high-recall binary classifier for INH resistance, RIF resistance, and MDR-TB from WGS mutation data alone, with interpretability built in so the predictions can be trusted and explained to clinicians.

**Why recall over precision?** A false negative (missed resistant case) means a patient receives an ineffective drug. That is clinically far more dangerous than a false positive (extra caution). I optimised for recall, not AUC.

---

## Key Results

All models are Logistic Regression, selected after comparing against Random Forest and XGBoost. Logistic Regression achieved the lowest false negative counts across all three targets, while remaining fully explainable via exact SHAP values.

| Target | Recall (Resistant class) | False Negatives | AUC |
|--------|--------------------------|-----------------|-----|
| Isoniazid (INH) | **98.54%** | 53 | 0.9700 |
| Rifampicin (RIF) | **99.12%** | 26 | 0.9849 |
| MDR-TB (INH + RIF) | **99.16%** | 23 | 0.9840 |

**Why Logistic Regression?** Because it outputs a continuous probability, the decision threshold can be tuned to trade some precision for near-zero false negatives. Tree-based models (XGBoost, Random Forest) create hard internal boundaries that are harder to shift by threshold alone without losing class separation. Logistic Regression also produces exact SHAP values via `LinearExplainer`, which matters for clinical explainability.

---

## Technical Approach

**Dataset:** CRyPTIC Release 3 (v3.4.0) - approximately 35,777 *M. tuberculosis* clinical isolates from 30+ countries, with matched WGS data and BashTheBug crowdsourced phenotypic S/R/U classifications.

**Single notebook pipeline (`main.ipynb`):**

| Section | What it does |
|---------|-------------|
| 1 - EDA | S/R/U counts, MDR-TB prevalence, mutation frequency, geographic distribution |
| 2 - Feature Engineering | Binary mutation matrix, gene-drug filtering, SMOTE oversampling, stratified 80/20 splits |
| 3 - Modelling (INH & RIF) | Compare LR / RF / XGB; threshold tuning via `tune_threshold_for_recall()`; best model by Recall |
| 4 - MDR-TB Classifier | Derive MDR labels from INH+RIF co-resistance; fresh split; threshold tuning |
| 5 - SHAP Analysis | LinearExplainer, beeswarm plots, waterfall (TP vs FN), three-way INH/RIF/MDR comparison |
| 6 - Discussion | Clinical implications, limitations, future directions |

Everything runs in-memory. No intermediate files need to be loaded between sections.

**Key implementation choices:**
- `tune_threshold_for_recall()` - custom function that finds the threshold maximising Resistant recall while keeping precision >= 50%
- SMOTE oversampling applied when S:R ratio >= 3:1, with fallback to `class_weight='balanced'`
- UNIQUEID index alignment throughout (no positional assumptions between drug datasets)
- `shap.LinearExplainer` with `feature_perturbation='interventional'` for exact SHAP values

---

## SHAP Interpretability

SHAP analysis confirms the model learned **real biology**, not statistical noise.

| Drug | Top SHAP feature | Known mechanism | WHO Catalogue 2022 |
|------|-----------------|-----------------|-------------------|
| INH | **katG_S315T** | Blocks pro-drug activation | Grade 1 - Confirmed resistance |
| RIF | **rpoB_S450L** | Disrupts RNA polymerase binding | Grade 1 - Confirmed resistance |
| MDR | Both above | Dual pathway failure | Both Grade 1 |

Key findings:
- **katG mutations dominate INH** but are nearly absent from the RIF importance profile
- **rpoB mutations dominate RIF** but are nearly absent from the INH importance profile
- **MDR-TB combines both signals additively** - the model captures the synergy of co-resistance
- The waterfall plot (True Positive vs False Negative) reveals *why* the model misses some cases: most false negatives lack the canonical katG_S315T mutation and carry rare alternative resistance mechanisms (inhA promoter variants, ahpC mutations) that produce weaker SHAP signals

This non-overlapping importance pattern between INH and RIF is strong **biological validation**. The two drugs target entirely different cellular pathways, and the model worked that out without being told.

![SHAP three-way comparison](outputs/shap_INH_vs_RIF_vs_MDR_comparison.png)

---

## Reproducibility

The raw CRyPTIC data files are **not included** in this repository - they exceed 10 GB in total.

**To reproduce the analysis:**

1. Download CRyPTIC Release 3 from [Zenodo (doi:10.5281/zenodo.15680920)](https://doi.org/10.5281/zenodo.15680920) or the [CRyPTIC Data Portal](https://www.cryptic-project.org/)
2. Place the Parquet files in the `data/` directory (see `data/RELEASE_NOTES.md` for the full manifest)
3. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

4. Open `main.ipynb` and run all cells top to bottom (Kernel - Restart & Run All)

All outputs (figures, results) are saved automatically to `outputs/`.

**Repository layout:**

```
TB Drug Resistance Prediction/
|
+-- main.ipynb              <- Complete pipeline. Run this.
+-- requirements.txt
+-- README.md
+-- .gitignore
|
+-- data/                   <- Place CRyPTIC files here (not committed, >10 GB)
|   +-- BASHTHEBUG_CLASSIFICATIONS.parquet
|   +-- MUTATIONS.parquet
|   +-- WGS_SAMPLES.parquet
|   +-- DST_MEASUREMENTS.parquet
|   +-- DRUG_CODES.csv.gz
|   +-- RELEASE_NOTES.md
|
+-- outputs/                <- Auto-generated figures (committed for reference)
```

> `processed/` and `models/` directories are created at runtime and excluded from git.

---

## Future Work

- [ ] Prospective validation on independent cohorts from high-burden countries not in CRyPTIC
- [ ] Extension to second-line drugs: bedaquiline, linezolid, delamanid
- [ ] Streamlit web app for rapid VCF-based resistance prediction at the point of care
- [ ] Integration of allele frequency and heteroresistance data (beyond binary presence/absence)
- [ ] Collaboration with clinical microbiology laboratories for prospective performance monitoring

---

## Closing

Two years of unemployment. $400,000 in debt. A lot of time to think about what I actually wanted to do.

The answer was this: take the biology I learned across years of wet-lab work and use it to build something that actually solves the problem I saw every day in the TB lab - slow diagnosis, delayed treatment, missed resistance.

This project will not replace a clinical microbiologist. But if it can help a clinician in a high-burden setting get a faster, more confident answer about whether a patient is carrying a resistant strain, then it was worth building.

**Kyung Bae Choi** | [GitHub](https://github.com/ckb06)
