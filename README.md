# AIN3101 Machine Learning – Course Project

**Title:** Comparing Logistic Regression, Random Forest and SVM on two classification datasets
(Breast Cancer Wisconsin Diagnostic and Palmer Penguins)

**Team members:**
- Asem Abdelshafi Mahran – 2024036585
- Karim Shehab Abdelfadel – 2024018168

## Run online
- Google Colab (open and Runtime > Run all): https://colab.research.google.com/drive/1-AOqubFcG0WSJmjI3_hsKxMfLgZ11oab?usp=sharing
- GitHub repository: https://github.com/Asem-abdelshafy/ML_Project

## Contents
| File / folder | Description |
|---|---|
| `ML_Project.ipynb` | Main notebook: data preparation, 3 models x 2 datasets, tuning, evaluation, figures (run end to end) |
| `ml_project.py` | The same code as a plain Python script |
| `build_report.py` | Rebuilds `Report.pdf` from `results/results.json` and `figures/` |
| `Report.pdf` | The scientific report |
| `data/` | `penguins.csv` and `breast_cancer_wisconsin.csv` |
| `figures/`, `results/` | Generated figures, `results.json`, `summary_table.csv` |

## How to run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace ML_Project.ipynb   # or open it and "Run All"
# or:  python ml_project.py
python build_report.py     # optional: regenerates Report.pdf (needs: pip install reportlab pillow)
```
Everything is seeded (`SEED = 42`), so the numbers are reproducible. Runtime: a few minutes (nested CV is the slow part).
Run all commands from the folder that contains the notebook.

## Datasets and licences
- **Breast Cancer Wisconsin (Diagnostic)** – UCI ML Repository (Wolberg, Street, Mangasarian, 1995), doi:10.24432/C5DW2B, licence CC BY 4.0. Loaded with `sklearn.datasets.load_breast_cancer`.
- **Palmer Penguins** – Gorman, Williams & Fraser (2014), PLoS ONE 9(3): e90081; Palmer Station LTER; licence CC0. CSV copy from https://github.com/mwaskom/seaborn-data.

## Methods
Logistic Regression (linear), Random Forest (tree ensemble), SVM with RBF kernel (kernel method). Same stratified 80/20 split,
same leakage-free preprocessing (imputation, one-hot, scaling inside a `Pipeline`), same tuning (5-fold CV, macro-F1),
metrics: accuracy, macro precision/recall/F1, confusion matrix; plus nested CV and learning curves.
