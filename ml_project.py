# %% [markdown]
# # AIN3101 – Machine Learning Course Project
# ## Comparing Logistic Regression, Random Forest and SVM on Two Classification Datasets
#
# **Task:** supervised multi-/binary classification.
# **Datasets:** (1) Breast Cancer Wisconsin (Diagnostic) – 569 rows, 30 numeric features, 2 classes;
# (2) Palmer Penguins – 344 rows, 6 mixed features (numeric + categorical + missing values), 3 classes.
# **Methods (3 different families):** Logistic Regression (linear), Random Forest (tree ensemble),
# SVM with RBF kernel (kernel / margin-based).
#
# The notebook runs end-to-end (`Run All`) and regenerates every number and figure used in the report.

# %%
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_validate, learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})

SEED = 42          # one seed for everything -> reproducible
TEST_SIZE = 0.20   # 80 % train / 20 % test, stratified, identical for all methods
ROOT = Path(".")
DATA, FIGS, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
for p in (DATA, FIGS, RES):
    p.mkdir(exist_ok=True)

COLORS = {"Logistic Regression": "#2E86AB", "Random Forest": "#3B8F4D", "SVM (RBF)": "#D1495B"}

# %% [markdown]
# ## 1. Datasets
# * **Breast Cancer Wisconsin (Diagnostic)** – UCI ML Repository (Wolberg et al., 1995), licence CC BY 4.0,
#   loaded through `sklearn.datasets.load_breast_cancer`. Features are computed from digitised images of
#   fine-needle aspirates; target = malignant / benign.
# * **Palmer Penguins** – Gorman, Williams & Fraser (2014), Palmer Station LTER, licence CC0 (public domain),
#   CSV copy from the `seaborn-data` repository. Target = species (Adelie / Chinstrap / Gentoo).

# %%
def load_breast_cancer_df():
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    df["diagnosis"] = df.pop("target").map({0: "malignant", 1: "benign"})
    df.to_csv(DATA / "breast_cancer_wisconsin.csv", index=False)
    return df, "diagnosis"


def load_penguins_df():
    path = DATA / "penguins.csv"
    if not path.exists():  # download once if the CSV is missing
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
        pd.read_csv(url).to_csv(path, index=False)
    return pd.read_csv(path), "species"


DATASETS = {
    "Breast Cancer": load_breast_cancer_df(),
    "Penguins": load_penguins_df(),
}
for name, (df, target) in DATASETS.items():
    print(f"{name}: {df.shape[0]} rows x {df.shape[1]-1} features | missing cells = {int(df.isna().sum().sum())}"
          f" | duplicates = {int(df.duplicated().sum())}")
    print(df[target].value_counts().to_dict(), "\n")

# %% [markdown]
# ## 2. Data preparation
# Cleaning is done **before** the split only for things that cannot leak information
# (dropping exact duplicates, rows with a missing label and rows in which *all* numeric measurements are
# missing – in Palmer Penguins there are 2 such empty records).
# Everything that *learns* from data (imputation, scaling, one-hot encoding) lives inside a scikit-learn
# `Pipeline`, so it is fitted on the training folds only → no data leakage.
#
# | Step | Numeric columns | Categorical columns |
# |---|---|---|
# | Missing values | median imputation | most-frequent imputation |
# | Encoding | – | one-hot |
# | Scaling | standardisation (z-score) | – |

# %%
def clean(df, target):
    df = df.drop_duplicates()
    df = df.dropna(subset=[target])
    feats = [c for c in df.columns if c != target]
    num_cols = df[feats].select_dtypes(include="number").columns.tolist()
    if num_cols:                                       # rows with no measurements at all carry no information
        df = df.dropna(subset=num_cols, how="all")
    X = df[feats].reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df[target])
    return X, y, list(le.classes_)


def make_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    transformers = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("sc", StandardScaler())]), num)]
    if cat:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat))
    return ColumnTransformer(transformers)

# %% [markdown]
# ## 3. Models and hyper-parameter grids
# All three models are tuned with the **same procedure**: 5-fold stratified cross-validation on the
# training set, optimising the macro-F1 score.

# %%
MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000, random_state=SEED),
        {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED),
        {"clf__n_estimators": [100, 300],
         "clf__max_depth": [3, 6, None],
         "clf__min_samples_leaf": [1, 3]}),
    "SVM (RBF)": (
        SVC(kernel="rbf", random_state=SEED),
        {"clf__C": [0.1, 1, 10, 100],
         "clf__gamma": ["scale", 0.001, 0.01, 0.1]}),
}
INNER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# %% [markdown]
# ## 4. Experiments
# For every dataset and every model we
# 1. tune on the training set (`GridSearchCV`),
# 2. evaluate the best model on the **same held-out test set** (accuracy, macro precision / recall / F1, confusion matrix),
# 3. run an additional **nested cross-validation** (2 × repeated 5-fold outer loop, 3-fold inner tuning loop)
#    on the full dataset, because a single small test set gives noisy estimates,
# 4. compute learning curves (train vs. validation score) for the bias/variance discussion.

# %%
results, fitted = {}, {}

for ds_name, (df, target) in DATASETS.items():
    X, y, classes = clean(df, target)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    pre = make_preprocessor(X_tr)
    info = {"n_rows": int(len(X)), "n_features": int(X.shape[1]), "classes": classes,
            "class_counts": {c: int((y == i).sum()) for i, c in enumerate(classes)},
            "raw_rows": int(len(df)), "missing_cells_raw": int(df.isna().sum().sum()),
            "missing_cells": int(X.isna().sum().sum()),
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "models": {}}
    fitted[ds_name] = {"X_tr": X_tr, "X_te": X_te, "y_tr": y_tr, "y_te": y_te, "classes": classes, "pre": pre}

    for m_name, (est, grid) in MODELS.items():
        pipe = Pipeline([("pre", clone(pre)), ("clf", clone(est))])

        # --- 1) tuning on the training set
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=INNER_CV, n_jobs=-1)
        t0 = time.time()
        gs.fit(X_tr, y_tr)
        fit_time = time.time() - t0
        best = gs.best_estimator_

        # --- 2) test-set evaluation (same split for every model)
        pred = best.predict(X_te)
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        pc_p, pc_r, pc_f, _ = precision_recall_fscore_support(y_te, pred, average=None, zero_division=0)
        entry = {
            "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
            "cv_f1_best": float(gs.best_score_),
            "train_accuracy": float(accuracy_score(y_tr, best.predict(X_tr))),
            "accuracy": float(accuracy_score(y_te, pred)),
            "precision": float(p), "recall": float(r), "f1": float(f),
            "per_class": {c: {"precision": float(pc_p[i]), "recall": float(pc_r[i]), "f1": float(pc_f[i])}
                          for i, c in enumerate(classes)},
            "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "grid_fit_time_s": float(fit_time),
        }

        # --- 3) nested CV on the full data (honest, lower-variance estimate)
        outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
        inner = GridSearchCV(pipe, grid, scoring="f1_macro",
                             cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=1)
        cv = cross_validate(inner, X, y, cv=outer, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=-1)
        entry.update({"nested_acc_mean": float(cv["test_acc"].mean()), "nested_acc_std": float(cv["test_acc"].std()),
                      "nested_f1_mean": float(cv["test_f1"].mean()), "nested_f1_std": float(cv["test_f1"].std())})

        # --- 4) learning curve on the training set
        sizes, tr_sc, va_sc = learning_curve(best, X_tr, y_tr, cv=INNER_CV, scoring="f1_macro",
                                             train_sizes=np.linspace(0.15, 1.0, 6), n_jobs=-1)
        entry["learning_curve"] = {"sizes": sizes.tolist(), "train": tr_sc.mean(1).tolist(),
                                   "val": va_sc.mean(1).tolist()}
        info["models"][m_name] = entry
        fitted[ds_name][m_name] = best
        print(f"[{ds_name:13s}] {m_name:20s} test acc={entry['accuracy']:.3f}  F1={entry['f1']:.3f} | "
              f"nested F1={entry['nested_f1_mean']:.3f}±{entry['nested_f1_std']:.3f} | {entry['best_params']}")
    results[ds_name] = info

# %% [markdown]
# ## 5. Results tables

# %%
rows = []
for ds, info in results.items():
    for m, e in info["models"].items():
        rows.append({"Dataset": ds, "Model": m, "Accuracy": e["accuracy"], "Precision": e["precision"],
                     "Recall": e["recall"], "F1": e["f1"], "Train acc.": e["train_accuracy"],
                     "Nested-CV F1": f"{e['nested_f1_mean']:.3f} ± {e['nested_f1_std']:.3f}",
                     "Best params": str(e["best_params"])})
summary = pd.DataFrame(rows)
summary.to_csv(RES / "summary_table.csv", index=False)
summary.round(3)

# %% [markdown]
# ## 6. Figures

# %%
# Fig. 1 – class distribution + 2-D PCA projection (visualisation only)
fig, axes = plt.subplots(2, 2, figsize=(9, 7))
for row, (ds, info) in enumerate(results.items()):
    d = fitted[ds]
    ax = axes[row, 0]
    ax.bar(info["class_counts"].keys(), info["class_counts"].values(), color="#4C72B0")
    ax.set_title(f"{ds}: class distribution"); ax.set_ylabel("samples")
    M = clone(d["pre"]).fit_transform(d["X_tr"])
    M = M.toarray() if hasattr(M, "toarray") else M
    Z = PCA(n_components=2, random_state=SEED).fit_transform(M)
    ax = axes[row, 1]
    for i, c in enumerate(d["classes"]):
        ax.scatter(Z[d["y_tr"] == i, 0], Z[d["y_tr"] == i, 1], s=14, alpha=.7, label=c)
    ax.set_title(f"{ds}: PCA projection (train)"); ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGS / "fig1_data_overview.png", bbox_inches="tight"); plt.show()

# %%
# Fig. 2 – metric comparison per dataset
metrics = ["accuracy", "precision", "recall", "f1"]
for k, ds in enumerate(results, start=1):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.26
    for j, m in enumerate(MODELS):
        vals = [results[ds]["models"][m][mt] for mt in metrics]
        bars = ax.bar(np.arange(len(metrics)) + (j - 1) * w, vals, w, label=m, color=COLORS[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    lo = min(results[ds]["models"][m][mt] for m in MODELS for mt in metrics)
    ax.set_ylim(max(0, lo - 0.08), 1.07)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 1.0001])
    ax.set_xticks(np.arange(len(metrics))); ax.set_xticklabels(["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"])
    ax.set_title(f"{ds} – test-set comparison"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=3, frameon=False)
    plt.tight_layout(); plt.savefig(FIGS / f"fig2_{k}_comparison_{ds.replace(' ', '_').lower()}.png", bbox_inches="tight"); plt.show()

# %%
# Fig. 3 – confusion matrices
for k, ds in enumerate(results, start=1):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    for ax, m in zip(axes, MODELS):
        cm = np.array(results[ds]["models"][m]["confusion_matrix"])
        ConfusionMatrixDisplay(cm, display_labels=results[ds]["classes"]).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                                xticks_rotation=30)
        ax.set_title(m, fontsize=10)
    fig.suptitle(f"{ds} – confusion matrices (test set)", y=1.04)
    plt.tight_layout(); plt.savefig(FIGS / f"fig3_{k}_confusion_{ds.replace(' ', '_').lower()}.png", bbox_inches="tight"); plt.show()

# %%
# Fig. 4 – learning curves (bias / variance diagnosis)
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey="row")
for r, ds in enumerate(results):
    for c, m in enumerate(MODELS):
        lc = results[ds]["models"][m]["learning_curve"]
        ax = axes[r, c]
        ax.plot(lc["sizes"], lc["train"], "o-", color="#444", label="training")
        ax.plot(lc["sizes"], lc["val"], "s-", color=COLORS[m], label="validation (5-fold)")
        ax.set_title(f"{ds} – {m}", fontsize=9); ax.set_xlabel("training samples")
        if c == 0:
            ax.set_ylabel("macro-F1")
        ax.legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig(FIGS / "fig4_learning_curves.png", bbox_inches="tight"); plt.show()

# %%
# Fig. 5 – nested-CV comparison (mean ± std)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
for ax, ds in zip(axes, results):
    means = [results[ds]["models"][m]["nested_f1_mean"] for m in MODELS]
    stds = [results[ds]["models"][m]["nested_f1_std"] for m in MODELS]
    ax.bar(list(MODELS), means, yerr=stds, capsize=4, color=[COLORS[m] for m in MODELS])
    ax.set_ylim(max(0, min(means) - 0.08), 1.02); ax.set_title(f"{ds} – nested-CV macro-F1")
    ax.tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(FIGS / "fig5_nested_cv.png", bbox_inches="tight"); plt.show()

# %%
# Fig. 6 – Random-Forest feature importances (interpretation)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, ds in zip(axes, results):
    best = fitted[ds]["Random Forest"]
    names = best.named_steps["pre"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(best.named_steps["clf"].feature_importances_, index=names).sort_values().tail(8)
    ax.barh(imp.index, imp.values, color=COLORS["Random Forest"]); ax.set_title(f"{ds} – RF top-8 importances")
    ax.tick_params(axis="y", labelsize=8)
plt.tight_layout(); plt.savefig(FIGS / "fig6_rf_importance.png", bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 7. Save all numbers (used by the report)

# %%
with open(RES / "results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved results/results.json, results/summary_table.csv and figures/*.png")
