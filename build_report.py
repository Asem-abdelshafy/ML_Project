"""Builds Report.pdf from results/results.json and figures/*.png (run after the notebook)."""
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(".")
R = json.load(open(ROOT / "results/results.json"))
BC, PG = R["Breast Cancer"], R["Penguins"]
MODELS = ["Logistic Regression", "Random Forest", "SVM (RBF)"]
f3 = lambda v: f"{v:.3f}"

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5, leading=13.8,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=13, leading=16, spaceBefore=9,
                    spaceAfter=4, alignment=0, textColor=colors.HexColor("#14365d"))
H2 = ParagraphStyle("h2", parent=H1, fontSize=11, leading=14, spaceBefore=5, spaceAfter=3)
CAP = ParagraphStyle("cap", parent=BODY, fontName="Times-Italic", fontSize=9.2, leading=11.5, alignment=TA_CENTER,
                     spaceAfter=7)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=TA_CENTER,
                       textColor=colors.HexColor("#14365d"), spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, alignment=TA_CENTER, fontSize=10.5, spaceAfter=2)
CELL = ParagraphStyle("cell", parent=BODY, fontName="Times-Roman", fontSize=9, leading=11, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Times-Bold")
REF = ParagraphStyle("ref", parent=BODY, fontSize=9.5, leading=12, leftIndent=14, firstLineIndent=-14, spaceAfter=2,
                     alignment=0)

P = lambda t, s=BODY: Paragraph(t, s)


def fig(name, width_cm, caption):
    path = ROOT / "figures" / name
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Spacer(1, 2), P(caption, CAP)])


def table(data, col_widths, caption, bold_best=None):
    rows = [[Paragraph(str(c), CELLB if i == 0 else CELL) for c in row] for i, row in enumerate(data)]
    t = Table(rows, colWidths=[w * cm for w in col_widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f3")),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#8a97a8")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    t.setStyle(TableStyle(st))
    return KeepTogether([P(caption, CAP), t, Spacer(1, 8)])


def results_table(info, caption):
    hdr = ["Model", "Accuracy", "Precision", "Recall", "F1", "Train acc.", "Nested-CV F1", "Tuning time (s)"]
    cols = {"accuracy": 1, "precision": 2, "recall": 3, "f1": 4}
    best = {k: max(info["models"][m][k] for m in MODELS) for k in cols}
    rows = [hdr]
    for m in MODELS:
        e = info["models"][m]
        row = [m]
        for k in cols:
            v = f3(e[k]); row.append(f"<b>{v}</b>" if abs(e[k] - best[k]) < 1e-12 else v)
        row.append(f3(e["train_accuracy"]))
        row.append(f"{e['nested_f1_mean']:.3f} ± {e['nested_f1_std']:.3f}")
        row.append(f"{e['grid_fit_time_s']:.1f}")
        rows.append(row)
    return table(rows, [3.1, 1.95, 1.8, 1.5, 1.2, 1.8, 2.8, 1.85], caption)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2 * cm, 1.2 * cm, "AIN3101 Machine Learning – Course Project – Badr University in Assiut")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


bc, pg = BC["models"], PG["models"]
S = []

# ------------------------------------------------------------------ title block
S += [P("Comparing Logistic Regression, Random Forest and Support Vector Machines<br/>on Two Classification Datasets: "
        "Breast Cancer Diagnosis and Penguin Species", TITLE),
      P("End-to-End Machine Learning Project – Course AIN3101, Fall 2026", SUB),
      P("School of Artificial Intelligence &amp; Data Management, Badr University in Assiut", SUB),
      P("<b>Team:</b> Asem Abdelshafi Mahran (2024036585) · Karim Shehab Abdelfadel", SUB),
      P("<b>Code (Google Colab):</b> <link href=\"https://colab.research.google.com/drive/1-AOqubFcG0WSJmjI3_hsKxMfLgZ11oab?usp=sharing\" color=\"#1a56b0\">https://colab.research.google.com/drive/1-AOqubFcG0WSJmjI3_hsKxMfLgZ11oab?usp=sharing</link>", SUB),
      Spacer(1, 6)]

S += [P("Abstract", H1),
      P("We build a complete supervised-learning pipeline and compare three model families – a linear model "
        "(Logistic Regression), a tree ensemble (Random Forest) and a kernel method (SVM with RBF kernel) – on two "
        "classification datasets: the Breast Cancer Wisconsin (Diagnostic) data (569 samples, 2 classes) and the Palmer "
        "Penguins data (344 samples, 3 classes). All models share the same stratified 80/20 split, the same "
        "leakage-free preprocessing and the same cross-validated tuning procedure, and are evaluated with accuracy, macro "
        "precision, recall and F1 and confusion matrices, plus a nested cross-validation as a lower-variance check. "
        f"On the held-out test sets the best models reach {f3(max(bc[m]['accuracy'] for m in MODELS))} accuracy "
        f"(Breast Cancer) and {f3(max(pg[m]['accuracy'] for m in MODELS))} (Penguins), but the differences between "
        "methods are of the same order as the fold-to-fold standard deviation of the nested-CV estimate, so we cannot "
        "claim that any method is clearly better. The three methods are practically equivalent on these data; the SVM is the most "
        "consistent choice for breast cancer and the simple Logistic Regression is a sufficient choice for penguins.")]

# ------------------------------------------------------------------ 1 Introduction
S += [P("1  Introduction", H1),
      P("Supervised classification is one of the most common uses of machine learning, and choosing a model is rarely "
        "obvious: linear models are fast and interpretable, tree ensembles capture non-linear interactions with little "
        "preprocessing, and kernel machines can learn smooth non-linear boundaries. The goal of this project is to "
        "<i>compare these model families fairly</i> on more than one dataset and to explain – not just report – the "
        "differences, in line with the course requirements."),
      P("<b>Problem definition.</b> The task is classification. For the first dataset the inputs are 30 numeric "
        "measurements of cell nuclei computed from digitised images of fine-needle aspirates of breast masses, and the "
        "target is the diagnosis (<i>malignant</i> or <i>benign</i>). Early and reliable diagnosis matters because a missed "
        "malignant case (false negative) delays treatment. For the second dataset the inputs are four body "
        "measurements (bill length, bill depth, flipper length, body mass) and two categorical variables (island, sex) of "
        "Antarctic penguins, and the target is the species (<i>Adelie</i>, <i>Chinstrap</i>, <i>Gentoo</i>). The two "
        "datasets were chosen to be complementary: the first is a clean, higher-dimensional binary problem with correlated "
        "features, the second is a small multi-class problem with missing values and categorical variables that exercises "
        "the data-preparation steps."),
      P("<b>Contributions.</b> (i) A leakage-free pipeline in which imputation, encoding and scaling are fitted on training "
        "data only; (ii) identical tuning and evaluation for all three methods; (iii) a nested cross-validation to show how "
        "much a single small test split can mislead; (iv) a bias/variance analysis based on learning curves.")]

# ------------------------------------------------------------------ 2 Methodology
S += [P("2  Methodology", H1), P("2.1  Datasets", H2),
      P("Table 1 summarises the datasets. Both are open, documented and contain hundreds of rows. The full CSV files "
        "are included in the <font face='Courier'>data/</font> folder of the submission.")]
S += [table([["", "Breast Cancer Wisconsin (Diagnostic)", "Palmer Penguins"],
             ["Source", "UCI ML Repository (Wolberg et al., 1995); loaded via scikit-learn", "Gorman et al. (2014), Palmer Station LTER; CSV from the seaborn-data repository"],
             ["Licence", "CC BY 4.0", "CC0 1.0 (public domain)"],
             ["Rows × features (used)", f"{BC['n_rows']} × {BC['n_features']} (all numeric)", f"{PG['n_rows']} × {PG['n_features']} (4 numeric, 2 categorical); {PG['raw_rows']} raw rows"],
             ["Classes (counts)", ", ".join(f"{k} {v}" for k, v in BC["class_counts"].items()), ", ".join(f"{k} {v}" for k, v in PG["class_counts"].items())],
             ["Missing cells (raw → after cleaning)", f"{BC['missing_cells_raw']} → {BC['missing_cells']}", f"{PG['missing_cells_raw']} → {PG['missing_cells']} (all in <i>sex</i>)"],
             ["Train / test", f"{BC['n_train']} / {BC['n_test']}", f"{PG['n_train']} / {PG['n_test']}"]],
            [3.0, 7.2, 6.8], "Table 1. Datasets used in this study.")]

S += [P("2.2  Data preparation", H2),
      P("Exact duplicates, rows with a missing label and rows in which <i>all</i> features are missing were removed "
        "(this removed the 2 penguin records that contain no measurements at all). Everything that learns parameters from "
        "data lives inside a scikit-learn <i>Pipeline</i> and is therefore fitted on the training folds only, which prevents "
        "data leakage: numeric missing values are imputed with the median, categorical ones with the most frequent value; "
        "categorical variables are one-hot encoded; numeric variables are standardised (z-score). The same preprocessing "
        "is used for all three models (it is not required by the Random Forest, but using it for every model keeps the "
        "comparison fair). Data were split once, stratified by class, into 80 % training and 20 % test data with a fixed "
        "random seed (42); the test set was never used for tuning. Figure 1 shows the class distributions and a 2-D PCA "
        "projection of the training data (for visualisation only).")]
S += [fig("fig1_data_overview.png", 12.2, "Figure 1. Class distribution (left) and 2-D PCA projection of the standardised training data (right) for both datasets.")]

S += [P("2.3  Methods", H2),
      P("<b>Logistic Regression</b> (linear family) models the log-odds of each class as a linear function of the features "
        "and is trained by minimising the L2-regularised cross-entropy; the inverse regularisation strength <i>C</i> "
        "controls the bias/variance trade-off (small <i>C</i> = strong regularisation, higher bias). "
        "<b>Random Forest</b> (Breiman, 2001; ensemble of trees) averages many decision trees trained on bootstrap samples "
        "with random feature subsets, which reduces the variance of a single deep tree; we tune the number of trees, the "
        "maximum depth and the minimum leaf size. <b>SVM with RBF kernel</b> (Cortes &amp; Vapnik, 1995; kernel / "
        "maximum-margin family) finds a maximum-margin boundary in an implicit feature space; <i>C</i> penalises margin "
        "violations and <i>gamma</i> sets the width of the kernel (large <i>gamma</i> = more flexible, higher variance). "
        "The three models learn in genuinely different ways: a global linear boundary, an axis-aligned piecewise-constant "
        "partition averaged over trees, and a smooth kernel-based boundary defined by support vectors.")]

S += [table([["Model", "Tuned grid", "Best (Breast Cancer)", "Best (Penguins)"],
             ["Logistic Regression", "C ∈ {0.01, 0.1, 1, 10, 100}", str(bc[MODELS[0]]["best_params"]), str(pg[MODELS[0]]["best_params"])],
             ["Random Forest", "n_estimators ∈ {100, 300}; max_depth ∈ {3, 6, None}; min_samples_leaf ∈ {1, 3}",
              str(bc[MODELS[1]]["best_params"]), str(pg[MODELS[1]]["best_params"])],
             ["SVM (RBF)", "C ∈ {0.1, 1, 10, 100}; gamma ∈ {scale, 0.001, 0.01, 0.1}", str(bc[MODELS[2]]["best_params"]), str(pg[MODELS[2]]["best_params"])]],
            [3.1, 5.6, 4.2, 4.1], "Table 2. Hyper-parameter grids and the values selected by 5-fold cross-validation (macro-F1).")]

S += [P("2.4  Experimental setup and evaluation metrics", H2),
      P("Hyper-parameters were chosen with <i>GridSearchCV</i> (5-fold stratified CV on the training set, scoring = macro-F1) "
        "with the same folds for all models. The tuned model was then evaluated once on the test set with accuracy, macro "
        "precision, macro recall, macro F1 and the confusion matrix. Macro averaging gives each class equal weight, which "
        "matters for the imbalanced classes (e.g. " + f"{PG['class_counts']['Chinstrap']} Chinstrap penguins versus {PG['class_counts']['Adelie']} Adelie" + "). Because a test set of 69 or "
        "114 samples is small – one sample changes accuracy by 1.4 or 0.9 percentage points – we added a <b>nested "
        "cross-validation</b> (outer loop: 5-fold repeated twice = 10 folds on the full data; inner loop: 3-fold tuning), "
        "which gives an almost unbiased estimate of the whole tune-and-fit procedure (Cawley &amp; Talbot, 2010). Finally, "
        "learning curves (training and validation macro-F1 versus training-set size) were computed to diagnose "
        "bias and variance. All experiments use Python 3, scikit-learn (Pedregosa et al., 2011), pandas, NumPy and "
        "matplotlib; the complete, runnable code is in the notebook <font face='Courier'>ML_Project.ipynb</font>, which can also be opened and run in Google Colab: "
        "<link href=\"https://colab.research.google.com/drive/1-AOqubFcG0WSJmjI3_hsKxMfLgZ11oab?usp=sharing\" color=\"#1a56b0\">Colab notebook</link>.")]

# ------------------------------------------------------------------ 3 Results
S += [P("3  Results", H1), P("3.1  Breast Cancer Wisconsin", H2),
      P("Table 3 and Figure 2 give the test-set results. Random Forest and SVM obtain the same scores (accuracy "
        f"{f3(bc[MODELS[1]]['accuracy'])}, macro-F1 {f3(bc[MODELS[1]]['f1'])}), and Logistic Regression is one test sample "
        f"behind (accuracy {f3(bc[MODELS[0]]['accuracy'])}). The confusion matrices (Figure 3) show that all three models "
        "miss the same number of malignant tumours (3 of 42, malignant recall 0.929); Random Forest and SVM raise no false "
        "alarm, whereas Logistic Regression has one false positive.")]
S += [results_table(BC, "Table 3. Breast Cancer – test-set metrics (macro-averaged), training accuracy, nested-CV macro-F1 (mean ± std over 10 folds) and tuning time. Best test value per column in bold.")]
S += [fig("fig2_1_comparison_breast_cancer.png", 11.0, "Figure 2. Breast Cancer – comparison of the three methods on the test set."),
      fig("fig3_1_confusion_breast_cancer.png", 14.0, "Figure 3. Breast Cancer – confusion matrices on the test set (114 samples).")]

S += [P("3.2  Palmer Penguins", H2),
      P("On the penguin data (Table 4, Figures 4 and 5) all three tuned models classify every one of the 69 test penguins "
        "correctly: accuracy, macro precision, recall and F1 are all 1.000 and the confusion matrices are diagonal. The test set is "
        "therefore <i>saturated</i> – it cannot rank the methods – and the only information about their relative quality comes "
        "from the cross-validated scores (inner-CV macro-F1 of the selected models: "
        f"{pg[MODELS[0]]['cv_f1_best']:.3f} for Logistic Regression, {pg[MODELS[1]]['cv_f1_best']:.3f} for Random Forest, "
        f"{pg[MODELS[2]]['cv_f1_best']:.3f} for SVM) and from the nested CV in Section 3.3.")]
S += [results_table(PG, "Table 4. Palmer Penguins – test-set metrics (macro-averaged), training accuracy, nested-CV macro-F1 and tuning time. Best test value per column in bold."),
      fig("fig2_2_comparison_penguins.png", 11.0, "Figure 4. Penguins – comparison of the three methods on the test set."),
      fig("fig3_2_confusion_penguins.png", 14.0, "Figure 5. Penguins – confusion matrices on the test set (69 samples).")]

S += [P("3.3  Nested cross-validation", H2),
      P("On Breast Cancer the ranking on the single test split is not the ranking under nested CV (Figure 6), and on Penguins the test split does not rank the models at all. For Breast Cancer the nested-CV "
        f"macro-F1 is {bc[MODELS[2]]['nested_f1_mean']:.3f} (SVM), {bc[MODELS[0]]['nested_f1_mean']:.3f} (Logistic Regression) "
        f"and {bc[MODELS[1]]['nested_f1_mean']:.3f} (Random Forest), with standard deviations of 0.015–0.017. For Penguins the "
        f"values are {pg[MODELS[0]]['nested_f1_mean']:.3f} (Logistic Regression), {pg[MODELS[2]]['nested_f1_mean']:.3f} (SVM) and "
        f"{pg[MODELS[1]]['nested_f1_mean']:.3f} (Random Forest), with standard deviations of "
        f"{min(pg[m]['nested_f1_std'] for m in MODELS):.3f}–{max(pg[m]['nested_f1_std'] for m in MODELS):.3f}."),
      fig("fig5_nested_cv.png", 12.5, "Figure 6. Nested-CV macro-F1 (mean ± standard deviation over 10 outer folds).")]

# ------------------------------------------------------------------ 4 Discussion
gap = lambda e: e["learning_curve"]["train"][-1] - e["learning_curve"]["val"][-1]
S += [P("4  Technical Discussion", H1), P("4.1  Which method won, and how sure can we be?", H2),
      P("<b>Breast Cancer.</b> On the test split Random Forest and SVM tie for first place and Logistic Regression follows by "
        "one sample (0.9 percentage points), whereas the nested CV ranks SVM first, Logistic Regression second and Random "
        "Forest last. The SVM is the only method that is first (or tied for first) under <i>both</i> protocols, so we regard it "
        "as the best overall choice. Nevertheless, all gaps are of the order of one standard deviation (≈ 0.015), so "
        "<b>we cannot claim that any method is better than another</b> (no formal significance test was run). A plausible reason why SVM and Logistic Regression are "
        "competitive is that the 30 features are strongly correlated and the two classes are largely separated along the "
        "first principal component, with a limited overlap region (Figure 1); in such a setting a smooth, regularised "
        "boundary generalises well from 455 training samples, while a forest of axis-aligned splits needs more data to "
        "approximate a boundary that is oblique in feature space (this explanation is consistent with the learning curves "
        "in Section 4.2 but was not tested separately)."),
      P("<b>Penguins.</b> All three models are perfect on the test set, so the test split gives a three-way tie. Under nested CV "
        f"Logistic Regression is first ({pg[MODELS[0]]['nested_f1_mean']:.3f}), followed by SVM ({pg[MODELS[2]]['nested_f1_mean']:.3f}) and "
        f"Random Forest ({pg[MODELS[1]]['nested_f1_mean']:.3f}); the spread of 0.007 is smaller than the fold-to-fold standard deviation "
        "(0.012–0.016), so the methods are equivalent for practical purposes. Figure 1 shows why the problem is easy: Gentoo "
        "penguins are clearly separated from the other two species, and although Adelie and Chinstrap overlap in the first two "
        "principal components they are separated by the remaining measurements and by the island, which the Random Forest "
        "also ranks as informative (Figure 8). By parsimony, and because it is also first in nested CV, we would deploy the "
        "simplest model, Logistic Regression."),
      P("<b>Lesson.</b> A single 20 % test split of a few hundred samples cannot separate models whose true performance differs by "
        "about one percentage point: on Penguins it is saturated (3 × 100 %), and on Breast Cancer its ranking differs from "
        "the nested-CV ranking. Conclusions about a 'winner' therefore need repeated or nested cross-validation, "
        "and even then the differences here remain small.")]

S += [P("4.2  Bias, variance and over-fitting", H2),
      P(f"Figure 7 plots the learning curves. The Random Forest has a training F1 of ≈ 1.00 for every training-set size on both "
        f"datasets while its validation F1 is lower (gap at the full training size: {gap(bc[MODELS[1]]):.3f} on Breast Cancer and "
        f"{gap(pg[MODELS[1]]):.3f} on Penguins), the signature of <b>low bias but comparatively high variance</b>: the "
        f"trees memorise the training data (training accuracy {f3(bc[MODELS[1]]['train_accuracy'])} and "
        f"{f3(pg[MODELS[1]]['train_accuracy'])}) and the validation curve is still rising, so more data would help. "
        f"Logistic Regression has a smaller gap on Breast Cancer ({gap(bc[MODELS[0]]):.3f}) and its validation curve flattens "
        f"at ≈ 0.97: it is limited more by its linear <b>bias</b> than by variance, and the strong regularisation selected "
        f"(<i>C</i> = {bc[MODELS[0]]['best_params']['C']}) keeps variance low. The tuned SVM sits in between "
        f"(gap {gap(bc[MODELS[2]]):.3f}); its flexibility is controlled by <i>C</i> and <i>gamma</i>, and "
        f"on Penguins the training and validation curves almost coincide (gap {gap(pg[MODELS[2]]):.3f}), i.e. there is neither "
        f"noticeable over- nor under-fitting. No model under-fits badly: all training scores are above 0.98."),
      fig("fig4_learning_curves.png", 15.2, "Figure 7. Learning curves (macro-F1, 5-fold CV on the training set) for the tuned models.")]

S += [P("4.3  Trade-offs", H2),
      P(f"<b>Cost.</b> Tuning the Random Forest took {bc[MODELS[1]]['grid_fit_time_s']:.1f} s on Breast Cancer, versus "
        f"{bc[MODELS[0]]['grid_fit_time_s']:.1f} s for Logistic Regression and {bc[MODELS[2]]['grid_fit_time_s']:.1f} s for the "
        "SVM (Tables 3–4), roughly an order of magnitude more, for no reliable accuracy gain. "
        "<b>Interpretability.</b> Logistic Regression coefficients give a direction and size for each (standardised) feature; "
        "the forest offers feature importances (Figure 8), which point to the nuclear size/shape measurements "
        "(radius, perimeter, area, concavity) for breast cancer and to the bill and flipper measurements (and the island) for penguins, but they "
        "do not give a direction of effect; the RBF-SVM is the least interpretable. "
        "<b>Preprocessing sensitivity.</b> Logistic Regression and SVM depend on feature scaling, the forest does not. "
        "<b>Error costs.</b> In the medical task the errors are not symmetric: all three models miss 3 of 42 malignant tumours "
        "(Figure 3), which would be the more serious error. Accuracy alone would hide this, which is why we report recall and the "
        "confusion matrix; in practice one would lower the decision threshold to trade some precision for higher recall."),
      fig("fig6_rf_importance.png", 14.0, "Figure 8. Top-8 Random-Forest feature importances for both datasets.")]

S += [P("4.4  Limitations", H2),
      P("(1) Both datasets are small and the penguin task is nearly trivial, so a ceiling effect limits what can be learned "
        "about model differences. (2) Differences between models are below the resolution of our evaluation; we did not run "
        "formal significance tests (e.g. a corrected paired t-test), and the nested CV uses only 10 folds. (3) The hyper-parameter "
        "grids are small and the same for all datasets; a wider or randomised search may change the ranking slightly. (4) We "
        "used default decision thresholds and did not calibrate probabilities. (5) The breast-cancer features come from a "
        "single study; the models are <i>not</i> clinically validated and the results may not transfer to other "
        "hospitals, imaging devices or populations. (6) Only three model families were compared; e.g. gradient boosting or a "
        "neural network may behave differently.")]

# ------------------------------------------------------------------ 5 Conclusion
S += [P("5  Conclusion", H1),
      P("We compared Logistic Regression, Random Forest and RBF-SVM on two classification datasets with an identical "
        "split, preprocessing and tuning protocol. All methods reach about 96–100 % accuracy. On Breast Cancer the SVM is the "
        "most consistent method (tied-best on the test set, best in nested CV), while on Penguins all three methods are "
        "perfect on the test set and practically indistinguishable in nested CV, so the simplest, Logistic Regression, is sufficient. The Random Forest shows the largest "
        "train/validation gap (higher variance) and by far the highest tuning cost. The main methodological lesson is that "
        "on small datasets a single test split is too noisy to declare a winner: repeated/nested cross-validation and "
        "learning curves are needed to interpret small differences. Future work: statistical significance tests, "
        "threshold tuning for recall in the medical task, more model families and larger, more difficult datasets.")]

S += [P("References", H1)]
for ref in [
    "[1] F. Pedregosa et al. Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research</i>, 12:2825–2830, 2011.",
    "[2] W. H. Wolberg, W. N. Street, O. L. Mangasarian. Breast Cancer Wisconsin (Diagnostic) Data Set. UCI Machine Learning Repository, 1995. doi:10.24432/C5DW2B. Licence CC BY 4.0.",
    "[3] K. B. Gorman, T. D. Williams, W. R. Fraser. Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus <i>Pygoscelis</i>). <i>PLoS ONE</i>, 9(3):e90081, 2014.",
    "[4] A. M. Horst, A. P. Hill, K. B. Gorman. palmerpenguins: Palmer Archipelago (Antarctica) penguin data. doi:10.5281/zenodo.3960218, 2020. Licence CC0. CSV copy used: github.com/mwaskom/seaborn-data.",
    "[5] L. Breiman. Random forests. <i>Machine Learning</i>, 45(1):5–32, 2001.",
    "[6] C. Cortes, V. Vapnik. Support-vector networks. <i>Machine Learning</i>, 20(3):273–297, 1995.",
    "[7] G. C. Cawley, N. L. C. Talbot. On over-fitting in model selection and subsequent selection bias in performance evaluation. <i>Journal of Machine Learning Research</i>, 11:2079–2107, 2010.",
    "[8] T. Hastie, R. Tibshirani, J. Friedman. <i>The Elements of Statistical Learning</i>, 2nd ed. Springer, 2009."]:
    S.append(P(ref, REF))

doc = SimpleDocTemplate("Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                        bottomMargin=2 * cm, title="AIN3101 Course Project Report", author="Asem Abdelshafi Mahran, Karim Shehab Abdelfadel")
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("Report.pdf written")
