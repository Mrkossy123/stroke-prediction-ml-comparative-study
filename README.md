# Stroke Prediction with Machine Learning: A Comparative Study

> Undergraduate thesis project on **stroke risk prediction** using machine learning on the **Kaggle Stroke Prediction Dataset**, with emphasis on **missing-value handling**, **class-imbalance mitigation**, and **comparative evaluation** of **Logistic Regression**, **XGBoost**, and **LightGBM** in **Jupyter Notebook**.

## Overview

This repository contains the code, report, and presentation of an undergraduate thesis focused on the prediction of **stroke occurrence** using machine learning techniques applied to the **Kaggle Stroke Prediction Dataset**. The project studies how data preprocessing choices and imbalance-handling strategies influence predictive performance in a highly imbalanced medical dataset.

The central idea of the work is that this is not treated as a naive binary classification exercise only, but as a **risk scoring problem**, where ranking ability and robustness across repeated experiments are especially important.

The study investigates:

- the effect of **missing values** in the `bmi` feature,
- the impact of **severe class imbalance** in the target variable `stroke`,
- the comparative behavior of multiple machine learning models,
- the predictive value of **single features**, **pairs of features**, and **triplets of features**,
- and an additional **exploratory K-Means clustering analysis** as a complementary unsupervised perspective.

---

## Academic Context

**Title:** *Analysis and Optimization of Machine Learning Models for Stroke Prediction: A Comparative Study of Algorithms and Class-Balancing Techniques*  
**Author:** Konstantinos-Andrianos Kossyvakis  
**Department:** Department of Computer Science & Engineering, University of Ioannina  
**Supervisor:** Konstantinos Blekas  
**Type:** Undergraduate Thesis  
**Year:** 2025

---

## Research Goals

The main goals of this thesis project are:

1. **Stroke prediction** using machine learning models on structured tabular health-related data.
2. **Identification of the most informative risk indicators** associated with stroke.
3. **Systematic handling of missing values**, especially in the `bmi` variable.
4. **Mitigation of class imbalance** in the `stroke` target.
5. **Robust comparison of algorithms** under different preprocessing and resampling scenarios.
6. **Interpretation of performance trends** across univariate, bivariate, and trivariate predictive settings.

---

## Dataset

This project uses the **Stroke Prediction Dataset** available on Kaggle.

### Dataset summary

- **Total records:** 5,110 patients
- **Target variable:** `stroke`
  - `0` = no stroke
  - `1` = stroke
- **Missing values:** 201 missing entries in `bmi` (~3.9% of the dataset)
- **Class distribution:**
  - 4,861 instances of `stroke = 0` (~95.1%)
  - 249 instances of `stroke = 1` (~4.9%)

### Feature categories

**Demographic features**
- `gender`
- `age`
- `ever_married`
- `Residence_type`

**Clinical features**
- `hypertension`
- `heart_disease`
- `avg_glucose_level`
- `bmi`

**Lifestyle / social features**
- `smoking_status`
- `work_type`

**Identifier**
- `id` (removed during preprocessing because it has no predictive value)

---

## Why This Problem Is Challenging

Stroke prediction is difficult because:

- the phenomenon is **multifactorial**,
- the relationships among variables are often **non-linear**,
- the dataset is **highly imbalanced**,
- and the medically important class (`stroke = 1`) is the minority class.

As a result, a model may achieve deceptively high accuracy by predicting mostly the majority class, while still failing to detect true stroke cases. For this reason, the project emphasizes **ranking-oriented** and **robust** evaluation rather than raw accuracy alone.

---

## Project Methodology

## 1. Data Cleaning and Preprocessing

A structured preprocessing pipeline is applied before model training.

### 1.1 Removal of non-informative fields
- The `id` column is removed because it acts only as a unique identifier and does not contribute predictive information.

### 1.2 Outlier analysis
Outliers were analyzed using robust statistical techniques:
- **Interquartile Range (IQR)**
- **Robust z-score / MAD-based analysis**

Main findings:
- Outliers were mainly observed in:
  - `avg_glucose_level` (~11–12%)
  - `bmi` (~1–2%)
- These values were **not removed**, because they were considered **clinically plausible** rather than data-entry errors.
- Instead of deletion, the study retains these values in order to avoid information loss and preserve clinically meaningful variation.

### 1.3 Encoding strategy
The encoding process is model-specific:

- **Logistic Regression**
  - One-Hot Encoding for categorical variables
  - Scaling for continuous variables

- **XGBoost / LightGBM**
  - Categorical handling compatible with tree-based models
  - Label-style categorical preparation / categorical dtype support depending on implementation

### 1.4 Leakage prevention
A critical rule in the workflow is that **encoding, scaling, imputation, and resampling are fit only on the training data**, in order to avoid **data leakage**.

---

## 2. Missing-Value Handling

Missing values appear only in the `bmi` field. The thesis compares three strategies:

### 2.1 Deletion
Rows with missing `bmi` values are removed.

**Advantages**
- does not inject artificial values
- keeps only observed patient measurements

**Disadvantages**
- reduces dataset size
- may worsen class imbalance
- may discard potentially useful information

### 2.2 Mean Imputation
Missing `bmi` values are replaced with the mean BMI value.

**Advantages**
- simple and fast baseline strategy
- preserves the number of observations

**Disadvantages**
- reduces variance
- may oversmooth the BMI distribution

### 2.3 KNN Imputation
Missing `bmi` values are estimated using the **K-nearest neighbors** approach (`K = 5`).

**Advantages**
- uses information from similar observations
- better preserves variation than simple global imputation

**Disadvantages**
- computationally heavier
- sensitive to scaling and neighborhood definition

---

## 3. Correlation and Multicollinearity Analysis

The thesis also examines linear dependencies among variables using **correlation heatmaps**.

### Motivation
Strong collinearity can affect:
- coefficient stability,
- interpretability,
- and the behavior of linear models.

### Approach
Correlation heatmaps were generated for multiple dataset variants:
- original dataset,
- mean-imputed dataset,
- KNN-imputed dataset,
- deletion-based dataset.

### Main conclusion
No strong linear multicollinearity pattern dominates the dataset structure. This suggests that stroke prediction in this setting is not driven by simple linear relationships only, which supports the use of more flexible machine learning models capable of capturing **interactions** and **non-linear structure**.

---

## 4. Class-Imbalance Handling

The dataset exhibits severe imbalance in the target variable, so two major strategies were studied.

### 4.1 SMOTE-family oversampling
Oversampling is applied **only to the training set**.

Different variants are used depending on feature types:

- **SMOTE**: continuous numerical features
- **SMOTENC**: mixed numerical + categorical features
- **SMOTEN**: categorical features only

In rare cases where the minority class is too small for the intended neighborhood-based oversampling procedure, a simpler oversampling fallback may be used.

### 4.2 Balanced Subsampling
An alternative approach is to create balanced datasets by:
- randomly undersampling the majority class,
- matching it with the minority class,
- and repeating the procedure many times.

This strategy aims to reduce imbalance explicitly, but it may also remove useful information from the majority class.

---

## 5. Experimental Design

The experimental design is one of the core strengths of the project.

Each experiment is defined by a combination of:

- **Missing-value strategy**
  - Deletion
  - Mean Imputation
  - KNN Imputation

- **Imbalance strategy**
  - SMOTE-family oversampling
  - Balanced Subsampling

- **Algorithm**
  - Logistic Regression
  - XGBoost
  - LightGBM

### Feature-combination hierarchy
The study evaluates models at three levels:

1. **Univariate models**  
   One feature at a time

2. **Bivariate models**  
   Pairs of features

3. **Trivariate models**  
   Triplets of features

This design makes it possible to study:
- the standalone predictive value of each feature,
- pairwise synergy,
- and more informative multi-factor risk profiles.

---

## 6. Algorithms Used

### Logistic Regression
- baseline linear classification model
- interpretable and widely used in medical prediction settings
- useful as a transparent reference point

### XGBoost
- gradient boosting on decision trees
- strong performance on structured/tabular data
- capable of learning complex patterns and interactions

### LightGBM
- efficient gradient boosting framework
- optimized for speed and high performance on tabular data
- especially effective in capturing non-linear structure and feature interactions

---

## 7. Evaluation Protocol

Because the dataset is imbalanced and performance may vary depending on random partitioning, the thesis emphasizes **repeated experimentation** and **robust summaries**.

### 7.1 Repeated runs
Performance is summarized across **100 repeated runs**.

### 7.2 Oversampling protocol
For the SMOTE-family setting:
- data are split using **stratified train/test splits**
- oversampling is applied **only on the training set**
- evaluation is performed on the untouched test set

### 7.3 Balanced subsampling protocol
For the balanced subsampling setting:
- balanced samples are created repeatedly
- the process is repeated **100 times**
- each balanced sample is evaluated using **Stratified K-Fold Cross-Validation**
- the presentation reports **K = 4 folds**

### 7.4 Metrics
The thesis uses:

- **Median Accuracy**
- **Median ROC-AUC**
- **Confusion Matrix**
- a custom composite metric:

\[
\text{Score} = 0.4 \cdot \text{Median(Accuracy)} + 0.6 \cdot \text{Median(AUC)}
\]

The larger weight on AUC reflects the scoring-oriented nature of the problem and the need to assess ranking/discrimination quality under strong class imbalance.

---

## Main Results

## 1. Best Univariate Indicators

Top-5 single-feature indicators by best overall Score:

1. **Age** — **0.8047**  
   Best setting: **LightGBM + Deletion + SMOTE**

2. **heart_disease** — **0.7135**

3. **hypertension** — **0.7129**

4. **avg_glucose_level** — **0.6903**

5. **bmi** — **0.6506**

### Interpretation
`age` emerges as the strongest individual predictor by a substantial margin. The remaining top indicators reflect:
- cardiovascular burden,
- metabolic risk,
- and body composition.

---

## 2. Best Bivariate Combinations

Top-5 two-feature combinations by best overall Score:

1. **Age + smoking_status** — **0.8349**  
   Best setting: **LightGBM + Deletion + SMOTENC**

2. **Age + bmi** — **0.8311**

3. **Age + avg_glucose_level** — **0.8302**

4. **Age + work_type** — **0.8242**

5. **Age + heart_disease** — **0.8152**

### Interpretation
The best two-feature models consistently build around **Age**, which acts as the central axis of predictive performance. Adding a second feature improves performance when that feature captures:
- behavior (`smoking_status`),
- metabolic burden (`bmi`, `avg_glucose_level`),
- occupational / social patterns (`work_type`),
- or cardiovascular history (`heart_disease`).

---

## 3. Best Trivariate Combinations

Top-5 three-feature combinations by best overall Score:

1. **Age + heart_disease + smoking_status** — **0.8406**  
   Best setting: **LightGBM + Deletion + SMOTENC**

2. **Age + work_type + avg_glucose_level** — **0.8402**

3. **Age + avg_glucose_level + bmi** — **0.8395**

4. **Age + ever_married + smoking_status** — **0.8380**

5. **Age + bmi + smoking_status** — **0.8376**

### Interpretation
The best three-feature combinations combine:
- a strong demographic anchor (**Age**),
- a clinical or metabolic risk factor,
- and a behavioral or social feature.

This supports the idea that stroke risk in the dataset is captured more effectively when multiple complementary dimensions are considered together.

---

## 4. Cross-Scenario Conclusions

Across the experiments, the main takeaways are:

### LightGBM is the strongest model overall
LightGBM achieves the highest Scores most consistently, especially in **bivariate** and **trivariate** scenarios.

### XGBoost is also very strong
XGBoost performs competitively but appears more sensitive to preprocessing choices and parameter settings.

### Logistic Regression is a meaningful baseline
Logistic Regression remains useful, especially in simpler or cleaner setups, but it is generally outperformed in more complex feature combinations.

### SMOTE-family methods are usually preferable
The best-performing settings often use **SMOTE** or **SMOTENC**, suggesting that synthetic oversampling is generally more effective than aggressively discarding majority-class samples.

### Balanced Subsampling is informative but often weaker
Balanced subsampling provides a useful comparison baseline, but it tends to produce lower Scores in top-performing scenarios, likely because of information loss from undersampling the majority class.

### Deletion is often the strongest missing-value strategy
In the best-performing scenarios, **Deletion** appears frequently as the most successful strategy. This suggests that, for this dataset and experimental setup, removing rows with missing BMI can be a competitive and sometimes preferable option.

---

## Exploratory Unsupervised Analysis: K-Means

In addition to the supervised modeling experiments, the thesis also includes an exploratory **K-Means clustering** analysis.

### Purpose
The goal of this section is not to replace the supervised analysis, but to provide a complementary unsupervised view of the data structure after different missing-value treatments.

### Dataset variants examined
- Mean Imputation
- Deletion
- KNN Imputation

### Main takeaway
The clustering results indicate that the choice of missing-value strategy does not dramatically change the overall clustering behavior in the examined space, while **Age** remains the dominant organizing dimension. In the thesis, this section is treated mainly as a descriptive and exploratory complement to the predictive analysis.

---

## Repository Structure

A suggested repository structure is shown below. You can adapt filenames and folders to your actual project files.

```text
stroke-prediction-ml-comparative-study/
│
├── notebooks/
│   ├── stroke_prediction_analysis.ipynb
│   ├── preprocessing_and_eda.ipynb
│   ├── imbalance_experiments.ipynb
│   └── kmeans_exploratory_analysis.ipynb
│
├── data/
│   ├── raw/
│   │   └── healthcare-dataset-stroke-data.csv
│   └── processed/
│
├── reports/
│   └── Diplomatic_Report_KOSSYVAKIS.pdf
│
├── presentation/
│   └── DiplomaticPresentation.pptx
│
├── images/
│   ├── heatmaps/
│   ├── boxplots/
│   ├── barplots/
│   └── confusion_matrices/
│
├── requirements.txt
├── README.md
└── .gitignore
```

If your project currently exists as a single notebook, that is perfectly fine. You can start with a simpler structure and refactor later.

---

## Technologies and Libraries

This project is implemented in **Python** and developed primarily in **Jupyter Notebook**.

Typical libraries used in this kind of workflow include:

- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `imbalanced-learn`
- `xgboost`
- `lightgbm`

If you also generated visualizations such as heatmaps and styled plots, your notebook may additionally use libraries such as `seaborn`.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/stroke-prediction-ml-comparative-study.git
cd stroke-prediction-ml-comparative-study
```

Create and activate a virtual environment:

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

If you do not yet have a `requirements.txt`, you can generate one later with:

```bash
pip freeze > requirements.txt
```

---

## How to Run

If the project is notebook-based, launch Jupyter:

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

Then open the notebook(s) and execute the cells in order.

A typical workflow is:

1. load the dataset,
2. perform data cleaning and preprocessing,
3. choose a missing-value strategy,
4. choose an imbalance-handling strategy,
5. train the selected model,
6. evaluate it across repeated runs,
7. compare results using Median Accuracy, Median AUC, the composite Score, and confusion matrices.

---

## Reproducibility Notes

This project relies heavily on repeated experimental evaluation. To reproduce results more reliably:

- keep the same random seeds / random state logic used in the notebook,
- preserve the same train/test and cross-validation design,
- avoid fitting preprocessing steps on the full dataset,
- ensure that oversampling is performed **only on training data**,
- confirm that categorical preprocessing matches the model family,
- use the same feature-combination logic for univariate, bivariate, and trivariate experiments.

Because notebook-based workflows can evolve over time, minor differences may appear if code cells are edited, reordered, or rerun with different random seeds.

---

## Key Contributions of This Repository

This repository contributes:

- a **comparative ML study** for stroke prediction on a public dataset,
- a structured analysis of **missing-value handling**,
- a comparison of **oversampling vs balanced subsampling**,
- a hierarchical study of **1-feature, 2-feature, and 3-feature models**,
- robust performance aggregation using **repeated runs**,
- and a practical example of machine learning experimentation in a medically relevant but imbalanced tabular setting.

---

## Limitations

This project should be interpreted with the appropriate research limitations in mind:

- It is based on a **public Kaggle dataset**, not on a validated clinical deployment pipeline.
- The target class is **highly imbalanced**, which makes evaluation non-trivial.
- Performance may depend on random seeds, preprocessing details, and implementation choices.
- Results should be understood as part of a **comparative methodological study**, not as a ready-to-deploy clinical decision system.
- The K-Means section is exploratory and complementary, not the main predictive contribution of the work.

---

## Possible Future Work

Potential next steps include:

- full hyperparameter optimization,
- calibration analysis for predicted probabilities,
- Precision-Recall oriented evaluation,
- SHAP or other model-interpretability methods,
- external validation on a different dataset,
- more structured pipeline modularization outside notebooks,
- deployment of a small demo application for educational purposes.

---

## Files Included in This Repository

Depending on the final version of the repository, it may include:

- one or more Jupyter notebooks,
- the thesis report in PDF format,
- the PowerPoint presentation,
- generated figures,
- and a `requirements.txt` file for reproducibility.

---

## Citation

If you use or reference this repository in academic or portfolio contexts, please cite the thesis project appropriately.

Suggested citation format:

```text
Kossyvakis, K.-A. (2025).
Analysis and Optimization of Machine Learning Models for Stroke Prediction:
A Comparative Study of Algorithms and Class-Balancing Techniques.
Undergraduate Thesis, Department of Computer Science & Engineering,
University of Ioannina.
```

---

## Author

**Konstantinos-Andrianos Kossyvakis**

Undergraduate student, Department of Computer Science & Engineering  
University of Ioannina

---

## Acknowledgments

Special thanks to the supervising academic support behind the thesis and to the open-source Python ecosystem that enabled the implementation and evaluation of the experiments presented in this work.

---

## License

No license has been added yet.

If you want others to be able to reuse your code more clearly, consider adding one later, such as:

- **MIT License** for broad reuse
- **Apache-2.0** for broader protection and explicit patent language

If you prefer to keep the repository viewable but not openly reusable, leave it without a license for now.

---

## Final Note

This repository is intended both as:

- an **academic record** of the thesis work, and
- a **public portfolio project** demonstrating applied machine learning methodology on imbalanced medical tabular data.

