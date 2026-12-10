# Medical Triage: Heart Disease Risk Prediction Ensemble

A leakage-free machine learning pipeline for binary heart disease triage (`0 = Low Risk`, `1 = High Risk`) built on the UCI Heart Disease (`heart.csv`) dataset.

---

## 1. Data Audit & Cleaning

Inspection of the raw 303-row dataset revealed three critical data-quality issues handled prior to model training:

1. **Exact Duplicate Row (Data Leakage Prevention):**
   - Row index `163`/`164` (`38,1,2,138,175,0,1,173,0,0,2,4,2,1`) appears twice.
   - Removed via `drop_duplicates()` **before** `train_test_split` so identical records cannot appear simultaneously in training and test splits.
2. **Undocumented Missing-Value Codes:**
   - `caa` (number of major vessels colored by fluoroscopy) valid range is `0–3`; five rows contained `4` (originally `?` in the raw UCI database).
   - `thall` (thalassemia stress test) valid range is `1–3`; two rows contained `0`.
   - Both codes are converted to `NaN` and imputed using the **training-fold mode** inside each cross-validation split.

---

## 2. Feature Taxonomy & Preprocessing Strategy

Preprocessing is implemented manually without `sklearn.pipeline.Pipeline` or `ColumnTransformer`, fitting every transformer strictly on the training split/fold to prevent data leakage:

| Feature Group | Columns | Transformation (Linear / Kernel / Distance Models) | Transformation (Tree Models) |
| :--- | :--- | :--- | :--- |
| **Continuous** | `age`, `trtbps`, `chol`, `thalachh`, `oldpeak` | `StandardScaler` (Z-score standardization) | Untouched |
| **Nominal Categorical** | `cp`, `restecg`, `slp`, `thall` | `OneHotEncoder(drop='first', handle_unknown='ignore')` | Untouched |
| **Binary & Ordinal** | `sex`, `fbs`, `exng`, `caa` | Passed through as numeric (`0/1` or `0–3` vessel count) | Untouched |

---

## 3. Model Lineup & Ensemble Architecture

Four distinct algorithm families are benchmarked using **5-Fold Stratified Cross-Validation** on `X_train` ($80\%$) before evaluating on the holdout `X_test` ($20\%$):

- **Support Vector Classifier (`SVC`):** RBF kernel (`C=1.0`, Platt-scaled probabilities) for non-linear margin separation.
- **Logistic Regression (`LogReg`):** L2-regularized (`C=0.5`) linear baseline producing well-calibrated clinical probabilities.
- **K-Nearest Neighbors (`KNN`):** Distance-weighted (`k=7`) non-parametric local neighborhood classifier.
- **Gradient Boosted Trees (`GB` vs. `XGB`):** Both `GradientBoostingClassifier` and regularized `XGBClassifier` (`max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `reg_lambda=1.5`, `gamma=0.2`) are evaluated in CV; the higher-scoring booster is automatically selected.

### Weighted Soft Voting
Ensemble weights $w_i$ are derived directly from each selected model's 5-fold CV Macro F1 score above a `0.50` baseline:

$$w_i = \frac{\max(\text{F1}_i - 0.50,\ 0.01)}{\sum_{k} \max(\text{F1}_k - 0.50,\ 0.01)}, \qquad P_{\text{ensemble}}(y=1 \mid x) = \sum_{i} w_i P_i(y=1 \mid x)$$

---
