# Early Warning System for Corporate Bankruptcy Using Predictive Analytics

**Course:** MIS444, Predictive Analytics in Business
**Author:** [Your name] ([Student ID])

## Project Overview

This project builds a **classification** model that predicts whether a company will go bankrupt (`Bankrupt?`: 1 = bankrupt, 0 = healthy) from its financial ratios. It follows the full predictive analytics workflow: data collection, preprocessing, EDA, feature selection, model building, optimization, evaluation, and business recommendations.

## Dataset

- **Source:** [Company Bankruptcy Prediction (Kaggle)](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction), Taiwan Economic Journal, 1999 to 2009
- **Size:** 6,819 companies, 95 financial ratios plus the target
- **Class balance:** 220 bankrupt companies (3.23%), so the data is highly imbalanced
- **File in this repo:** `Bankruptcy.csv`

## Repository Contents

| File | Description |
|---|---|
| `Early_Warning_System_for_Corporate_Bankruptcy_Using_Predictive_Analytics_MIS444.ipynb` | Full project notebook (code, outputs and business interpretation) |
| `Bankruptcy.csv` | Dataset |
| `README.md` | This file |

## Methodology

1. **Data preprocessing:** no missing values or duplicates; one constant column dropped; stratified 70/30 train/test split done **before** outlier capping (1st to 99th percentile) and scaling, with both learned on the training set only to avoid data leakage.
2. **EDA:** class distribution, key ratios by class, bankruptcy rate by debt-ratio quintile, correlations with the target.
3. **Feature selection:** Pearson correlation plus Random Forest importance, reducing 94 ratios to **30 features**.
4. **Models:** Logistic Regression, Decision Tree, Random Forest, SVM.
5. **Optimization:** GridSearchCV (5-fold stratified, scoring = F1 of the bankrupt class) and decision-threshold tuning on out-of-fold training predictions.
6. **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrices, ROC and Precision-Recall curves, train vs test check, 5-fold cross-validation.

## Key Results (test set: 2,046 companies, 66 bankrupt)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (Optimized) | 95.70 | 39.81 | 65.15 | 49.43 | 93.88 |
| Random Forest (Optimized) | 96.33 | 44.00 | 50.00 | 46.81 | 94.18 |
| Decision Tree (Optimized) | 96.29 | 40.38 | 31.82 | 35.59 | 80.84 |
| Logistic Regression (baseline) | 97.21 | 65.52 | 28.79 | 40.00 | 93.94 |
| Random Forest (baseline) | 97.12 | 68.42 | 19.70 | 30.59 | 92.16 |
| SVM (baseline) | 96.92 | 71.43 | 7.58 | 13.70 | 81.27 |

A model that always predicts "healthy" scores 96.77% accuracy but catches no bankruptcies, so models are judged on Recall, F1 and ROC-AUC instead of accuracy.

## Main Findings

- The optimized **Random Forest** is used for the business interpretation: best ROC-AUC (94.18%) and the most stable cross-validation scores (F1 44.11% ± 4.52).
- It catches 33 of 66 bankruptcies with 42 false alarms. The riskiest 20% of companies contain **89.4%** of all bankruptcies.
- Failing companies are characterized by **low profitability combined with heavy reliance on debt** (for example borrowing dependency, debt ratio, EPS, retained earnings / assets).
- Threshold tuning and class weighting raised Random Forest recall from 19.70% to 50.00%.

## Limitations

- Only about half of the bankruptcies are caught, so the model should support human review, not replace it.
- Data covers Taiwanese firms from 1999 to 2009 as a single snapshot, so results may not transfer to other countries or periods.
- Predictor effects show association, not cause and effect.

## How to Run

1. Clone or download this repository.
2. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Keep `Bankruptcy.csv` in the same folder as the notebook.
4. Open the notebook with `jupyter notebook` and choose **Kernel > Restart & Run All**. The grid search takes a few minutes.
