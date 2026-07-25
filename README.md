# Customer Churn Analysis

**APTURA TECH SOLUTIONS — 1-Month Internship Program (Batch 02)**
**Week 02 Task — Data Science — Task 01: Customer Churn Analysis**

---

## 📌 Project Overview

This project applies advanced data preprocessing, exploratory data analysis, and
machine learning techniques to solve a real-world **customer churn prediction**
problem for a telecommunications company. It follows a complete, professional
data-science workflow — from raw data to a deployable model comparison — including:

- Data Cleaning & Missing Value Handling
- Outlier Detection (IQR method)
- Encoding (Label + One-Hot)
- Feature Engineering (5 derived features)
- Feature Scaling (StandardScaler, leakage-safe)
- Exploratory Data Analysis & Visualization (16 figures)
- Machine Learning — 3 trained models (Logistic Regression, Random Forest, XGBoost)
- Full performance comparison (Accuracy, Precision, Recall, F1, ROC-AUC, timing)
- Model explainability with SHAP
- A written strategy for handling datasets with 70% missing values

## 📊 Dataset

**IBM Telco Customer Churn** — a real-world, publicly available dataset describing a
fictional telecom company's residential customers.

| | |
|---|---|
| Rows | 7,043 customers |
| Columns | 21 attributes |
| Target | `Churn` (Yes/No) |
| Churn rate | ~26.5% |

File: [`Dataset/Telco-Customer-Churn.csv`](Dataset/Telco-Customer-Churn.csv)

## 🗂️ Folder Structure

```
Project/
│
├── Dataset/
│   └── Telco-Customer-Churn.csv
│
├── Notebook/
│   └── Customer_Churn_Analysis.ipynb      # Fully executed, 57-cell notebook
│
├── Images/                                 # All 16 generated visualizations
│   ├── 01_missing_value_matrix.png
│   ├── 02_missing_value_heatmap.png
│   ├── 03_boxplots.png
│   ├── 04_class_distribution.png
│   ├── 05_histograms.png
│   ├── 06_countplots.png
│   ├── 07_pairplot.png
│   ├── 08_correlation_heatmap.png
│   ├── 09_roc_curve_comparison.png
│   ├── 10_precision_recall_curve.png
│   ├── 11_feature_importance.png
│   ├── 12_shap_summary.png
│   ├── 13_learning_curve.png
│   ├── cm_logistic_regression.png
│   ├── cm_random_forest.png
│   └── cm_xgboost.png
│
├── Report/
│   └── Customer_Churn_Analysis_Report.pdf  # 19-page professional report
│
├── Models/
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   ├── xgboost.joblib
│   ├── scaler.joblib
│   └── model_comparison.csv
│
├── README.md
└── requirements.txt
```

## ⚙️ Installation

```bash
git clone <this-repository-url>
cd Project
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 📦 Requirements

See [`requirements.txt`](requirements.txt). Core libraries: Python 3.10+, Pandas,
NumPy, Matplotlib, Seaborn, Missingno, Scikit-Learn, XGBoost, SHAP, Joblib, Jupyter.

## ▶️ How to Run

1. Launch Jupyter from the project root:
   ```bash
   jupyter notebook Notebook/Customer_Churn_Analysis.ipynb
   ```
2. Run all cells top-to-bottom (**Kernel → Restart & Run All**). The notebook is
   self-contained and reproducible — it reads the dataset from `../Dataset/`, and
   writes trained models to `../Models/`.
3. To regenerate the PDF report and standalone image set from a terminal instead of
   the notebook, the same logic is also available as plain scripts (see notebook
   Section headers 1–19 for the equivalent step-by-step breakdown).

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.805 | 0.670 | 0.521 | 0.586 | 0.848 |
| Random Forest | 0.806 | 0.674 | 0.519 | 0.586 | 0.841 |
| XGBoost | 0.801 | 0.653 | 0.529 | 0.585 | 0.835 |

**Best model (by F1 Score): Logistic Regression** — though all three models perform
within a close range; see the report's Discussion section (Section 10) for the full
reasoning on model selection trade-offs (interpretability vs. ranking quality).

**Top churn drivers:** month-to-month contract type, low tenure / new customers,
fiber-optic internet service, and electronic-check payment method.

## 🖼️ Screenshots

See [`Images/`](Images/) for all 16 visualizations, including:

- Missing value matrix & heatmap
- Class distribution, histograms, boxplots, countplots, pairplot
- Correlation heatmap
- Confusion matrices (all 3 models)
- ROC curve & Precision-Recall curve comparisons
- Feature importance & SHAP summary plot
- Learning curve

## ✅ Conclusion

All three trained models achieve ~80% accuracy and 0.83–0.85 ROC-AUC on held-out test
data, confirming that account and service-usage attributes carry strong, learnable
churn signal. The full methodology, results, and a detailed professional strategy for
handling a 70%-missing-value scenario are documented in
[`Report/Customer_Churn_Analysis_Report.pdf`](Report/Customer_Churn_Analysis_Report.pdf).

---
*Submitted as part of the Aptura Tech Solutions 1-Month Internship Program, Batch 02 — Week 02 Task.*
