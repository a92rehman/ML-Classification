# Classification ML - Complete Guide to Classification Algorithms

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Stars](https://img.shields.io/github/stars/a92rehman/Classification-ML?style=social)

A comprehensive, educational repository comparing 12 machine learning classification algorithms head-to-head on the same dataset with interactive flowcharts, detailed tutorials, and a multi-page dashboard.

---

## Highlights

- **12 classification algorithms** implemented from scratch with full tutorials, hyperparameter tuning, and visualizations
- **Tutorial notebooks** for each algorithm covering theory, code, confusion matrices, ROC curves, and pros/cons
- **Interactive multi-page dashboard** with technique pages, comparison charts, radar charts, and an algorithm selection guide
- **Algorithm flowcharts** — standalone animated HTML files for every algorithm plus an interactive selection guide

---

## Interactive Dashboard

Open the interactive dashboard: [View Dashboard](dashboard.html)

The dashboard includes a home page with KPI cards, individual technique pages for all 12 algorithms, a full comparison view with grouped bar charts and ROC overlays, a radar chart, and an algorithm selection guide.

---

## Algorithm Comparison

All models were trained and evaluated on the same dataset using an 80/20 train/test split with `random_state=42`. The table below is sorted by accuracy.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Training Time |
|---|---|---|---|---|---|---|
| **Linear Discriminant Analysis** | **89.13%** | **86.67%** | **96.30%** | **91.23%** | 0.9298 | 0.03s |
| Logistic Regression | 86.96% | 86.21% | 92.59% | 89.29% | 0.9376 | 0.04s |
| Decision Tree | 86.96% | 88.89% | 88.89% | 88.89% | 0.8655 | 0.03s |
| Gradient Boosting | 86.96% | 88.89% | 88.89% | 88.89% | 0.9493 | 1.39s |
| AdaBoost | 86.96% | 86.21% | 92.59% | 89.29% | 0.9435 | 0.92s |
| K-Nearest Neighbors | 86.96% | 88.89% | 88.89% | 88.89% | 0.9552 | 0.04s |
| Voting Classifier | 86.96% | 88.89% | 88.89% | 88.89% | 0.9532 | 1.41s |
| Naive Bayes | 84.78% | 88.46% | 85.19% | 86.79% | 0.9220 | 0.04s |
| Random Forest | 84.78% | 88.46% | 85.19% | 86.79% | 0.9425 | 0.77s |
| Support Vector Machine | 84.78% | 95.45% | 77.78% | 85.71% | 0.9279 | 0.08s |
| Stacking Classifier | 84.78% | 85.71% | 88.89% | 87.27% | 0.9532 | 5.02s |
| Neural Network | 78.26% | 75.76% | 92.59% | 83.33% | 0.8499 | 0.27s |

---

## Key Findings

| Category | Winner | Value |
|---|---|---|
| Best Overall Accuracy | Linear Discriminant Analysis | 89.13% accuracy, 91.23% F1 |
| Best ROC-AUC | K-Nearest Neighbors | 0.9552 |
| Best Precision | Support Vector Machine | 95.45% |
| Fastest Training | Decision Tree and LDA | ~0.03s each |
| Best Cross-Validation Stability | Voting Classifier | Most consistent across folds |

**Notable observations:**
- LDA outperforms all models on accuracy and F1 despite being one of the simplest and fastest algorithms in this set.
- SVM achieves the highest precision (95.45%) but pays for it with the lowest recall (77.78%), making it unsuitable when missing a positive case is costly.
- KNN achieves the highest ROC-AUC (0.9552), indicating the best rank-order discrimination even though its accuracy ties with several other models.
- The Neural Network underperforms on this small dataset (303 samples), demonstrating that deep learning does not always win on tabular data with limited samples.
- Stacking takes 167x longer than LDA to train while achieving lower accuracy — complexity does not guarantee better results.

---

## Algorithms Covered

### Linear Models

| Algorithm | Notebook |
|---|---|
| Logistic Regression | [01_Logistic_Regression.ipynb](notebooks/01_Logistic_Regression.ipynb) |
| Linear Discriminant Analysis | [03_Linear_Discriminant_Analysis.ipynb](notebooks/03_Linear_Discriminant_Analysis.ipynb) |

### Tree-Based Models

| Algorithm | Notebook |
|---|---|
| Decision Tree | [04_Decision_Tree.ipynb](notebooks/04_Decision_Tree.ipynb) |
| Random Forest | [05_Random_Forest.ipynb](notebooks/05_Random_Forest.ipynb) |
| Gradient Boosting (XGBoost) | [06_Gradient_Boosting.ipynb](notebooks/06_Gradient_Boosting.ipynb) |
| AdaBoost | [07_AdaBoost.ipynb](notebooks/07_AdaBoost.ipynb) |

### Distance-Based Models

| Algorithm | Notebook |
|---|---|
| K-Nearest Neighbors | [08_K_Nearest_Neighbors.ipynb](notebooks/08_K_Nearest_Neighbors.ipynb) |
| Naive Bayes | [02_Naive_Bayes.ipynb](notebooks/02_Naive_Bayes.ipynb) |

### Neural Models

| Algorithm | Notebook |
|---|---|
| Neural Network (MLP / Keras) | [10_Neural_Network.ipynb](notebooks/10_Neural_Network.ipynb) |

### Ensemble / Meta-Models

| Algorithm | Notebook |
|---|---|
| Support Vector Machine | [09_Support_Vector_Machine.ipynb](notebooks/09_Support_Vector_Machine.ipynb) |
| Voting Classifier | [11_Voting_Classifier.ipynb](notebooks/11_Voting_Classifier.ipynb) |
| Stacking Classifier | [12_Stacking_Classifier.ipynb](notebooks/12_Stacking_Classifier.ipynb) |

**Full Model Comparison Notebook:** [13_Model_Comparison.ipynb](notebooks/13_Model_Comparison.ipynb)

---

## Interactive Flowcharts

Each flowchart is a standalone animated HTML file — no server required, opens directly in any browser.

| Flowchart | Link |
|---|---|
| Logistic Regression | [flowcharts/01_logistic_regression.html](flowcharts/01_logistic_regression.html) |
| Naive Bayes | [flowcharts/02_naive_bayes.html](flowcharts/02_naive_bayes.html) |
| Linear Discriminant Analysis | [flowcharts/03_linear_discriminant_analysis.html](flowcharts/03_linear_discriminant_analysis.html) |
| Decision Tree | [flowcharts/04_decision_tree.html](flowcharts/04_decision_tree.html) |
| Random Forest | [flowcharts/05_random_forest.html](flowcharts/05_random_forest.html) |
| Gradient Boosting | [flowcharts/06_gradient_boosting.html](flowcharts/06_gradient_boosting.html) |
| AdaBoost | [flowcharts/07_adaboost.html](flowcharts/07_adaboost.html) |
| K-Nearest Neighbors | [flowcharts/08_k_nearest_neighbors.html](flowcharts/08_k_nearest_neighbors.html) |
| Support Vector Machine | [flowcharts/09_support_vector_machine.html](flowcharts/09_support_vector_machine.html) |
| Neural Network | [flowcharts/10_neural_network.html](flowcharts/10_neural_network.html) |
| Voting Classifier | [flowcharts/11_voting_classifier.html](flowcharts/11_voting_classifier.html) |
| Stacking Classifier | [flowcharts/12_stacking_classifier.html](flowcharts/12_stacking_classifier.html) |
| Algorithm Selection Guide | [flowcharts/algorithm_selection_guide.html](flowcharts/algorithm_selection_guide.html) |

The Algorithm Selection Guide is an interactive decision tree that asks questions about your data (size, interpretability requirements, speed constraints, feature types) and recommends the most appropriate algorithm.

---

## Dataset

**UCI Heart Disease Dataset**

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository |
| Samples | 303 |
| Features | 13 input features + 1 binary target |
| Target | 0 = No heart disease, 1 = Heart disease present |
| File | [data/heart.csv](data/heart.csv) |

**Features:** age, sex, chest pain type (cp), resting blood pressure (trestbps), serum cholesterol (chol), fasting blood sugar (fbs), resting ECG results (restecg), maximum heart rate (thalach), exercise-induced angina (exang), ST depression (oldpeak), slope of ST segment (slope), number of major vessels (ca), thalassemia type (thal).

**Preprocessing:** IQR-based outlier removal reduces the dataset from 303 to 228 samples. The 80/20 train/test split uses `random_state=42` and stratification to preserve class balance.

---

## Getting Started

```bash
git clone https://github.com/a92rehman/Classification-ML.git
cd Classification-ML
pip install -r requirements.txt
jupyter notebook notebooks/
```

To open the dashboard or any flowchart, open the HTML file directly in your browser — no server or internet connection is required.

To run the full comparison notebook after executing individual algorithm notebooks:

```bash
jupyter notebook notebooks/13_Model_Comparison.ipynb
```

---

## Repository Structure

```
Classification-ML/
|
|-- notebooks/                          # Jupyter tutorial notebooks (one per algorithm)
|   |-- 01_Logistic_Regression.ipynb
|   |-- 02_Naive_Bayes.ipynb
|   |-- 03_Linear_Discriminant_Analysis.ipynb
|   |-- 04_Decision_Tree.ipynb
|   |-- 05_Random_Forest.ipynb
|   |-- 06_Gradient_Boosting.ipynb
|   |-- 07_AdaBoost.ipynb
|   |-- 08_K_Nearest_Neighbors.ipynb
|   |-- 09_Support_Vector_Machine.ipynb
|   |-- 10_Neural_Network.ipynb
|   |-- 11_Voting_Classifier.ipynb
|   |-- 12_Stacking_Classifier.ipynb
|   `-- 13_Model_Comparison.ipynb
|
|-- flowcharts/                         # Standalone animated HTML flowcharts
|   |-- 01_logistic_regression.html
|   |-- 02_naive_bayes.html
|   |-- 03_linear_discriminant_analysis.html
|   |-- 04_decision_tree.html
|   |-- 05_random_forest.html
|   |-- 06_gradient_boosting.html
|   |-- 07_adaboost.html
|   |-- 08_k_nearest_neighbors.html
|   |-- 09_support_vector_machine.html
|   |-- 10_neural_network.html
|   |-- 11_voting_classifier.html
|   |-- 12_stacking_classifier.html
|   `-- algorithm_selection_guide.html
|
|-- data/
|   `-- heart.csv                       # UCI Heart Disease dataset (303 samples)
|
|-- utils/
|   |-- __init__.py
|   `-- helpers.py                      # Shared utilities (load, preprocess, evaluate, plot)
|
|-- results/
|   |-- model_results.json              # Saved metrics for all 12 models (auto-generated)
|   `-- comparison_summary.json         # Aggregated comparison data for the dashboard
|
|-- images/                             # Charts and plots exported from notebooks
|
|-- dashboard.html                      # Multi-page interactive dashboard (single file)
|-- requirements.txt
|-- LICENSE
`-- README.md
```

---

## Requirements

**Python:** 3.10 or higher

| Library | Version | Purpose |
|---|---|---|
| pandas | >= 2.0 | Data loading and manipulation |
| numpy | >= 1.24 | Numerical operations |
| scikit-learn | >= 1.3 | All classification algorithms (except neural network) |
| xgboost | >= 2.0 | Gradient Boosting implementation |
| matplotlib | >= 3.7 | Plotting |
| seaborn | >= 0.12 | Confusion matrix heatmaps |
| tensorflow | >= 2.15 | Neural Network (Keras API) |
| jupyter | >= 1.0 | Notebook execution |

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
