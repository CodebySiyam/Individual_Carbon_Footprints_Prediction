# Explainable ML for Individual Carbon-Footprint Prediction from Traditional, Digital, and AI Behaviors

An Explainable Machine Learning Framework for predicting individual carbon footprints using integrated demographic, household, transportation, dietary, energy consumption, digital, and AI-related behavioral features.

## 📌 About the Project

This research develops an explainable machine learning framework to investigate how traditional lifestyle patterns, digital consumption, and AI-related behaviors contribute to individual carbon-footprint prediction.

Unlike conventional approaches that primarily focus on demographic, housing, transportation, and energy-related variables, this study incorporates digital activities and AI-specific behavioral indicators into a unified predictive framework.

The study uses a synthetically generated benchmark dataset containing **18,000 individual records and 49 predictor features**, with a continuous carbon-footprint target.

Three machine learning models — Random Forest, XGBoost, and Multilayer Perceptron (MLP) — were developed, optimized, and evaluated using a leakage-aware preprocessing and cross-validation strategy.

Explainability techniques, including SHapley Additive exPlanations (SHAP) and permutation importance, were employed to understand the contribution of different behavioral and consumption-related features to model predictions.

## 🎯 Research Objectives

- Develop a machine learning framework for individual carbon-footprint prediction.
- Integrate traditional lifestyle, digital consumption, and AI-related behavioral features.
- Compare the predictive performance of different machine learning algorithms.
- Investigate the incremental predictive contribution of digital and AI-specific feature groups.
- Interpret model predictions using explainable AI techniques.
- Identify the behavioral and consumption-related factors with the strongest model-attributed contributions.

## 📊 Dataset Description

The study utilizes a synthetic benchmark dataset consisting of:

- **18,000** individual records.
- **49** candidate predictor features.
- **1** continuous target variable.
- **21** categorical predictor variables.
- Four numerical columns containing missing values.

The predictor features are organized into three groups:

| Feature Group | Number of Features | Examples |
|---|---:|---|
| Traditional | 37 | Demographics, housing, transportation, diet, consumption, and energy |
| Digital | 7 | Online shopping, cloud storage, streaming, smart home technologies |
| AI-specific | 5 | Chatbot queries, query type, AI model type, AI-related screen time, estimated AI energy use |

**Target Variable:** Carbon Footprint (kg CO₂e/year).

**Important:** The dataset is synthetically generated rather than collected from real individual survey respondents. Its target-generation equations, emission factors, and underlying data-generation procedure are not fully documented. Therefore, the results should be interpreted as a methodological benchmark, not as empirically validated estimates of real-world individual emissions.

## ⚙️ Methodology

The research follows a structured machine learning pipeline:

1. **Data Preprocessing**
   - Handling missing numerical and categorical values.
   - Numerical outlier treatment using IQR-based clipping.
   - Categorical feature encoding using One-Hot Encoding.
   - Missingness indicators for numerical features.

2. **Data Splitting**
   - 80% training data (14,400 records).
   - 20% held-out testing data (3,600 records).
   - Random state: 42.

3. **Model Development and Optimization**
   - Random Forest Regressor.
   - XGBoost Regressor.
   - Multilayer Perceptron (MLP) Regressor.
   - Hyperparameter optimization using RandomizedSearchCV.

4. **Model Evaluation**
   - 5-Fold Cross-Validation.
   - Held-out test evaluation.
   - R², MAE, and RMSE metrics.
   - Training-only preprocessing to prevent data leakage.

5. **Feature-Group Ablation**
   - Traditional features.
   - Traditional + Digital features.
   - Traditional + Digital + AI-specific features.

6. **Explainability Analysis**
   - SHAP TreeExplainer for Random Forest and XGBoost.
   - Permutation importance for MLP.
   - Global feature attribution analysis.

## 🤖 Machine Learning Models

Three regression algorithms were implemented and compared:

- **Random Forest:** Ensemble learning model for capturing nonlinear relationships.
- **XGBoost:** Gradient-boosted decision tree model for tabular regression.
- **MLP:** Neural network-based regression model for learning nonlinear feature relationships.

## 📈 Experimental Results

XGBoost achieved the best predictive performance among the evaluated models.

| Model | 5-Fold CV R² | Test R² | Test MAE (kg CO₂e/year) |
|---|---:|---:|---:|
| XGBoost | 0.8927 ± 0.0038 | **0.8977** | **596.88** |
| MLP | 0.8789 ± 0.0048 | 0.8850 | 633.41 |
| Random Forest | 0.7747 ± 0.0043 | 0.7876 | 853.87 |

**Best Model: XGBoost**

- Test R²: 0.8977
- MAE: 596.88 kg CO₂e/year
- RMSE: 744.94 kg CO₂e/year
- 5-Fold CV R²: 0.8927 ± 0.0038

## 🔍 Feature-Group Ablation Analysis

To investigate the incremental predictive contribution of different behavioral feature groups, an ablation experiment was conducted using the optimized XGBoost model.

| Feature Configuration | Features | CV R² | Test R² | Test MAE |
|---|---:|---:|---:|---:|
| Traditional | 37 | 0.7880 | 0.7924 | 845.70 |
| Traditional + Digital | 44 | 0.8854 | 0.8904 | 616.18 |
| Traditional + Digital + AI | 49 | 0.8927 | 0.8977 | 596.88 |

**Key Observations:**

- Adding digital behavioral features increased cross-validation R² from 0.7880 to 0.8854.
- Adding AI-specific features provided a further CV R² improvement of 0.0073.
- Digital features contributed a substantially larger predictive improvement than the AI-specific feature group in this synthetic benchmark.

## 🧠 Explainable AI and Feature Importance

SHAP was used to interpret the predictions of Random Forest and XGBoost, while permutation importance was applied to the MLP model.

The analysis consistently highlighted the following influential predictors:

- Monthly vehicle distance.
- Online shopping frequency.
- Meat consumption.
- Air travel frequency.
- Real-time electricity consumption.
- Heating energy source.
- Vehicle fuel type.
- Environmental attitude score.

Estimated AI energy use also appeared among the influential features, although its model-attributed contribution was considerably smaller than those of major transportation and consumption variables.

The explainability analysis was conducted on a random sample of 500 held-out test records.

**Note:** Feature importance and SHAP values describe model-attributed predictive contributions, not causal effects.

## 🛠️ Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Deep Learning | Multi-Layer Perceptron |
| Explainable AI | SHAP |
| Model Evaluation | Cross-Validation, R², MAE, RMSE |

## 📂 Project Structure

```text
Individual_Carbon_Footprints_Prediction/
│
├── dataset/
│
├── notebooks/
│
├── figures/
│
├── models/
│
├── README.md
└── requirements.txt
```

*Note: The directory structure above is a suggested organization. Adjust it to match the actual repository contents.*

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/CodebySiyam/Individual_Carbon_Footprints_Prediction.git

cd Individual_Carbon_Footprints_Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Project

Open the relevant Jupyter Notebook in your preferred environment and execute the cells sequentially.

Alternatively, run the Python scripts if the repository provides an executable script-based workflow.

## ⚠️ Limitations and Future Research

Despite the promising predictive performance, several limitations should be considered:

- The dataset is synthetic and does not represent verified observations from real populations.
- The target-generation methodology and emission-factor assumptions are not fully documented.
- Independent validation using real-world individual or household carbon-footprint data is necessary.
- Nested cross-validation and broader baseline comparisons remain potential methodological improvements.
- Prediction uncertainty and subgroup fairness were not investigated.
- Further research is needed to evaluate the robustness of AI-related behavioral indicators.

Future work will focus on real-world data validation, transparent carbon-accounting methodologies, uncertainty quantification, and subgroup-level performance analysis.

## 📄 Research Publication

**Paper Title:** Explainable ML for Individual Carbon-Footprint Prediction from Traditional, Digital, and AI Behaviors

**Publication Status:** Accepted Conference Paper (Minor Revisions)

This repository accompanies the research presented in the conference paper.

For the complete methodology, experimental analysis, results, and references, please refer to the research paper.

## 👨‍💻 Author

**Md. Siyam Hossain**

Software Engineering | Data Science | AI & Machine Learning Research

GitHub: https://github.com/CodebySiyam

---

*This project is intended for academic research and methodological benchmarking. Its predictions should not be interpreted as verified individual carbon accounts or used for real-world carbon auditing without independent validation.*
