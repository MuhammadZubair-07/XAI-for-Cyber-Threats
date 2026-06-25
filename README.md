# 🛡️ Explainable AI for Cybersecurity Threat Detection

> An intelligent, transparent system for detecting network intrusions using machine learning with SHAP and LIME explanations for every prediction.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-Academic-green.svg)

## 📋 Overview

This project addresses the "black-box" problem in AI-based cybersecurity systems. While machine learning models can detect network intrusions with high accuracy, security analysts need to understand *why* a connection was flagged as malicious. Our system combines high-performance ML classifiers with state-of-the-art Explainable AI (XAI) methods.

### Key Features

- 🎯 **Three ML Models:** Random Forest, XGBoost, and Deep Neural Network (MLP)
- 🔍 **SHAP Explanations:** Global and local feature importance analysis
- 🍋 **LIME Explanations:** Instance-level, model-agnostic interpretability
- 📊 **Interactive Dashboard:** Streamlit-powered web interface with 5 pages
- ⚡ **Threat Analyzer:** Real-time threat detection with transparent AI
- 🔒 **Security Analysis:** Adversarial robustness testing and XAI consistency validation

## 🏗️ Project Structure

```
IS PROJECT/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── data/
│   ├── download_data.py            # Dataset downloader
│   └── raw/                        # Raw NSL-KDD data
├── src/
│   ├── data_preprocessing.py       # Data loading, encoding, scaling
│   ├── feature_engineering.py      # Feature analysis and ranking
│   ├── model_training.py           # Train RF, XGBoost, MLP
│   ├── model_evaluation.py         # Metrics, plots, comparison
│   ├── xai_shap.py                 # SHAP explanations
│   ├── xai_lime.py                 # LIME explanations
│   ├── security_analysis.py        # Adversarial & robustness tests
│   └── utils.py                    # Shared utilities
├── dashboard/
│   ├── app.py                      # Main dashboard
│   └── pages/                      # Dashboard pages (5 total)
├── models/                         # Saved trained models
├── results/
│   ├── figures/                    # Generated visualizations
│   └── metrics/                    # Evaluation metrics (JSON)
├── paper/
│   └── research_paper.md           # Full research paper
└── screenshots/                    # Demo screenshots
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
python data/download_data.py
```

### 3. Run the Full Pipeline

```bash
# Step 1: Preprocess data
python src/data_preprocessing.py

# Step 2: Train models
python src/model_training.py

# Step 3: Evaluate models
python src/model_evaluation.py

# Step 4: Generate SHAP explanations
python src/xai_shap.py

# Step 5: Generate LIME explanations
python src/xai_lime.py

# Step 6: Run security analysis
python src/security_analysis.py
```

### 4. Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open at `http://localhost:8501`.

## 📊 Dataset

**NSL-KDD** — A refined benchmark for network intrusion detection (Tavallaee et al., 2009).

| Property | Value |
|----------|-------|
| Training samples | ~125,973 |
| Test samples | ~22,544 |
| Features | 41 |
| Attack categories | Normal, DoS, Probe, R2L, U2R |

## 🤖 Models

| Model | Type | Key Advantage |
|-------|------|---------------|
| **Random Forest** | Ensemble (200 trees) | Robust, interpretable, fast SHAP |
| **XGBoost** | Gradient Boosting | Highest accuracy, efficient |
| **MLP** | Deep Neural Network (3 layers) | Non-linear pattern learning |

## 🔍 Explainability Methods

### SHAP (SHapley Additive exPlanations)
- **Global:** Feature importance across all predictions (summary plot, bar plot)
- **Local:** Per-prediction breakdown (waterfall plot, force plot)
- **Method:** TreeExplainer (RF/XGBoost), KernelExplainer (MLP)

### LIME (Local Interpretable Model-agnostic Explanations)
- **Local:** Per-prediction surrogate model explanation
- **Method:** Perturb-and-observe with interpretable surrogate
- **Fidelity:** Measured via R² score

## 🔒 Security Analysis

- **Feature Sensitivity:** Robustness to Gaussian noise perturbation
- **FGSM Adversarial Attack:** Gradient-based attack on the MLP
- **XAI Consistency:** Cross-method validation (SHAP vs LIME agreement)
- **FP/FN Analysis:** Deep-dive into misclassifications with XAI

## 🖥️ Dashboard Pages

1. **📊 Data Overview** — Dataset statistics, class distributions, feature analysis, correlation heatmap
2. **🎯 Model Performance** — Metrics comparison, confusion matrices, ROC curves, training history
3. **🔍 SHAP Explanations** — Interactive global/local SHAP visualizations with beeswarm plot
4. **🍋 LIME Explanations** — On-the-fly LIME generation for any sample
5. **⚡ Threat Analyzer** — Real-time threat detection with SHAP + LIME explanations

## 🛠️ Technologies

- **Python 3.10+** — Core language
- **Scikit-learn** — ML pipeline
- **XGBoost** — Gradient boosting
- **TensorFlow/Keras** — Deep learning
- **SHAP** — Shapley value explanations
- **LIME** — Local surrogate explanations
- **Streamlit** — Interactive dashboard
- **Plotly** — Interactive visualizations
- **Matplotlib/Seaborn** — Static visualizations

## 📝 Research Paper

The full research paper is available at [`paper/research_paper.md`](paper/research_paper.md) and includes:
- Abstract, Introduction, Literature Review
- Methodology, Implementation, Results
- Security Analysis, Conclusion, References (17 citations)

## 👥 Authors

Information Security Project — [Your University Name]

## 📄 License

This project is developed for academic purposes as part of an Information Security course.
