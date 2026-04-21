# 🩺 Diabetes Prediction — Machine Learning Project

A complete machine learning pipeline to predict whether a patient has diabetes based on clinical measurements, using the **Pima Indians Diabetes Dataset**.

---

## 📋 Project Overview

This project walks through the full data science lifecycle:
- Exploratory Data Analysis (EDA)
- Data Preprocessing & Cleaning
- Feature Engineering
- Model Training (4 algorithms)
- Evaluation & Comparison
- Hyperparameter Tuning (GridSearchCV)
- Cross-Validation & Feature Importance

**Goal:** Binary classification — predict `Outcome` (0 = No Diabetes, 1 = Diabetes)

---

## 📁 Project Structure

```
├── Diabetes_Complete.ipynb   # Main notebook (full pipeline)
├── diabetes.csv              # Dataset (Pima Indians Diabetes)
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## 📊 Dataset

- **Source:** [Kaggle — Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Rows:** 768 patients
- **Features:** 8 clinical features + 1 target

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-Hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes pedigree function |
| `Age` | Age in years |
| `Outcome` | **Target** — 0 = No Diabetes, 1 = Diabetes |

---

## ⚙️ How to Run

### Option 1: Google Colab (Recommended)
1. Upload `Diabetes_Complete.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Upload `diabetes.csv` to `/content/`
3. Run all cells

### Option 2: Local
```bash
pip install -r requirements.txt
jupyter notebook Diabetes_Complete.ipynb
```

---

## 🔧 Pipeline Steps

### 1. Data Cleaning
Zeros in columns like `Glucose`, `BMI`, `Insulin` are physiologically impossible — they represent **missing values**. These are replaced with the column **median** (robust to outliers).

### 2. Feature Engineering
Three new interaction features were created to help models capture combined effects:
- `Glucose_BMI` = Glucose × BMI
- `Age_Pregnancies` = Age × Pregnancies
- `Insulin_SkinThickness` = Insulin × SkinThickness

### 3. Scaling
`StandardScaler` is applied to normalize all features to the same range, preventing models from being biased toward features with large numeric values.

### 4. Models Trained

| Model | Description |
|---|---|
| Logistic Regression | Linear decision boundary |
| SVM (RBF kernel) | Non-linear boundary with margin maximization |
| Random Forest | Ensemble of 200 decision trees |
| Gradient Boosting | Sequential tree boosting |

### 5. Hyperparameter Tuning
`GridSearchCV` with 5-fold CV was used to find the best parameters for **Gradient Boosting**.

### 6. Final Evaluation
- 10-Fold Cross-Validation on the tuned model
- Feature Importance analysis

---

## 📈 Results

> *(Run the notebook to see your exact results)*

The best model is typically **Gradient Boosting** after tuning, achieving ~80%+ accuracy on the test set.

**Top predictive features** (from feature importance):
1. Glucose / Glucose_BMI
2. BMI
3. Age

---

## 🛠️ Requirements

See `requirements.txt` — main dependencies:
- `pandas`, `numpy`
- `scikit-learn`
- `matplotlib`, `seaborn`
- `jupyter`

---

## 👤 Author

Built as a Data Science learning project.
