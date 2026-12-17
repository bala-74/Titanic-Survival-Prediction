# 🚢 Titanic Survival Prediction
### End-to-End Machine Learning Classification Project

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas" />
  <img src="https://img.shields.io/badge/Kaggle-Titanic%20Competition-20BEFF?logo=kaggle" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

## 📌 Overview

This project focuses on predicting passenger survival on the Titanic using supervised Machine Learning classification algorithms.

It implements an end-to-end ML workflow covering data preprocessing, feature engineering, model development, performance evaluation, hyperparameter optimization, and prediction generation.

The project was developed using Python and Scikit-learn as part of my Machine Learning learning journey.

## 🎯 Objectives

- Build a supervised Machine Learning classification model.
- Explore passenger data and identify meaningful patterns.
- Handle missing values and categorical variables.
- Perform feature engineering to improve predictive performance.
- Train and compare multiple classification algorithms.
- Evaluate models using appropriate classification metrics.
- Optimize model hyperparameters using GridSearchCV.
- Generate predictions for unseen Kaggle test data.

## 📂 Dataset

**Source:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

The dataset contains passenger information such as:

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identifier |
| Pclass | Passenger ticket class |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Siblings/spouses aboard |
| Parch | Parents/children aboard |
| Fare | Ticket fare |
| Embarked | Port of embarkation |
| Survived | Target variable (0 = No, 1 = Yes) |

## 🔍 Exploratory Data Analysis

The dataset was explored to understand passenger survival patterns and relationships between features.

### Survival Distribution

![Survival Distribution](images/survival_distribution.png)

### Survival by Gender

![Survival by Gender](images/gender_survival.png)

## ⚙️ Machine Learning Workflow

### 1. Data Preprocessing

- Loaded and explored the training and test datasets using Pandas.
- Separated independent features (`X`) and target variable (`y`).
- Removed PassengerId, Name, Ticket, and Cabin from model features.
- Split the training data into training and validation sets using an 80:20 ratio.
- Used stratification to maintain target class proportions.

### 2. Feature Engineering

Created two additional features:

- **FamilySize:** Total family members travelling together, calculated using SibSp + Parch + 1.
- **IsAlone:** Identifies whether a passenger was travelling alone.

### 3. Missing Value Handling

Used Scikit-learn's `SimpleImputer`:

- Numerical features: Median imputation.
- Categorical features: Most-frequent imputation.

### 4. Feature Transformation

Implemented a preprocessing pipeline using `ColumnTransformer`.

- **StandardScaler:** Scales numerical features.
- **OneHotEncoder:** Converts categorical features into numerical representations.
- **Pipeline:** Combines preprocessing and model training into a reusable workflow.

### 5. Model Development

Implemented and compared three classification algorithms:

| Algorithm | Approach |
|---|---|
| Logistic Regression | Linear classification |
| Decision Tree Classifier | Tree-based classification |
| Random Forest Classifier | Ensemble learning |

### 6. Model Evaluation

Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### 7. Hyperparameter Optimization

Applied `GridSearchCV` to optimize the Random Forest classifier.

| Hyperparameter | Values Tested |
|---|---|
| n_estimators | 100, 200 |
| max_depth | 3, 5, 10, None |
| min_samples_split | 2, 5 |

**Configuration:**
- Cross-validation: 5 folds
- Scoring metric: F1-score
- Parallel processing: `n_jobs=-1`

The best estimator obtained through GridSearchCV was used to generate final Kaggle predictions.

## 🏆 Kaggle Competition Result

**Public Leaderboard Score: 0.76315**

The optimized Random Forest pipeline was used to predict survival outcomes for the unseen Kaggle test dataset.

The predictions were exported in the required submission format and evaluated on the Kaggle leaderboard.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab |
| Data Processing | NumPy, Pandas |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Competition Platform | Kaggle |

## 📁 Repository Structure

```text
Titanic-Survival-Prediction/
│
├── README.md
├── Titanic_survival_prediction.ipynb
├── submission.csv
│
└── images/
    ├── survival_distribution.png
    ├── gender_survival.png
    └── confusion_matrix.png
```

## 🚀 How to Run

**1. Clone the repository**

```bash
git clone https://github.com/bala-74/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
```

**2. Install dependencies**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
```

**3. Download the dataset**

Download the competition dataset from Kaggle and place the training and test CSV files in the notebook's working directory.

**4. Run the notebook**

Open `Titanic_survival_prediction.ipynb` using Google Colab or Jupyter Notebook and execute the cells.

## 📚 Key Learnings

- Practical implementation of supervised Machine Learning.
- Data preprocessing and feature engineering.
- Handling missing values and categorical variables.
