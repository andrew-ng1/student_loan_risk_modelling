# 🎓 Student Loan Risk Prediction — Baselines vs. Advanced Models

## 📌 Objective
Predict high-risk student loan applicants and quantify trade-offs between **catching risky loans (recall)** and **false positives (FPR)**.  
This project was completed during the **Certification Program in Artificial Intelligence at Columbia University** in May 2024 and upgrades an assignment into a portfolio-ready project with baselines, proper evaluation, explainability, and business framing.

---

## 📂 Project Overview

**What you’ll find here:**

- **Data pipeline:** train/test split, scaling, one-hot encoding for categorical variables.  

- **Baseline models:**  
  - Logistic Regression (linear, interpretable)  
  - MLPClassifier (lightweight scikit-learn neural net baseline)  

- **Advanced models:**  
  - Random Forest (ensemble of decision trees)  
  - Gradient Boosting (boosted tree ensemble)  
  - XGBoost (regularized gradient boosting with imbalance handling)  

- **Optional deep learning:**  
  - Keras Sequential model (sigmoid + BCE, class weights, dropout)  

- **Evaluation:** ROC-AUC, PR-AUC, confusion matrix, classification report  
- **Threshold tuning:** optimize recall at fixed FPR (business constraint)  
- **Explainability:** permutation importance on the best-performing model  
- **Business framing:** highlights trade-offs relevant for lending risk management  

---

## 📊 Results

| Model | ROC-AUC | PR-AUC |
|-------|---------|--------|
| **Random Forest (RF)** | **0.946** | **0.832** |
| XGBoost (XGB) | 0.943 | 0.841 |
| Gradient Boosting (GB) | 0.911 | 0.762 |
| Logistic Regression | 0.868 | 0.527 |
| MLPClassifier | 0.825 | 0.507 |
| Keras Sequential (optional) | 0.636 | 0.224 |

**Tuned Threshold Performance (RF):**
- Recall (risky loans): **76%** at **~5% FPR**  
- Precision: ~71%  
- Accuracy: ~93%  

---

## 🔎 Explainability
- Used **Permutation Importance** to rank the most influential features driving model predictions.  
- This provides interpretable insights into which applicant attributes contribute most to **credit risk classification**.  

---

## 🧠 Business Impact
- In credit risk, **false negatives (missing risky borrowers)** are costlier than false positives.  
- By tuning thresholds to maximize recall at 5% FPR, the model balances **risk detection** and **operational efficiency**.  
- Results can support **underwriting policy decisions** and **risk management strategies**.  

---

## 🚀 Next Steps
- **Probability calibration** (Platt scaling, isotonic regression) for reliable risk scores  
- **Advanced imbalance handling** (SMOTE, focal loss) beyond class weights  
- **Cost-sensitive evaluation** (expected financial cost of FP vs FN)  
- **Hyperparameter tuning** (grid/Bayesian search for RF & XGB)  

---

## 🖥️ Tech Stack
- **Language:** Python  
- **Libraries:** pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, tensorflow
- **Environment:** Jupyter Notebook  

---

## ⚙️ How to Run

```bash
1. Clone this repository
git clone https://github.com/andrewng-data/loan-risk-modeling.git
cd student-loan-risk-modeling

2. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On Mac/Linux
venv\Scripts\activate         # On Windows

3. Install dependencies
pip install -r requirements.txt

4. Launch Jupyter Notebook
jupyter notebook notebook/student_loan_risk_binary.ipynb

5. Run all cells to reproduce:
Data preprocessing (scaling, one-hot encoding)
Model training (LogReg, RF, GB, XGB, MLP, optional Keras)
Evaluation metrics (ROC-AUC, PR-AUC, confusion matrix, classification report)
Plots (ROC curve, PR curve, feature importance)
