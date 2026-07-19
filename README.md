
# 🛡️ ChurnGuard AI

A Machine Learning web application that predicts customer churn risk for a telecom company. Built using a Random Forest classifier, the app not only predicts *if* a customer will leave, but uses SHAP (SHapley Additive exPlanations) to explain *why*, enabling retention teams to take targeted action.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5.0-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?logo=streamlit)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-black)

---

## 🌟 Key Features

- **Interactive UI:** Built with Streamlit, featuring manual data entry fields for precise customer profiling.
- **Explainable AI (XAI):** Integrated SHAP `TreeExplainer` to generate waterfall charts for every individual prediction, eliminating the "black box" problem.
- **Data Leakage Prevention:** Identified and dropped proxy columns (`Churn Score`, `Churn Reason`) that would have artificially inflated model accuracy to 99% but failed in production.
- **Robust Inference Pipeline:** Handled feature alignment dynamically to ensure one-off user inputs perfectly match the training data's one-hot encoded structure.

---

## 📊 Model Performance and evaluation 

Trained on the IBM Telco Customer Churn dataset. The model was evaluated on a stratified 20% holdout test set.

| Metric | Score | Business Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | `80.0%` | Overall correct prediction rate. |
| **ROC-AUC** | `0.8394` | Excellent class separation (84% chance of ranking a churner higher than a non-churner). |
| **Recall (Churn)**| `0.81` | **Crucial metric:** Successfully identifies 81% of all customers who are actually going to leave. |

---
![confusion_matrix](image.png)


## 🧠 How It Works

1. **Data Processing (`train.py`):** 
   - Cleans the dataset, dropping useless geographic data and leakage columns.
   - Fixes the infamous `Total Charges` trap (converting strings to numerics and handling missing values).
   - Applies One-Hot Encoding to categorical features.
2. **Model Training:** 
   - Trains a `RandomForestClassifier` (100 trees) using `random_state=42` for reproducibility.
   - Saves the model and exact column structure to `.pkl` files using `joblib`.
3. **Evaluation (`evaluate.py`):**
   - Generates a Classification Report and ROC-AUC score.
   - Plots and saves a high-resolution Confusion Matrix.
4. **Inference & Explanation (`app.py`):**
   - Takes user input from the Streamlit UI.
   - Aligns the input data to the training schema using `reindex()`.
   - Outputs churn probability and generates a SHAP waterfall chart showing feature contribution.

---

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Machine Learning** | Scikit-Learn (Random Forest) |
| **Data Manipulation** | Pandas, NumPy |
| **Explainability** | SHAP |
| **UI** | Streamlit |

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.10 or higher
- The IBM Telco Customer Churn dataset (Download from Kaggle and name it `telco_churn.csv`)

### 2. Installation

```bash
# Clone the repository
git clone https://github.com/your-username/churnguard-ai.git
cd churnguard-ai

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Pipeline

```bash
# 1. Place your 'telco_churn.csv' in the root folder.
# 2. Train the model (generates churn_model.pkl and model_columns.pkl)
python train.py

# 3. (Optional) Evaluate the model and generate confusion matrix
python evaluate.py

# 4. Launch the web app
streamlit run app.py
```
Open `http://localhost:8501` in your browser to start predicting churn!

---

## 💡 Technical Challenges & Solutions

- **Issue:** During model training, accuracy initially hit 99.9%, indicating a data leak.
  - **Solution:** Identified that the IBM dataset included `Churn Score` (output from a previous model). Dropped this and other target-leakage columns, resulting in a realistic and production-viable 80% accuracy.
- **Issue:** The Streamlit app predicted 0% churn for all inputs.
  - **Solution:** Discovered that using `pd.get_dummies(drop_first=True)` on a single row of inference data accidentally dropped the user's actual selections. Removed `drop_first=True` in the app and used `reindex(columns=model_columns, fill_value=0)` to safely align features with the training schema.



