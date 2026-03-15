# Customer-Churn-Prediction
ML web app to predict customer churn using XGBoost &amp; Streamlit

# 🔮 Customer Churn Prediction

An end-to-end Machine Learning project to predict telecom customer churn.

## 📊 Project Overview
- **Problem:** Predict which customers are likely to cancel their telecom subscription
- **Dataset:** Telco Customer Churn (7,043 customers, 19 features)
- **Best Model:** XGBoost (ROC-AUC: ~0.85)

## 🛠️ Tech Stack
| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas & NumPy | Data processing |
| Scikit-learn | ML models & preprocessing |
| XGBoost | Best performing model |
| SMOTE | Handle class imbalance |
| Streamlit | Web app deployment |
| Joblib | Model saving |

## 🚀 How to Run

### 1. Clone the repo
git clone https://github.com/ManishYadanapuri/Customer-Churn-Prediction.git

### 2. Install dependencies
pip install -r requirements.txt

### 3. Run the app
streamlit run app.py

## 📁 Project Structure
Customer_Churn_Prediction/
├── app.py                  # Streamlit web app
├── Customer_Churn_.ipynb   # Full ML notebook
├── churn_model.pkl         # Saved XGBoost model
├── scaler.pkl              # Saved StandardScaler
├── requirements.txt        # Dependencies
└── data/
    └── telco-churn.csv     # Dataset
