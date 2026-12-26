# Customer Churn Prediction

A Machine Learning project that predicts whether a telecom customer is likely to discontinue their subscription using customer information, service details, and billing data.

## Project Overview

Customer churn is an important business problem. Identifying customers who may leave a service can help businesses understand customer behaviour and improve retention strategies.

This project uses machine learning classification models to estimate customer churn probability and provides an interactive interface built with Streamlit.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Models

Two classification algorithms were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier

Logistic Regression was selected for the final application based on its evaluation results.

## Data Preprocessing

- Handled missing values in TotalCharges.
- Removed the customerID column.
- Encoded the target variable.
- Applied One-Hot Encoding to categorical features.
- Applied Standard Scaling to numerical features.
- Used a stratified train-test split.

## Model Evaluation

The Logistic Regression model achieved approximately 80.55% accuracy at the default 0.50 threshold.

A threshold of 0.40 was selected for the application to improve churn recall.

| Metric | Threshold 0.40 |
|---|---:|
| Accuracy | 77.71% |
| Precision | 56.82% |
| Recall | 66.84% |
| F1-score | 61.43% |

## Streamlit Application

The application allows users to enter customer information and receive:

- Estimated churn probability.
- Predicted churn status.
- An interactive customer information interface.

## Project Structure

```text
Customer_Churn_Prediction/
├── App/
│   └── app.py
├── Model/
│   └── churn_model.pkl
├── Notebook/
│   └── Customer_Churn_Analysis.ipynb
└── requirements.txt
```

## Run Locally

Clone this repository and install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run App/app.py
```

## Dataset

IBM Telco Customer Churn dataset:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Disclaimer

This project is developed for educational purposes. Predictions are estimates based on historical data and should not be treated as guarantees of customer behaviour.

## Live Demo

Try the deployed Customer Churn Prediction application:

🚀 **[Open Live Application](https://customer-churn-prediction-2xhvv3llewtoydd9kzxdbd.streamlit.app)**

The application allows users to enter customer details and receive an estimated churn probability and prediction.
