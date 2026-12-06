# Medical Insurance Cost Prediction

A Supervised Machine Learning project that predicts medical insurance charges using an optimized Random Forest Regression model.

## Project Overview

This project estimates medical insurance charges based on customer information such as age, gender, BMI, number of children, smoking status and residential region.

An interactive web application is developed using Streamlit to allow users to enter customer details and receive predicted insurance charges.

## Technologies Used

- Python 3.11
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Random Forest Regression
- RandomizedSearchCV
- Joblib
- Streamlit

## Dataset Features

| Feature | Description |
|---|---|
| age | Customer age |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Insurance charges (target) |

## Machine Learning Workflow

1. Dataset collection
2. Exploratory Data Analysis
3. Data cleaning
4. Feature and target separation
5. Train-test splitting
6. One-Hot Encoding
7. Feature scaling
8. Linear Regression
9. Decision Tree Regression
10. Random Forest Regression
11. Model comparison
12. Hyperparameter optimization
13. Model evaluation
14. Model saving using Joblib
15. Streamlit deployment

## Model Performance

Optimized Random Forest test results:

| Metric | Score |
|---|---:|
| MAE | 2371.48 |
| MSE | 17765029.79 |
| RMSE | 4214.86 |
| R² Score | 0.9033 |

The model explains approximately 90.33% of the variance in the test data. R² is not the same as prediction accuracy.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/medical-insurance-cost-prediction.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
Medical_Insurance_Cost_Prediction/
├── 01_EDA.ipynb
├── app.py
├── insurance_model.pkl
├── insurance[1].csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Live Demo

https://medical-insurance-cost-prediction-qjhfcaaorng3rnhd3xqpnp.streamlit.app

## Future Improvements

- Improve dashboard design
- Add prediction history
- Explore additional regression models
- Improve deployment and monitoring

## Disclaimer

This project is for educational purposes. Predicted charges are estimates and are not actual insurance quotations.
