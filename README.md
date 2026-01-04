# House Price Prediction Using Linear Regression

This project implements a complete **House Price Prediction System**
using **Linear Regression** and **Scikit-learn Pipeline**.
The model predicts house prices based on **square footage, number of bedrooms,
and number of bathrooms** using the Kaggle *House Prices* dataset.

---

## 📌 Project Objectives

- Perform exploratory data analysis (EDA)
- Engineer meaningful features
- Train a Linear Regression model
- Evaluate model performance using regression metrics
- Automatically save all generated plots
- Save and load the trained model for reuse

---

## 📊 Dataset Information

**Dataset Name:** House Prices – Advanced Regression Techniques  
**Source:** Kaggle  
**Link:**  
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

### Features Used
- GrLivArea – Above ground living area (in square feet)
- BedroomAbvGr – Number of bedrooms above ground
- TotalBaths – Sum of FullBath and HalfBath

### Target Variable
- SalePrice – Final house sale price

---

## 📁 Project Structure

project_folder/
│
├── train.csv
├── HousePricePrediction.py
├── requirements.txt
├── house_price_linear_regression.joblib
│
└── generated_images/
    ├── living_area_vs_sale_price.png
    ├── bedrooms_vs_sale_price.png
    └── actual_vs_predicted_prices.png

---

## ⚙️ Installation & Setup

### Install Required Packages
pip install -r requirements.txt

### Download Dataset
- Download train.csv from Kaggle
- Place it in the project folder

---

## ▶️ How to Run

python HousePricePrediction.py

---

## 📈 Evaluation Metrics

- Mean Squared Error (MSE)
- R² Score

---

## 💾 Model Persistence

The trained model is saved as:
house_price_linear_regression.joblib

---

## 👨‍💻 Author

Shubham Londhe  
Date: 10/11/2025
