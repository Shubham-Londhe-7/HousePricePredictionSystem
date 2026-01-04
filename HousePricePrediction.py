#############################################################################################################
# Required Python Packages
#############################################################################################################
import pandas as pd
import numpy as np
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


#############################################################################################################
# File Paths
#############################################################################################################
INPUT_PATH = "train.csv"
MODEL_PATH = "house_price_linear_regression.joblib"
IMAGE_DIR = "generated_images"


#############################################################################################################
# Headers
#############################################################################################################
FEATURE_HEADERS = ['GrLivArea', 'BedroomAbvGr', 'TotalBaths']
TARGET_HEADER = 'SalePrice'


#############################################################################################################
# Function name :       create_image_directory
# Description :         Create directory to store generated plots
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def create_image_directory():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"\nImage directory created : {IMAGE_DIR}")
    else:
        print(f"\nImage directory already exists : {IMAGE_DIR}")


#############################################################################################################
# Function name :       save_plot
# Description :         Save matplotlib plot into image directory
# Input :               File name
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def save_plot(file_name):
    path = os.path.join(IMAGE_DIR, file_name)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"Plot saved : {path}")


#############################################################################################################
# Function name :       dataset_statistics
# Description :         Display comprehensive dataset statistics
# Input :               Dataset
# Output :              Statistical summary printed to console
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def dataset_statistics(dataset):
    border = '-' * 120
    print(border)
    print("DATASET STATISTICS")
    print(border)
    print(f"Dataset Shape : {dataset.shape}")
    print("\nFirst 5 Records:")
    print(dataset.head())
    print("\nNull Values:")
    print(dataset.isnull().sum())
    print("\nStatistical Summary:")
    print(dataset.describe())
    print(border)


#############################################################################################################
# Function name :       feature_engineering
# Description :         Create derived features for modeling
# Input :               Dataset
# Output :              Dataset with new features
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def feature_engineering(dataset):
    dataset['TotalBaths'] = dataset['FullBath'] + dataset['HalfBath']
    return dataset


#############################################################################################################
# Function name :       visualize_data
# Description :         Perform exploratory data analysis and save plots
# Input :               Dataset
# Output :              Saved & displayed plots
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def visualize_data(dataset):
    # Plot 1: Living Area vs Sale Price
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='GrLivArea', y='SalePrice', data=dataset)
    plt.title("Living Area vs Sale Price")
    save_plot("living_area_vs_sale_price.png")
    plt.show()

    # Plot 2: Bedrooms vs Sale Price
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='BedroomAbvGr', y='SalePrice', data=dataset)
    plt.title("Bedrooms vs Sale Price")
    save_plot("bedrooms_vs_sale_price.png")
    plt.show()


#############################################################################################################
# Function name :       split_dataset
# Description :         Split dataset into training and testing sets
# Input :               X, Y
# Output :              X_train, X_test, Y_train, Y_test
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def split_dataset(X, Y, test_percentage=0.2, random_state=42):
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_percentage, random_state=random_state
    )

    print("\nDataset Split Successful")
    print(f"X_train : {X_train.shape}")
    print(f"X_test  : {X_test.shape}")
    print(f"Y_train : {Y_train.shape}")
    print(f"Y_test  : {Y_test.shape}")

    return X_train, X_test, Y_train, Y_test


#############################################################################################################
# Function name :       build_pipeline
# Description :         Build preprocessing + Linear Regression pipeline
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def build_pipeline():
    pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', MinMaxScaler()),
        ('regressor', LinearRegression())
    ])
    return pipeline


#############################################################################################################
# Function name :       train_pipeline
# Description :         Train the regression pipeline
# Input :               Pipeline, training data
# Output :              Trained pipeline
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def train_pipeline(pipeline, X_train, Y_train):
    print("\nTraining Linear Regression Model...")
    pipeline.fit(X_train, Y_train)
    print("Model Training Completed")
    return pipeline


#############################################################################################################
# Function name :       evaluate_model
# Description :         Evaluate regression model and save result plot
# Input :               Model, test data
# Output :              MSE and R2 score
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def evaluate_model(model, X_test, Y_test):
    predictions = model.predict(X_test)

    mse = mean_squared_error(Y_test, predictions)
    r2 = r2_score(Y_test, predictions)

    print("\nMODEL EVALUATION")
    print(f"Mean Squared Error : {mse:.2f}")
    print(f"R2 Score           : {r2:.3f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(Y_test, predictions, alpha=0.6)
    plt.xlabel("Actual Sale Price")
    plt.ylabel("Predicted Sale Price")
    plt.title("Actual vs Predicted House Prices")
    save_plot("actual_vs_predicted_prices.png")
    plt.show()


#############################################################################################################
# Function name :       save_model
# Description :         Save trained model
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def save_model(model, path=MODEL_PATH):
    joblib.dump(model, path)
    print(f"\nModel saved at : {path}")


#############################################################################################################
# Function name :       load_model
# Description :         Load saved model
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def load_model(path=MODEL_PATH):
    model = joblib.load(path)
    print(f"\nModel loaded from : {path}")
    return model


#############################################################################################################
# Function name :       main
# Description :         Program execution starts here
# Author :              Shubham Londhe
# Date :                10/11/2025
#############################################################################################################
def main():
    border = '-' * 120
    print(border)
    print(" " * 40 + "HOUSE PRICE PREDICTION MODEL")
    print(border)

    # Create folder for plots
    create_image_directory()

    # Load dataset
    dataset = pd.read_csv(INPUT_PATH)

    # Dataset statistics
    dataset_statistics(dataset)

    # Feature engineering
    dataset = feature_engineering(dataset)

    # Visualization
    visualize_data(dataset)

    # Prepare features and target
    X = dataset[FEATURE_HEADERS]
    Y = dataset[TARGET_HEADER]

    # Split dataset
    X_train, X_test, Y_train, Y_test = split_dataset(X, Y)

    # Build & train model
    pipeline = build_pipeline()
    trained_model = train_pipeline(pipeline, X_train, Y_train)

    # Evaluate model
    evaluate_model(trained_model, X_test, Y_test)

    # Save & load model
    save_model(trained_model)
    load_model()

    print(border)
    print(" " * 45 + "PROGRAM TERMINATED")
    print(border)


#############################################################################################################
# Application Starter
#############################################################################################################
if __name__ == "__main__":
    main()
