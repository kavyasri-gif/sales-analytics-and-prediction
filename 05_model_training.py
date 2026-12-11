
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
file_path = os.path.join(
    BASE_DIR,
    "dataset",
    "cleaned_sales_data.csv"
)

# Model save folder
models_path = os.path.join(BASE_DIR, "models")
os.makedirs(models_path, exist_ok=True)

# Load dataset
df = pd.read_csv(file_path)

print("\n========== MACHINE LEARNING MODEL TRAINING ==========")

# Select input features
features = [
    "Product",
    "Category",
    "Quantity",
    "Unit_Price",
    "Region",
    "Customer_Type"
]

target = "Sales"

X = df[features]
y = df[target]

# Categorical and numerical columns
categorical_features = [
    "Product",
    "Category",
    "Region",
    "Customer_Type"
]

numerical_features = [
    "Quantity",
    "Unit_Price"
]

# Convert categorical data into numerical format
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Create machine learning pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                random_state=42
            )
        )
    ]
)

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Train model
print("\nTraining model...")
model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Compare actual and predicted sales
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": np.round(y_pred, 2)
})

print("\n========== ACTUAL VS PREDICTED SALES ==========")
print(results.head(10))

# Save model
model_file = os.path.join(
    models_path,
    "sales_prediction_model.joblib"
)

joblib.dump(model, model_file)

print("\nModel saved successfully!")
print("Saved location:", model_file)

print("\n========== MODEL TRAINING COMPLETED SUCCESSFULLY ==========")
