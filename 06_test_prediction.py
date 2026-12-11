
import os
import joblib
import pandas as pd

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Saved model path
model_path = os.path.join(
    BASE_DIR,
    "models",
    "sales_prediction_model.joblib"
)

# Check model availability
if not os.path.exists(model_path):
    print("ERROR: Trained model not found!")
    print("Please run 05_model_training.py first.")
    raise SystemExit

# Load trained model
model = joblib.load(model_path)

print("\n========== SALES PREDICTION SYSTEM ==========")

while True:

    print("\nEnter the product details below:")

    product = input("Product: ").strip()
    category = input("Category: ").strip()

    try:
        quantity = int(input("Quantity: "))
        unit_price = float(input("Unit Price: "))
    except ValueError:
        print("Please enter valid numbers for quantity and unit price.")
        continue

    region = input("Region: ").strip()
    customer_type = input("Customer Type: ").strip()

    # Prepare input data
    input_data = pd.DataFrame([{
        "Product": product,
        "Category": category,
        "Quantity": quantity,
        "Unit_Price": unit_price,
        "Region": region,
        "Customer_Type": customer_type
    }])

    # Predict sales
    predicted_sales = model.predict(input_data)[0]

    print("\n========== PREDICTION RESULT ==========")
    print("Product:", product)
    print("Quantity:", quantity)
    print("Unit Price:", unit_price)
    print("Predicted Sales: Rs.", round(predicted_sales, 2))

    # Continue or exit
    choice = input("\nDo you want another prediction? (yes/no): ").strip().lower()

    if choice != "yes":
        print("\nThank you for using the Sales Prediction System!")
        break
