import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import os

def train_and_evaluate(model, X, y, model_name, output_dir="outputs/models"):
    os.makedirs(output_dir, exist_ok=True)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    mse = mean_squared_error(y_val, y_pred)
    print(f"{model_name} - Validation MSE: {mse:.2f}")

    model_path = os.path.join(output_dir, f"{model_name}.pkl")
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")

    return mse, y_val, y_pred
