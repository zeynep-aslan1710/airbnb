import pandas as pd
import os
import matplotlib.pyplot as plt

from models.linear_model import build_linear_model
from models.mlp_model import build_mlp_model
from models.xgboost_model import build_xgboost_model, build_random_forest_model
from train_model import train_and_evaluate

BASE_DIR = os.path.dirname(os.getcwd())
listings_path = os.path.join(BASE_DIR, "data", "processed", "listings_processed.csv")
plot_dir = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(plot_dir, exist_ok=True)

# Load data
data = pd.read_csv(listings_path)
data = data.dropna()
data = data.drop(columns=['id', 'neighbourhood_cleansed','room_other'])
X = data.drop(columns=['price'])
y = data['price']


# Normalize
def normalize(X):
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    return (X - means) / stds, means, stds


X_norm, _, _ = normalize(X)
nan_summary = X_norm.isna().sum()
print(nan_summary[nan_summary > 0])


models = {
    "linear_regression": build_linear_model(),
    "mlp": build_mlp_model(),
    "xgboost": build_xgboost_model(),
    "randomforest":build_random_forest_model()

}

results = {}

for name, model in models.items():
    mse, r2, y_true, y_pred = train_and_evaluate(model, X_norm, y, name)
    results[name] = (y_true, y_pred)

    print(f"Model: {name}")
    print(f"→ Mean Squared Error (MSE): {mse:.2f}")
    print(f"→ R² Score: {r2:.4f}\n")

    # Plot
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title(f"{name} — True vs Predicted")
    plt.savefig(os.path.join(plot_dir, f"{name}_results.png"))
    plt.close()


    # Plot
    plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title(f"{name} — True vs Predicted")
    plt.savefig(os.path.join(plot_dir, f"{name}_results.png"))
    plt.close()
