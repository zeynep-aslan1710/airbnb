import pandas as pd
import os
import matplotlib.pyplot as plt

from models.linear_model import build_linear_model
from models.mlp_model import build_mlp_model
from models.xgboost_model import build_xgboost_model, build_random_forest_model
from train_model import train_and_evaluate
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(os.getcwd())
listings_path = os.path.join(BASE_DIR, "data", "processed", "listings_processed.csv")
plot_dir = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(plot_dir, exist_ok=True)

# Load data
data = pd.read_csv(listings_path)
data = data.dropna()
data = data.drop(columns=['id', 'neighbourhood_cleansed','room_other','latitude', 'longitude'])
X = data.drop(columns=['price'])
y = data['price']

scaler= StandardScaler()
numeric_columns = [
     'accommodates', 'beds', 'minimum_nights', 'maximum_nights',
    'availability_30', 'availability_60', 'availability_90', 'availability_365',
    'number_of_reviews', 'number_of_reviews_ltm', 'number_of_reviews_l30d',
    'estimated_occupancy_l365d', 'review_scores_rating', 'review_scores_accuracy',
    'review_scores_cleanliness', 'review_scores_checkin', 'review_scores_communication',
    'review_scores_location', 'review_scores_value', 'reviews_per_month',
    'first_review_days_since', 'last_review_days_since', 'positive_words', 'negative_words']

X[numeric_columns]=scaler.fit_transform(X[numeric_columns])



# Normalize
#def normalize(X):
 #   means = X.mean(axis=0)
  #  stds = X.std(axis=0)
   # return (X - means) / stds, means, stds


#X_norm, _, _ = normalize(X)
#nan_summary = X_norm.isna().sum()
#print(nan_summary[nan_summary > 0])


models = {
    "linear_regression": build_linear_model(),
    "mlp": build_mlp_model(),
    "xgboost": build_xgboost_model(),
    "randomforest":build_random_forest_model()

}

results = {}

for name, model in models.items():
    mse, r2, y_true, y_pred = train_and_evaluate(model, X, y, name)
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
