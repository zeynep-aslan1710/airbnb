import pandas as pd
import os


BASE_DIR = os.path.dirname(os.getcwd())

listings_path = os.path.join(BASE_DIR, "data", "processed", "listings_processed.csv")
sentiment_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment.csv")
geojson_path=os.path.join(BASE_DIR, "data", "raw", "neighbourhoods.geojson")
plot_dir = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(plot_dir, exist_ok=True)

data = pd.read_csv(listings_path)
data= data.drop(columns=['id','neighbourhood_cleansed'])

# Normalize
def normalize(X):
    """
    Z-score normalize each column of X: subtract mean and divide by std.
    Returns: (X_norm, means, stds)
    """
    means = X.mean(axis=0)
    stds  = X.std(axis=0)
    X_norm = (X - means) / stds
    return X_norm, means, stds

# Apply normalization to all features (leaving out the target column)
X = data.drop(columns=['price'])
X_norm, means, stds = normalize(X)

# Print means and standard deviations of the first five features before and after
print("Before normalization:")
print(pd.DataFrame({'mean': means[:5], 'std': stds[:5]}))
print("\nAfter normalization (should be mean≈0, std≈1):")
print(pd.DataFrame({
    'mean': X_norm.iloc[:, :5].mean().values,
    'std':  X_norm.iloc[:, :5].std().values
}, index=means.index[:5]))