import xgboost
from xgboost import XGBRegressor

def build_xgboost_model():
    """
    Returns an untrained XGBoost Regressor.
    """
    return XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)


from sklearn.ensemble import RandomForestRegressor

def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, random_state=42)


from sklearn.neural_network import MLPRegressor

def build_mlp_model():
    """
    Returns an untrained MLP Regressor with default hidden layers.
    """
    return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)


from sklearn.linear_model import LinearRegression

def build_linear_model():
    """
    Returns an untrained Linear Regression model.
    """
    return LinearRegression()


