from xgboost import XGBRegressor

def build_xgboost_model():
    """
    Returns an untrained XGBoost Regressor.
    """
    return XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)


from sklearn.ensemble import RandomForestRegressor

def build_random_forest_model():
    return RandomForestRegressor(n_estimators=100, random_state=42)
