from sklearn.neural_network import MLPRegressor

def build_mlp_model():
    """
    Returns an untrained MLP Regressor with default hidden layers.
    """
    return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
