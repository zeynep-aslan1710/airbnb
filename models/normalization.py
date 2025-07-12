from sklearn.preprocessing import StandardScaler
from train_model import train_test_split

def normalization(X):
    numeric_columns = [
     'accommodates', 'beds', 'minimum_nights', 'maximum_nights',
    'availability_30', 'availability_60', 'availability_90', 'availability_365',
    'number_of_reviews', 'number_of_reviews_ltm', 'number_of_reviews_l30d',
    'estimated_occupancy_l365d', 'review_scores_rating', 'review_scores_accuracy',
    'review_scores_cleanliness', 'review_scores_checkin', 'review_scores_communication',
    'review_scores_location', 'review_scores_value', 'reviews_per_month',
    'first_review_days_since', 'last_review_days_since', 'positive_words', 'negative_words'
]

    scaler= StandardScaler
    X_train[numeric_columns]