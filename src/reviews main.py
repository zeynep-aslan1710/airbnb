from data_loader import load_reviews
from review_processing import (
    filter_english_reviews,
    calculate_sentiment,
    aggregate_sentiment_by_listing
)
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")
english_reviews_path = os.path.join(BASE_DIR, "data", "processed", "english_only_reviews.csv")
sentiment_path = os.path.join(BASE_DIR, "data", "processed", "reviews_with_sentiment.csv")
avg_sentiment_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment.csv")

def run_sentiment_pipeline():
    print("Running sentiment pipeline...")


    # If avg_sentiment already exists → skip all operations
    if os.path.exists(avg_sentiment_path):
        print(f"✓ Sentiment aggregation already exists at: {avg_sentiment_path}")
        avg_sentiment = pd.read_csv(avg_sentiment_path)
    else:
        # English reviews control
        if os.path.exists(english_reviews_path):
            english_reviews = pd.read_csv(english_reviews_path)
            print(f"✓ Loaded cached English reviews from {english_reviews_path}")
        else:
            reviews = load_reviews(reviews_path=reviews_path)
            english_reviews = filter_english_reviews(reviews)

        # Sentiment calculate
        if os.path.exists(sentiment_path):
            reviews_with_sentiment = pd.read_csv(sentiment_path)
            print(f"✓ Loaded cached sentiment scores from {sentiment_path}")
        else:
            reviews_with_sentiment = calculate_sentiment(english_reviews)

        # Aggregation
        avg_sentiment = aggregate_sentiment_by_listing(reviews_with_sentiment)

    print(f"\n✓ Final dataset shape: {avg_sentiment.shape[0]} rows x {avg_sentiment.shape[1]} columns")
    print("✓ Sentiment analysis pipeline completed successfully.")


if __name__ == "__main__":
    run_sentiment_pipeline()
