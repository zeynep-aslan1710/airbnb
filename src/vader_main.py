from data_loader import load_reviews
from review_vader import *
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")
english_reviews_path = os.path.join(BASE_DIR, "data", "processed", "english_only_reviews.csv")
sentiment_path = os.path.join(BASE_DIR, "data", "processed", "reviews_with_vader_sentiment.csv")
avg_sentiment_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment_vader.csv")

def run_vader_sentiment_pipeline():
    print("Running VADER sentiment pipeline...")

    if os.path.exists(avg_sentiment_path):
        print(f"✓ Sentiment aggregation already exists at: {avg_sentiment_path}")
        avg_sentiment = pd.read_csv(avg_sentiment_path)
    else:
        if os.path.exists(english_reviews_path):
            english_reviews = pd.read_csv(english_reviews_path)
            print(f"✓ Loaded cached English reviews from {english_reviews_path}")
        else:
            reviews = load_reviews(reviews_path=reviews_path)
            english_reviews = filter_english_reviews(reviews)

        if os.path.exists(sentiment_path):
            reviews_with_sentiment = pd.read_csv(sentiment_path)
            print(f"✓ Loaded cached VADER sentiment scores from {sentiment_path}")
        else:
            reviews_with_sentiment = calculate_vader_sentiment(english_reviews)

        avg_sentiment = aggregate_vader_sentiment_by_listing(reviews_with_sentiment)

    print(f"\n✓ Final dataset shape: {avg_sentiment.shape[0]} rows x {avg_sentiment.shape[1]} columns")
    print("✓ VADER sentiment analysis pipeline completed successfully.")


if __name__ == "__main__":
    run_vader_sentiment_pipeline()
