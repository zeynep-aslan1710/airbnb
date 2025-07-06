from data_loader import *
from review_processing import *
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")
output_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment.csv")


reviews = load_reviews(
        reviews_path=reviews_path
    )

def run_sentiment_pipeline():
    print("Running sentiment pipeline...")

    reviews_cleaned = preprocess_reviews(reviews, detect_language=True)
    reviews_with_sentiment = calculate_sentiment(reviews_cleaned)
    avg_sentiment = aggregate_sentiment_by_listing(reviews_with_sentiment)

    avg_sentiment.to_csv(output_path, index=False)
    print(f"Saved avg sentiment to: {output_path}")
    print(f"\n Final dataset shape: {avg_sentiment.shape[0]} rows x {avg_sentiment.shape[1]} columns")
    print("Preprocessing pipeline finished successfully!")

if __name__ == "__main__":
    run_sentiment_pipeline()



