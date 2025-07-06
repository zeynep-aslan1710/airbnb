from textblob import TextBlob
import pandas as pd
from langdetect import detect
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")
english_path = os.path.join(BASE_DIR, "data", "processed", "english_only_reviews.csv")
output_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment.csv")


def filter_english_reviews(df, output_path="data/processed/english_only_reviews.csv", verbose=True):
    """
    Filters out non-English or empty comments from a reviews DataFrame,
    saves the result to a CSV file if it doesn't already exist.

    Parameters:
        df (pd.DataFrame): Input reviews DataFrame.
        output_path (str): Path to save or load English-only reviews.
        verbose (bool): Print progress if True.

    Returns:
        pd.DataFrame: English-only reviews.
    """

    # Check if already saved
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ English-only reviews already exist at: {output_path}")
        return pd.read_csv(output_path)

    # Remove rows with missing comments
    reviews = df[df['comments'].notna()].copy()

    # Language detection
    def is_english(text):
        try:
            return detect(str(text)) == 'en'
        except:
            return False

    reviews['is_english'] = reviews['comments'].apply(is_english)

    # Filter for English comments
    english_only_reviews = reviews[reviews['is_english']].copy()
    english_only_reviews.drop(columns=['is_english'], inplace=True)

    # Save result
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    english_only_reviews.to_csv(output_path, index=False)

    if verbose:
        print(f"✓ Filtered and saved English-only reviews to: {output_path}")

    return english_only_reviews




def calculate_sentiment(df, output_path="data/processed/reviews_with_sentiment.csv", verbose=True):
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ Sentiment scores already exist at: {output_path}")
        return pd.read_csv(output_path)

    df = df.copy()
    df['sentiment_score'] = df['comments'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    if verbose:
        print("✓ Calculated and saved sentiment polarity scores.")

    return df


def aggregate_sentiment_by_listing(df, output_path="data/processed/avg_sentiment.csv", verbose=True):
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ Aggregated sentiment already exists at: {output_path}")
        return pd.read_csv(output_path)

    agg_df = df.groupby('listing_id').agg(
        avg_sentiment=('sentiment_score', 'mean'),
        sentiment_review_count=('id', 'count')
    ).reset_index()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    agg_df.to_csv(output_path, index=False)

    if verbose:
        print("✓ Aggregated and saved average sentiment per listing.")

    return agg_df







