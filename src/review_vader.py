import pandas as pd
import os
from langdetect import detect
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# VADER sözlüğünü indir (sadece bir kez gerek)
nltk.download('vader_lexicon')
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")
english_path = os.path.join(BASE_DIR, "data", "processed", "english_only_reviews.csv")
output_path = os.path.join(BASE_DIR, "data", "processed", "avg_sentiment_vader.csv")


def filter_english_reviews(df, output_path="data/processed/english_only_reviews.csv", verbose=True):
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ English-only reviews already exist at: {output_path}")
        return pd.read_csv(output_path)

    reviews = df[df['comments'].notna()].copy()

    def is_english(text):
        try:
            return detect(str(text)) == 'en'
        except:
            return False

    reviews['is_english'] = reviews['comments'].apply(is_english)
    english_only_reviews = reviews[reviews['is_english']].copy()
    english_only_reviews.drop(columns=['is_english'], inplace=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    english_only_reviews.to_csv(output_path, index=False)

    if verbose:
        print(f"✓ Filtered and saved English-only reviews to: {output_path}")

    return english_only_reviews


def calculate_vader_sentiment(df, output_path="data/processed/reviews_with_vader_sentiment.csv", verbose=True):
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ VADER sentiment scores already exist at: {output_path}")
        return pd.read_csv(output_path)

    sia = SentimentIntensityAnalyzer()
    df = df.copy()
    df['vader_score'] = df['comments'].apply(lambda x: sia.polarity_scores(str(x))['compound'])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    if verbose:
        print("✓ Calculated and saved VADER sentiment scores.")

    return df


def aggregate_vader_sentiment_by_listing(df, output_path="data/processed/avg_sentiment_vader.csv", verbose=True):
    if os.path.exists(output_path):
        if verbose:
            print(f"✓ Aggregated VADER sentiment already exists at: {output_path}")
        return pd.read_csv(output_path)

    agg_df = df.groupby('listing_id').agg(
        avg_sentiment_vader=('vader_score', 'mean'),
        sentiment_review_count=('id', 'count')
    ).reset_index()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    agg_df.to_csv(output_path, index=False)

    if verbose:
        print("✓ Aggregated and saved average VADER sentiment per listing.")

    return agg_df
