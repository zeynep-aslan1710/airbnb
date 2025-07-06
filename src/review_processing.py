from langdetect import detect
from textblob import TextBlob

def preprocess_reviews(reviews_df, detect_language=False, verbose=True):
    df = reviews_df.copy()
    df['comments'] = df['comments'].astype(str)
    df = df[df['comments'].str.strip().str.len() > 0]

    if detect_language:
        try:

            df['language'] = df['comments'].apply(lambda x: detect(str(x)))
            df = df[df['language'] == 'en']
        except ImportError:
            print("langdetect not installed.")

    if verbose:
        print(f"Preprocessed reviews: {df.shape[0]} rows.")
    return df


def calculate_sentiment(df, text_col='comments', verbose=True):
    df = df.copy()
    df['sentiment_score'] = df[text_col].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    if verbose:
        print("Calculated sentiment polarity for comments.")
    return df


def aggregate_sentiment_by_listing(df, verbose=True):
    df = df.copy()
    agg_df = df.groupby('listing_id').agg(
        avg_sentiment=('sentiment_score', 'mean'),
        sentiment_review_count=('id', 'count')
    ).reset_index()
    if verbose:
        print("Aggregated average sentiment score per listing.")
    return agg_df

