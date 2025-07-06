from eda import *
from data_loader import *
import os
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project root

listings_path = os.path.join(BASE_DIR, "data", "raw", "listings.csv")
geojson_path = os.path.join(BASE_DIR, "data", "raw", "neighbourhoods.geojson")
reviews_path = os.path.join(BASE_DIR, "data", "raw", "reviews.csv")

def main():
    print("Starting Airbnb data preprocessing pipeline...")


    # 1. Load data
    listings, reviews = load_data(
        listing_path=listings_path,
        geojson_path=geojson_path,
        reviews_path=reviews_path
    )

    # 2. Basic stats
    basic_listing_stats(listings)

    # 3. Clean and preprocess data
    listings = clean_dataset(listings)
    listings = convert_tf_columns(listings)
    listings = clean_percentage_and_currency_columns(listings)
    listings = generate_time_features(listings)
    listings = encode_host_response_time(listings)
    listings = group_amenities(listings)
    listings = group_property_type(listings)
    listings = group_room_type(listings)
    listings = drop_processed_columns(listings)
    listings = listings[(listings['price'] > 0) & (listings['price'] <= 10000)]

    # 4. Save the final processed data
    processed_dir = os.path.join(BASE_DIR, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    listings.to_csv(os.path.join(processed_dir, "listings_processed.csv"), index=False)
    reviews.to_csv(os.path.join(processed_dir, "reviews_raw.csv"), index=False)

    print("Listings data saved to 'data/processed/listings_processed.csv'")
    print("Processed reviews data saved to 'data/processed/reviews_raw.csv'")

    print(f"\n Final dataset shape: {listings.shape[0]} rows x {listings.shape[1]} columns")
    print("Preprocessing pipeline finished successfully!")

if __name__ == "__main__":
    main()