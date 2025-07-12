import pandas as pd
import ast

def show_head(df, n=5):
    pd.set_option('display.max_columns', len(df.columns))
    pd.set_option('display.max_rows', 100)
    print(df.head(n))

def basic_listing_stats(df):
    print(f"The dataset contains {len(df)} Airbnb listings")


def clean_dataset(df, missing_threshold=0.3, drop_irrelevant=True, verbose=True):
    df = df.copy()

    if drop_irrelevant:
        irrelevant_cols = [
            'host_id', 'last_scraped', 'source', 'host_name', 'host_about',
            'name', 'summary', 'neighborhood_overview', 'neighbourhood_right',
            'picture_url', 'host_picture_url', 'listing_url', 'host_url',
            'calendar_updated', 'calendar_last_scraped', 'scrape_id',
            'license', 'smart_location', 'country', 'country_code', 'market',
            'experiences_offered', 'host_thumbnail_url', 'host_location', 'bathrooms_text',
            'host_neighbourhood', 'host_verifications', 'street', 'zipcode', 'neighbourhood_group', 'neighbourhood',
            'minimum_minimum_nights', 'maximum_minimum_nights', 'minimum_maximum_nights','maximum_maximum_nights','minimum_nights_avg_ntm',
            'maximum_nights_avg_ntm', 'has_availability','number_of_reviews_ly',
            'availability_eoy',
            'estimated_revenue_l365d'  # target leakage

        ]
        existing_irrelevant = [col for col in irrelevant_cols if col in df.columns]
        df.drop(columns=existing_irrelevant, inplace=True)
        if verbose and existing_irrelevant:
            print(f"Dropped irrelevant columns: {existing_irrelevant}")

    # 1. Drop completely empty columns
    empty_cols = df.columns[df.isnull().mean() == 1.0].tolist()
    df.drop(columns=empty_cols, inplace=True)
    if verbose and empty_cols:
        print(f"Dropped empty columns: {empty_cols}")

    # 2. Drop columns with too many missing values
    too_many_missing = df.columns[df.isnull().mean() > missing_threshold].tolist()
    df.drop(columns=too_many_missing, inplace=True)
    if verbose and too_many_missing:
        print(f"Dropped columns with >{int(missing_threshold * 100)}% missing: {too_many_missing}")

    # 3. Drop columns with a single unique value
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    df.drop(columns=constant_cols, inplace=True)
    if verbose and constant_cols:
        print(f"Dropped constant columns: {constant_cols}")

    # 4. Fill missing values
    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue
        if df[col].dtype in ['float64', 'int64']:
            fill_value = df[col].median()
        else:
            fill_value = df[col].mode().iloc[0]
        df[col] = df[col].fillna(fill_value)

        if verbose:
            print(
                f"Filled missing values in '{col}' with {'median' if df[col].dtype in ['float64', 'int64'] else 'mode'}")

    return df



def process_text_features(listings):
    """Metin ?zelliklerini i?le"""
    print("Processing text features...")

    # A??klama uzunlu?u
    listings['description_length'] = listings['description'].str.len()
    listings['description_word_count'] = listings['description'].str.split().str.len()

    # Sentiment analizi i?in basit yakla??m
    positive_words = ['amazing', 'beautiful', 'perfect', 'excellent', 'wonderful', 'great', 'love']
    negative_words = ['bad', 'terrible', 'awful', 'horrible', 'poor', 'dirty']

    listings['positive_words'] = listings['description'].str.lower().apply(
        lambda x: sum(1 for word in positive_words if word in str(x))
    )
    listings['negative_words'] = listings['description'].str.lower().apply(
        lambda x: sum(1 for word in negative_words if word in str(x))
    )
    return listings

def convert_tf_columns(df, verbose=True):
    df = df.copy()
    tf_cols = []

    for col in df.columns:
        if df[col].dtype == 'object':
            unique_vals = df[col].dropna().unique()
            if set(unique_vals) == {'t', 'f'} or set(unique_vals) == {'f', 't'}:
                tf_cols.append(col)
                df[col] = df[col].map({'t': 1, 'f': 0})

    if verbose and tf_cols:
        print(f"Converted t/f columns to binary (0/1): {tf_cols}")

    return df

def generate_time_features(df, reference_date='2025-03-15', verbose=True):
    df = df.copy()
    ref_date = pd.to_datetime(reference_date)

    if 'host_since' in df.columns:
        df['host_since'] = pd.to_datetime(df['host_since'], errors='coerce')
        df['host_since_days_since'] = (ref_date - df['host_since']).dt.days
        if verbose:
            print("Processed 'host_since' to host_since_days_since.")

    for col in ['first_review', 'last_review']:
        if col not in df.columns:
            continue
        df[col] = pd.to_datetime(df[col], errors='coerce')
        df[f"{col}_days_since"] = (ref_date - df[col]).dt.days
        if verbose:
            print(f"Processed '{col}' to numeric days since column.")

    return df

def group_amenities(df, amenities_col='amenities', verbose=True):
    df = df.copy()


    def safe_parse_amenities(x):
        if isinstance(x, list):
            return x
        if isinstance(x, str):
            try:
                parsed = ast.literal_eval(x)
                return parsed if isinstance(parsed, list) else []
            except Exception:
                return []
        return []

    df[amenities_col] = df[amenities_col].apply(safe_parse_amenities)

    # Groups
    groups = {
        'basics': ['Kitchen', 'Essentials', 'Hot water', 'Heating', 'Air conditioning', 'Shampoo', 'Hangers',
                   'Hair dryer', 'Iron'],
        'technology': ['Wifi', 'TV', 'Ethernet connection', 'Sound system', 'Laptop-friendly workspace'],
        'parking': ['Free parking on premises', 'Free street parking', 'Paid parking off premises'],
        'pet_family': ['Pets allowed', 'Crib', 'High chair', 'Children books and toys'],
        'cleaning': ['Washer', 'Dryer', 'Cleaning products', 'Dishwasher', 'Bathtub'],
        'luxury_outdoor': ['Pool', 'Gym', 'Balcony', 'Backyard', 'Private backyard', 'BBQ grill',
                           'Hot tub', 'Indoor fireplace'],
        'view': ['Beachfront', 'Lake access', 'Waterfront', 'Mountain view',
                 'City skyline view', 'Courtyard view', 'Garden view', 'River view',
                 'Ski-in/Ski-out', 'Beach access']
    }

    for group_name, keywords in groups.items():
        col_name = f"amenity_{group_name}"
        df[col_name] = df[amenities_col].apply(lambda x: int(any(k in x for k in keywords)))
        if verbose:
            print(f" Created column: {col_name}")

    return df







def group_property_type(df, col='property_type', verbose=True):
    df = df.copy()

    # Group definitions
    groups = {
        'apartment_condo': [
            'Entire rental unit', 'Entire condo', 'Entire apartment', 'Entire serviced apartment',
            'Shared apartment', 'Private room in rental unit', 'Private room in condo', 'Private room in apartment'
        ],
        'house_villa': [
            'Entire home', 'Entire house', 'Entire villa', 'Private room in house', 'Private room in villa'
        ],
        'bnb_hotel': [
            'Private room in bed and breakfast', 'Bed and breakfast', 'Guesthouse',
            'Boutique hotel', 'Hostel', 'Hotel room'
        ],
        'unique_outdoor': [
            'Tiny house', 'Cabin', 'Farm stay', 'Tent', 'Camper/RV', 'Dome', 'Yurt', 'Treehouse'
        ]
    }

    for group_name, keywords in groups.items():
        col_name = f"property_{group_name}"
        df[col_name] = df[col].apply(lambda x: int(x in keywords))
        if verbose:
            print(f"Created property group column: {col_name}")


    known_values = sum([groups[group] for group in groups], [])
    df['property_other'] = df[col].apply(lambda x: int(x not in known_values))

    return df


def group_room_type(df, col='room_type', verbose=True):
    df = df.copy()

    groups = {
        'entire': ['Entire home/apt', 'Entire rental unit', 'Entire condo'],
        'private': ['Private room', 'Private room in rental unit', 'Private room in house', 'Private room in condo'],
        'shared': ['Shared room'],
        'hotel': ['Hotel room']
    }

    for group_name, keywords in groups.items():
        col_name = f"room_{group_name}"
        df[col_name] = df[col].apply(lambda x: int(x in keywords))
        if verbose:
            print(f"Created room type group column: {col_name}")


    known_values = sum(groups.values(), [])
    df['room_other'] = df[col].apply(lambda x: int(x not in known_values))

    return df


def clean_percentage_and_currency_columns(df, verbose=True):
    df = df.copy()

    # 1. columns with %
    percent_cols = [col for col in df.columns if df[col].astype(str).str.contains('%').any()]

    for col in percent_cols:
        df[col] = df[col].astype(str).str.replace('%', '', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if verbose:
            print(f"Converted % column to numeric: {col}")

    # 2. columns with $
    currency_cols = [col for col in df.columns if df[col].astype(str).str.contains(r'[\$,]').any()]

    for col in currency_cols:
        df[col] = df[col].astype(str).str.replace(r'[\$,]', '', regex=True)
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if verbose:
            print(f"Converted $ column to numeric: {col}")

    return df

def encode_host_response_time(df, col='host_response_time', new_col='host_response_time_encoded', fillna_value=-1, verbose=True):
    df = df.copy()

    mapping = {
        'within an hour': 3,
        'within a few hours': 2,
        'within a day': 1,
        'a few days or more': 0
    }

    df[new_col] = df[col].map(mapping)
    df[new_col] = df[new_col].fillna(fillna_value)

    if verbose:
        print(f"Encoded '{col}' into '{new_col}' with mapping: {mapping}")

    return df

def drop_processed_columns(df, drop_cols=None, verbose=True):
    df = df.copy()

    if drop_cols is None:
        drop_cols = [
            'host_since', 'first_review', 'last_review',
            'amenities','room_type','property_type','host_response_time', 'description'
        ]

    existing_to_drop = [col for col in drop_cols if col in df.columns]
    df.drop(columns=existing_to_drop, inplace=True)

    if verbose and existing_to_drop:
        print(f"Dropped processed raw columns: {existing_to_drop}")

    return df

def clean_price_data(listings, verbose=True):

    print("Cleaning price data...")

    # price
    if listings['price'].dtype == 'object':
        listings['price'] = listings['price'].str.replace('$', '').str.replace(',', '')
        listings['price'] = pd.to_numeric(listings['price'], errors='coerce')

    # price outlier cleanup
    Q1 = listings['price'].quantile(0.25)
    Q3 = listings['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    listings = listings[(listings['price'] >= 10) & (listings['price'] <= upper_bound)]

    print(f"Removed {len(listings[listings['price'] <= 10])} listings with price <= $10")
    print(f"Price range: ${listings['price'].min():.2f} - ${listings['price'].max():.2f}")

    return listings






