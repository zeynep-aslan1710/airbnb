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
            'host_id', 'last_scraped', 'source', 'host_name', 'host_about', 'host_response_rate', 'host_listings_count', 'availability_30',
            'name', 'summary', 'neighborhood_overview', 'neighbourhood_right', 'availability_60', 'availability_90',
            'picture_url', 'host_picture_url', 'listing_url', 'host_url',
            'calendar_updated', 'calendar_last_scraped', 'scrape_id',
            'license', 'smart_location', 'country', 'country_code', 'market',
            'experiences_offered', 'host_thumbnail_url', 'host_location', 'bathrooms_text',
            'host_neighbourhood', 'host_verifications', 'street', 'zipcode', 'neighbourhood_group', 'neighbourhood',
            'minimum_minimum_nights', 'maximum_minimum_nights', 'minimum_maximum_nights','maximum_maximum_nights','minimum_nights_avg_ntm',
            'maximum_nights_avg_ntm', 'has_availability','number_of_reviews_ly',
            'availability_eoy',
            'estimated_revenue_l365d', # target leakage
            'calculated_host_listings_count_entire_homes', 'calculated_host_listings_count_private_rooms', 'calculated_host_listings_count_shared_rooms'

        ]
        existing_irrelevant = [col for col in irrelevant_cols if col in df.columns]
        df.drop(columns=existing_irrelevant, inplace=True)
        if verbose and existing_irrelevant:
            print(f"Dropped irrelevant columns: {existing_irrelevant}")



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

from sklearn.preprocessing import LabelEncoder

def label_encode_dominant_amenity_group(df, amenities_col='amenities', new_col='dominant_amenity_group',
                                            verbose=True):
        df = df.copy()

        import ast

        def safe_parse_amenities(x):
            if isinstance(x, list):
                return x
            if isinstance(x, str):
                try:
                    parsed = ast.literal_eval(x)
                    return parsed if isinstance(parsed, list) else []
                except:
                    return []
            return []

        df[amenities_col] = df[amenities_col].apply(safe_parse_amenities)

        amenity_groups = {

        'tech': [

            'Wifi', 'TV', 'HDTV', 'Sound system', 'Bluetooth sound system',

            'Smart lock', 'Ethernet connection', 'Streaming service', 'TV with'

        ],

        'luxury': [

            'Hot tub', 'Private pool', 'Sauna', 'Gym', 'Indoor fireplace', 'Balcony',

            'Private backyard', 'Private entrance', 'Luxury', 'Pool', 'View'

        ],

        'family_kid': [

            'Crib', 'High chair', 'Children?s books', 'Baby monitor', 'Changing table',

            'Pack ?n play', 'Booster seat', 'Children?s dinnerware', 'Babysitter recommendations'

        ],

        'cleaning': [

            'Washer', 'Dryer', 'Dishwasher', 'Cleaning products', 'Vacuum', 'Laundry service',

            'Laundromat nearby'

        ],

        'outdoor': [

            'BBQ grill', 'Outdoor dining area', 'Outdoor kitchen', 'Garden view',

            'Backyard', 'Patio or balcony', 'Shared backyard'

        ],

        'parking': [

            'Free parking on premises', 'Free Street parking', 'Paid parking', 'Garage', 'Driveway',

            'Valet parking'

        ],

        'safety': [

            'Smoke alarm', 'Carbon monoxide alarm', 'Fire extinguisher', 'First aid kit',

            'Exterior security cameras on property', 'Lock on bedroom door'

        ],

        'appliances': [

            'Refrigerator', 'Microwave', 'Oven', 'Stove', 'Induction stove',

            'Coffee maker', 'Freezer', 'Blender'

        ],

        'green_natural': [

            'Organic', 'Bio', 'Natural', 'Eco', 'Biologico', 'Botanica', 'Made in Italy',

            'Olive oil' ]



        }

        def find_dominant_group(amenity_list):
            scores = {group: sum(1 for a in amenity_list if a in keywords) for group, keywords in
                      amenity_groups.items()}
            max_group = max(scores, key=scores.get)
            return max_group if scores[max_group] > 0 else 'none'

        df[new_col] = df[amenities_col].apply(find_dominant_group)

        # Label encode dominant group
        le = LabelEncoder()
        df[new_col + '_encoded'] = le.fit_transform(df[new_col]).astype(int)

        if verbose:
            print(f"Label encoded dominant amenity group. Mapping:")
            for group, code in zip(le.classes_, le.transform(le.classes_)):
                print(f"  {group}: {code}")

        return df







from sklearn.preprocessing import LabelEncoder

def label_encode_property_type(df, col='property_type', verbose=True):
    # ?nce gruplar? tan?mla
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


    def map_property_type(value):
        for group, values in groups.items():
            if value in values:
                return group
        return 'other'


    df['property_group'] = df[col].apply(map_property_type)

    # label encode
    le = LabelEncoder()
    df['property_group_encoded'] = le.fit_transform(df['property_group']).astype(int)

    if verbose:
        print("Label encoding mapping:")
        for group, label in zip(le.classes_, le.transform(le.classes_)):
            print(f"  {group}: {label}")

    return df


from sklearn.preprocessing import LabelEncoder

def label_encode_room_type(df, col='room_type', new_col='room_type_encoded', verbose=True):
    df = df.copy()

    # Gruplar? tan?mla
    groups = {
        'entire': ['Entire home/apt', 'Entire rental unit', 'Entire condo'],
        'private': ['Private room', 'Private room in rental unit', 'Private room in house', 'Private room in condo'],
        'shared': ['Shared room'],
        'hotel': ['Hotel room']
    }

    # Her sat?r i?in hangi gruba ait oldu?unu bul
    def map_room_group(x):
        for group, values in groups.items():
            if x in values:
                return group
        return 'other'

    df['room_group'] = df[col].apply(map_room_group)

    # Label encoding
    le = LabelEncoder()
    df[new_col] = le.fit_transform(df['room_group'].fillna('other')).astype(int)

    if verbose:
        print(f"Label encoded '{col}' into '{new_col}' with mapping:")
        for group, code in zip(le.classes_, le.transform(le.classes_)):
            print(f"  {group}: {code}")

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
            'amenities','room_type','property_type','host_response_time', 'description',
            'neighbourhood_group_cleansed', 'neighbourhood_left', 'dominant_amenity_group', 'property_group',
            'room_group'
        ]

    existing_to_drop = [col for col in drop_cols if col in df.columns]
    df.drop(columns=existing_to_drop, inplace=True)

    if verbose and existing_to_drop:
        print(f"Dropped processed raw columns: {existing_to_drop}")

    return df








