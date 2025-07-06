import pandas as pd
import geopandas as gpd
from shapely.geometry import Point


def load_data(listing_path, geojson_path, reviews_path, verbose=True):
    listings = pd.read_csv(listing_path)
    reviews = pd.read_csv(reviews_path)
    if verbose:
        print(f"Loaded {listings.shape[0]} listings with {listings.shape[1]} columns.")

    if geojson_path:
        try:
            gdf = gpd.read_file(geojson_path)
            gdf = gdf.explode(index_parts=False).reset_index(drop=True)
            df_gdf = gpd.GeoDataFrame(
                listings,
                geometry=[Point(xy) for xy in zip(listings.longitude, listings.latitude)],
                crs=gdf.crs
            )
            listings = gpd.sjoin(df_gdf, gdf, how='left', predicate='within').drop(columns=['geometry', 'index_right'])
            if 'name' in listings.columns and 'neighbourhood' not in listings.columns:
                listings.rename(columns={'name': 'neighbourhood'}, inplace=True)
            if verbose:
                print("Neighbourhoods spatially joined.")
        except Exception as e:
            print(f"[load_data] GeoJSON load failed: {e}")


    return listings, reviews

