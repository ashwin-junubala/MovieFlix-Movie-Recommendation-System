
import pandas as pd

# Load movies dataset
movies = pd.read_csv("dataset/tmdb_5000_movies.csv")

# Load credits dataset
credits = pd.read_csv("dataset/tmdb_5000_credits.csv")

# Display first 5 movies
print("\nFIRST 5 MOVIES:")
print(movies.head())

# Display dataset shape
print("\nMOVIES DATASET SHAPE:")
print(movies.shape)

# Display column names
print("\nMOVIES DATASET COLUMNS:")
print(movies.columns)

# Display first 5 credits
print("\nFIRST 5 CREDITS:")
print(credits.head())

print("\nDATASETS LOADED SUCCESSFULLY!")
