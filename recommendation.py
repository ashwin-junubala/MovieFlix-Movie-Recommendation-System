
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load movie data
MOVIE_FILE = BASE_DIR / "movies.pkl"

with open(MOVIE_FILE, "rb") as file:
    movies = pickle.load(file)

# Rename title_x to title if required
movies.rename(columns={"title_x": "title"}, inplace=True)

# Clean movie data
movies["title"] = movies["title"].fillna("").astype(str)
movies["tags"] = movies["tags"].fillna("").astype(str)

# Generate TF-IDF matrix
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = vectorizer.fit_transform(movies["tags"])


# Recommendation function
def recommend(movie_name):

    movie_name = movie_name.strip().lower()

    matches = movies[
        movies["title"].str.strip().str.lower() == movie_name
    ]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    # Calculate similarity only for the selected movie
    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort movies by similarity
    movie_list = sorted(
        enumerate(similarity_scores),
        key=lambda x: x[1],
        reverse=True
    )

    recommended_movies = []

    for index, score in movie_list[1:6]:

        title = movies.iloc[index]["title"]

        if title:
            recommended_movies.append(title)

    return recommended_movies


if __name__ == "__main__":

    print("MovieFlix recommendation model loaded successfully!")

    print("\nRecommendations for Avatar:")

    for movie in recommend("Avatar"):
        print(movie)
