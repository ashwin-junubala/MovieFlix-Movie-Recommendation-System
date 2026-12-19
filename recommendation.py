import pickle
import pandas as pd

# Load movie data
with open("movies.pkl", "rb") as file:
    movies = pickle.load(file)

# Load similarity matrix
with open("similarity.pkl", "rb") as file:
    similarity = pickle.load(file)

# Rename title_x to title
movies.rename(
    columns={"title_x": "title"},
    inplace=True
)

# Recommendation function
def recommend(movie_name):

    movie_name = movie_name.strip().lower()

    matches = movies[
        movies["title"].str.lower() == movie_name
    ]

    if matches.empty:
        return []

    movie_index = matches.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        enumerate(distances),
        key=lambda x: x[1],
        reverse=True
    )

    recommended_movies = []

    for i in movie_list[1:6]:
        recommended_movies.append(
            movies.iloc[i[0]]["title"]
        )

    return recommended_movies


if __name__ == "__main__":

    print("Model loaded successfully!")
    print("\nRecommendations for Avatar:")

    for movie in recommend("Avatar"):
        print(movie)