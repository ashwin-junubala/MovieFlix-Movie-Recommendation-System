
import pandas as pd
import ast

# 1. Load datasets
movies = pd.read_csv("dataset/tmdb_5000_movies.csv")
credits = pd.read_csv("dataset/tmdb_5000_credits.csv")

# 2. Merge datasets
movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id"
)

# 3. Convert JSON strings into Python lists
def convert(text):
    result = []
    for item in ast.literal_eval(text):
        result.append(item["name"])
    return result

# 4. Extract genres
movies["genres"] = movies["genres"].apply(convert)

# 5. Extract keywords
movies["keywords"] = movies["keywords"].apply(convert)

# 6. Extract top 3 actors
def get_cast(text):
    result = []
    for item in ast.literal_eval(text)[:3]:
        result.append(item["name"])
    return result

movies["cast"] = movies["cast"].apply(get_cast)

# 7. Extract director
def get_director(text):
    result = []
    for item in ast.literal_eval(text):
        if item["job"] == "Director":
            result.append(item["name"])
    return result

movies["crew"] = movies["crew"].apply(get_director)

# 8. Remove missing overviews
movies.dropna(subset=["overview"], inplace=True)

# 9. Convert overview into a list
movies["overview"] = movies["overview"].apply(
    lambda x: x.split()
)

# 10. Remove spaces between names
def clean_names(items):
    return [item.replace(" ", "") for item in items]

movies["genres"] = movies["genres"].apply(clean_names)
movies["keywords"] = movies["keywords"].apply(clean_names)
movies["cast"] = movies["cast"].apply(clean_names)
movies["crew"] = movies["crew"].apply(clean_names)

# 11. Create tags
movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

# 12. Select required columns
new_movies = movies[
    ["movie_id", "title_x", "overview", "tags"]
].copy()

# 13. Convert tags list into a string
new_movies["tags"] = new_movies["tags"].apply(
    lambda x: " ".join(x)
)

new_movies["overview"] = new_movies["overview"].apply(
    lambda x: " ".join(x)
)

# 14. Save processed dataset
new_movies.to_csv(
    "dataset/processed_movies.csv",
    index=False
)

print("DATA PREPROCESSING COMPLETED!")
print("\nTotal movies:", len(new_movies))
print("\nProcessed dataset:")
print(new_movies.head())

print("\nProcessed file saved successfully!")
