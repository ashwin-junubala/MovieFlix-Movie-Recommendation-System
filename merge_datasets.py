
import pandas as pd
import ast
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

# Load original TMDB dataset
tmdb = pd.read_csv(DATASET_DIR / "tmdb_5000_movies.csv")

# Load Indian movie dataset
indian = pd.read_csv(DATASET_DIR / "indian_movie_dataset_500.csv")


def clean_genres(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return ", ".join(
                item["name"]
                for item in parsed
                if isinstance(item, dict) and item.get("name")
            )
    except (ValueError, SyntaxError, TypeError):
        pass

    return value


def numeric_column(series):
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )


# Prepare TMDB movies and PRESERVE poster_path
tmdb_clean = pd.DataFrame({
    "title": tmdb["title"],
    "genres_text": tmdb["genres"].apply(clean_genres),
    "overview": tmdb["overview"],
    "vote_average": numeric_column(tmdb["vote_average"]),
    "vote_count": numeric_column(tmdb["vote_count"]),
    "popularity": numeric_column(tmdb["popularity"]),
    "original_language": tmdb["original_language"],
    "release_year": pd.to_datetime(
        tmdb["release_date"], errors="coerce"
    ).dt.year,
    "industry": "International",
    "poster_path": (
        tmdb["poster_path"]
        if "poster_path" in tmdb.columns
        else None
    )
})


# Prepare Indian movies
indian_clean = pd.DataFrame({
    "title": indian["Title"],
    "genres_text": indian["Genre"].fillna("").astype(str),
    "overview": (
        indian["Genre"].fillna("").astype(str)
        + " movie directed by "
        + indian["Director"].fillna("Unknown").astype(str)
        + ". Cast: "
        + indian["Cast"].fillna("Unknown").astype(str)
    ),
    "vote_average": numeric_column(indian["IMDb_Rating"]),
    "vote_count": numeric_column(indian["Votes"]),
    "popularity": 0,
    "original_language": indian["Language"],
    "release_year": numeric_column(indian["Release_Year"]),
    "industry": "Indian",
    "poster_path": None
})


# Remove empty and placeholder Indian movie names
indian_clean["title"] = (
    indian_clean["title"].fillna("").astype(str).str.strip()
)

indian_clean = indian_clean[
    (indian_clean["title"] != "")
    & ~indian_clean["title"].str.match(
        r"^Movie\s+\d+$",
        case=False,
        na=False
    )
]


# Combine both datasets
combined = pd.concat(
    [tmdb_clean, indian_clean],
    ignore_index=True
)

combined["title"] = (
    combined["title"].fillna("").astype(str).str.strip()
)

combined = combined[combined["title"] != ""]

# Remove duplicate movie titles
combined = combined.drop_duplicates(
    subset=["title"],
    keep="first"
)

# Save combined dataset
output_path = DATASET_DIR / "combined_movies.csv"

combined.to_csv(output_path, index=False)

print("Datasets merged successfully!")
print("Total movies:", len(combined))
print("Movies with TMDB posters:", combined["poster_path"].notna().sum())
print("Saved to:", output_path)
