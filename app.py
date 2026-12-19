
import streamlit as st
import pandas as pd
import requests
import ast
import os

from pathlib import Path
from urllib.parse import quote_plus
from collections import Counter
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from database import (
    init_db,
    add_user_movie,
    remove_user_movie,
    get_user_watchlist,
    add_recently_viewed,
    get_recently_viewed,
    get_movie_reviews,
    add_movie_review,
    delete_movie_review,
    update_movie_review,
    get_movie_rating_summary,
    get_user_movie_ratings
)

from auth import signup_user, login_user


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MovieFlix",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "combined_movies.csv"
CSS_PATH = BASE_DIR / "assets" / "style.css"

init_db()


# --------------------------------------------------
# LOAD CSS
# --------------------------------------------------

if CSS_PATH.is_file():

    with open(CSS_PATH, "r", encoding="utf-8") as css_file:
        custom_css = css_file.read()

    st.markdown(
        f"<style>\n{custom_css}\n</style>",
        unsafe_allow_html=True
    )

else:
    st.error(f"CSS file not found: {CSS_PATH}")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "current_user": None,
    "watchlist": [],
    "recommendations": [],
    "message": "",
    "movie_details": None,
    "details_title": ""
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# LOGIN / SIGNUP PAGE
# --------------------------------------------------

if st.session_state.current_user is None:

    with st.container(key="auth-shell"):

        st.markdown(
            """
            <div class="auth-brand">
                <div class="brand-icon">🎬</div>
                <div class="brand-name">MOVIE<span>FLIX</span></div>
                <div class="brand-tagline">
                    YOUR PERSONAL MOVIE UNIVERSE
                </div>
            </div>

            <div class="auth-welcome">
                Welcome to MovieFlix
            </div>

            <div class="auth-description">
                Discover movies. Explore stories.
                Save your favourites.
            </div>
            """,
            unsafe_allow_html=True
        )

        login_tab, signup_tab = st.tabs(
            ["🔐 LOGIN", "✨ CREATE ACCOUNT"]
        )

        # LOGIN

        with login_tab:

            st.markdown(
                '<div class="form-heading">Welcome Back!</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="form-subheading">'
                'Login to continue your movie journey.'
                '</div>',
                unsafe_allow_html=True
            )

            with st.form("login_form"):

                login_value = st.text_input(
                    "Username or Email",
                    placeholder="Enter your username or email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                login_button = st.form_submit_button(
                    "LOGIN TO MOVIEFLIX",
                    use_container_width=True
                )

                if login_button:

                    if not login_value.strip() or not password:

                        st.error("Please enter both login details.")

                    else:

                        user = login_user(
                            login_value.strip(),
                            password
                        )

                        if user:

                            st.session_state.current_user = user

                            st.session_state.watchlist = (
                                get_user_watchlist(user["id"])
                            )

                            st.session_state.message = ""

                            st.rerun()

                        else:

                            st.error(
                                "Invalid username/email or password."
                            )

        # SIGNUP

        with signup_tab:

            st.markdown(
                '<div class="form-heading">Create Your Account</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="form-subheading">'
                'Join MovieFlix and build your personal watchlist.'
                '</div>',
                unsafe_allow_html=True
            )

            with st.form("signup_form"):

                username = st.text_input(
                    "Username",
                    placeholder="Choose a username"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email"
                )

                new_password = st.text_input(
                    "Password",
                    type="password"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                signup_button = st.form_submit_button(
                    "CREATE ACCOUNT",
                    use_container_width=True
                )

                if signup_button:

                    result = signup_user(
                        username,
                        email,
                        new_password,
                        confirm_password
                    )

                    if isinstance(result, tuple):

                        success, message = result

                    elif isinstance(result, bool):

                        success = result

                        message = (
                            "Account created successfully!"
                            if success
                            else "Unable to create account."
                        )

                    else:

                        success = (
                            isinstance(result, str)
                            and any(
                                word in result.lower()
                                for word in ["success", "created"]
                            )
                        )

                        message = str(result)

                    if success:

                        st.success(message)

                        st.info(
                            "Your account is ready. "
                            "Please open the Login tab."
                        )

                    else:

                        st.error(message)

        st.markdown(
            """
            <div class="auth-footer">
                © 2026 MOVIEFLIX · YOUR MOVIE EXPERIENCE STARTS HERE
            </div>
            """,
            unsafe_allow_html=True
        )

    st.stop()


# --------------------------------------------------
# LOGGED-IN USER
# --------------------------------------------------

current_user = st.session_state.current_user
user_id = current_user["id"]

st.session_state.watchlist = get_user_watchlist(user_id)


# --------------------------------------------------
# OMDB API KEY
# --------------------------------------------------

try:

    API_KEY = st.secrets["OMDB_API_KEY"]

except (KeyError, FileNotFoundError):

    API_KEY = os.getenv("OMDB_API_KEY", "")


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():

    if not DATASET_PATH.is_file():

        raise FileNotFoundError(
            f"Combined movie dataset not found: {DATASET_PATH}. "
            "Run merge_datasets.py first."
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = [
        "title", "overview", "vote_average", "vote_count",
        "popularity", "original_language", "industry"
    ]

    for column in required_columns:

        if column not in df.columns:
            df[column] = ""

    # Poster column

    if "poster_path" not in df.columns:
        df["poster_path"] = None

    # Clean titles

    df["title"] = (
        df["title"].fillna("").astype(str).str.strip()
    )

    # Clean overview

    df["overview"] = (
        df["overview"].fillna("").astype(str)
    )

    # Clean language

    df["original_language"] = (
        df["original_language"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    # Clean industry

    df["industry"] = (
        df["industry"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    # Clean poster paths

    df["poster_path"] = (
        df["poster_path"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    df.loc[
        df["poster_path"].str.lower().isin(
            ["", "nan", "none"]
        ),
        "poster_path"
    ] = None

    # Genre column

    if "genres_text" not in df.columns:
        df["genres_text"] = ""

    def normalize_genres(value):

        if pd.isna(value):
            return ""

        value = str(value).strip()

        if not value:
            return ""

        if value.startswith("["):

            try:

                parsed = ast.literal_eval(value)

                if isinstance(parsed, list):

                    names = [
                        str(item.get("name", "")).strip()
                        for item in parsed
                        if isinstance(item, dict) and item.get("name")
                    ]

                    return ", ".join(names)

            except (ValueError, SyntaxError, TypeError):
                pass

        return value

    df["genres_text"] = (
        df["genres_text"].apply(normalize_genres)
    )

    # Numeric columns

    for column in [
        "vote_average",
        "vote_count",
        "popularity"
    ]:

        numeric_values = (
            df[column]
            .astype(str)
            .str.replace(",", "", regex=False)
        )

        df[column] = pd.to_numeric(
            numeric_values,
            errors="coerce"
        ).fillna(0)

    # Release year

    if "release_year" in df.columns:

        df["release_year"] = pd.to_numeric(
            df["release_year"],
            errors="coerce"
        )

    # Remove empty titles

    df = df[df["title"] != ""].copy()

    # Recommendation features

    df["combined_features"] = (
        df["genres_text"].fillna("")
        + " "
        + df["overview"].fillna("")
    ).str.strip()

    empty_features = df["combined_features"] == ""

    df.loc[
        empty_features,
        "combined_features"
    ] = df.loc[
        empty_features,
        "title"
    ]

    # Remove duplicates

    df = df.drop_duplicates(
        subset=["title"],
        keep="first"
    )

    return df.reset_index(drop=True)


# --------------------------------------------------
# CREATE DATAFRAME
# --------------------------------------------------

df = load_data()


# --------------------------------------------------
# TMDB POSTER LOOKUP
# --------------------------------------------------

poster_lookup = {

    str(row["title"]).strip(): str(row["poster_path"]).strip()

    for _, row in df.iterrows()

    if pd.notna(row["poster_path"])
    and str(row["poster_path"]).strip()
    and str(row["poster_path"]).strip().lower() != "nan"

}

print(
    "TMDB poster paths loaded:",
    len(poster_lookup)
)


# --------------------------------------------------
# RECOMMENDATION MODEL
# --------------------------------------------------

@st.cache_resource
def create_model(features):

    tfidf = TfidfVectorizer(
        stop_words="english"
    )

    matrix = tfidf.fit_transform(features)

    return cosine_similarity(matrix)


similarity = create_model(
    df["combined_features"]
)


# --------------------------------------------------
# MOVIE POSTER FUNCTION
# TMDB FIRST, OMDB SECOND
# --------------------------------------------------

@st.cache_data(ttl=86400)
def get_omdb_poster(movie_name):

    if not API_KEY:
        return None

    try:

        response = requests.get(
            "https://www.omdbapi.com/",
            params={
                "apikey": API_KEY,
                "t": movie_name,
                "type": "movie"
            },
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":

            returned_title = data.get(
                "Title", ""
            ).strip()

            if returned_title.casefold() == movie_name.strip().casefold():

                poster = data.get("Poster")

                if poster and poster != "N/A":
                    return poster

    except (requests.RequestException, ValueError):

        pass

    return None


@st.cache_data(ttl=86400)
def get_poster(movie_name):

    if not movie_name:
        return None

    # 1. Check poster in dataset
    try:
        matched = df[
            df["title"].astype(str).str.strip().str.casefold()
            == movie_name.strip().casefold()
        ]

        if not matched.empty:
            poster_path = matched.iloc[0].get("poster_path")

            if pd.notna(poster_path):
                poster_path = str(poster_path).strip()

                if poster_path.startswith("https://") or poster_path.startswith("http://"):
                    return poster_path

                if poster_path.startswith("/"):
                    return "https://image.tmdb.org/t/p/w500" + poster_path

    except Exception:
        pass

    # 2. Search using OMDb
    if not API_KEY:
        return None

    try:
        response = requests.get(
            "https://www.omdbapi.com/",
            params={
                "apikey": API_KEY,
                "t": movie_name,
                "type": "movie"
            },
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":
            poster = data.get("Poster")

            if poster and poster != "N/A":
                return poster

    except (requests.RequestException, ValueError):
        pass

    # 3. Search fallback using OMDb
    try:
        response = requests.get(
            "https://www.omdbapi.com/",
            params={
                "apikey": API_KEY,
                "s": movie_name,
                "type": "movie"
            },
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":

            results = data.get("Search", [])

            best_match = None
            best_score = 0

            for movie in results:

                title = movie.get("Title", "")

                score = SequenceMatcher(
                    None,
                    movie_name.casefold(),
                    title.casefold()
                ).ratio()

                if score > best_score:
                    best_score = score
                    best_match = movie

            if best_match and best_score >= 0.75:

                poster = best_match.get("Poster")

                if poster and poster != "N/A":
                    return poster

    except (requests.RequestException, ValueError):
        pass

    return None

# --------------------------------------------------
# FULL MOVIE DETAILS
# --------------------------------------------------

@st.cache_data(ttl=86400)
def get_movie_details(movie_name):

    if not API_KEY:

        return {
            "Error": "OMDb API key is missing. Check secrets.toml."
        }

    try:

        response = requests.get(
            "https://www.omdbapi.com/",
            params={
                "apikey": API_KEY,
                "t": movie_name,
                "plot": "full"
            },
            timeout=10
        )

        data = response.json()

        if data.get("Response") == "True":
            return data

        return {
            "Error": data.get(
                "Error",
                "Movie details not found."
            )
        }

    except (requests.RequestException, ValueError):

        return {
            "Error": "Unable to fetch movie details."
        }


# --------------------------------------------------
# RECOMMENDATION FUNCTION
# --------------------------------------------------

def recommend_movies(movie_name):

    matching = df.index[
        df["title"].str.casefold() == movie_name.casefold()
    ].tolist()

    if not matching:
        return []

    movie_index = matching[0]

    distances = list(
        enumerate(similarity[movie_index])
    )

    distances = sorted(
        distances,
        key=lambda item: item[1],
        reverse=True
    )

    recommendations = []

    for index, score in distances[1:6]:

        movie = df.iloc[index]

        recommendations.append({

            "title": movie["title"],

            "genre": movie["genres_text"],

            "rating": movie["vote_average"],

            "overview": movie["overview"],

            "similarity": round(score * 100, 2)

        })

    return recommendations


# --------------------------------------------------
# PERSONALIZED RECOMMENDATIONS
# --------------------------------------------------


def get_personalized_recommendations(watchlist, user_id):

    if df.empty:
        return []

    # Get this user's movie ratings
    user_ratings = get_user_movie_ratings(user_id)

    genre_scores = {}

    rated_titles = set()

    # Learn preferences from movie ratings
    for item in user_ratings:

        title = item["movie_title"]
        rating = float(item["average_rating"])

        rated_titles.add(title.casefold())

        # Lower-rated movies contribute less
        if rating < 3:
            continue

        movie = df[
            df["title"].astype(str).str.casefold()
            == title.casefold()
        ]

        if movie.empty:
            continue

        genres = str(movie.iloc[0]["genres_text"])

        for genre in genres.split(","):

            genre = genre.strip()

            if genre:
                genre_scores[genre] = (
                    genre_scores.get(genre, 0) + rating
                )

    # Also learn from watchlist genres
    watchlist_titles = set()

    for title in watchlist:

        watchlist_titles.add(title.casefold())

        movie = df[
            df["title"].astype(str).str.casefold()
            == title.casefold()
        ]

        if movie.empty:
            continue

        genres = str(movie.iloc[0]["genres_text"])

        for genre in genres.split(","):

            genre = genre.strip()

            if genre:
                genre_scores[genre] = (
                    genre_scores.get(genre, 0) + 2
                )

    # Combine watched and rated movie titles
    excluded_titles = watchlist_titles | rated_titles

    # Calculate recommendation scores
    recommendations = df.copy()

    recommendations["preference_score"] = (
        recommendations["genres_text"].apply(
            lambda genres: sum(
                genre_scores.get(g.strip(), 0)
                for g in str(genres).split(",")
            )
        )
    )

    recommendations = recommendations[
        ~recommendations["title"].str.casefold().isin(
            excluded_titles
        )
    ]

    # Sort based on personal preference and popularity
    recommendations = recommendations.sort_values(
        by=[
            "preference_score",
            "vote_average",
            "vote_count"
        ],
        ascending=[False, False, False]
    )

    return recommendations.head(5).to_dict("records")


# --------------------------------------------------
# WATCHLIST FUNCTIONS
# --------------------------------------------------

def add_to_watchlist(movie_name):

    add_user_movie(user_id, movie_name)

    st.session_state.watchlist = (
        get_user_watchlist(user_id)
    )

    st.session_state.message = (
        f"{movie_name} added to your Watchlist!"
    )


def remove_from_watchlist(movie_name):

    remove_user_movie(user_id, movie_name)

    st.session_state.watchlist = (
        get_user_watchlist(user_id)
    )

    st.session_state.message = (
        f"{movie_name} removed from your Watchlist!"
    )


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

header_col1, header_col2 = st.columns([4, 1])

with header_col1:

    st.markdown(
        '<div class="main-title">🎬 MOVIE<span>FLIX</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Discover your next favourite movie 🍿'
        '</div>',
        unsafe_allow_html=True
    )

with header_col2:

    st.markdown(
        f'<div class="user-welcome">'
        f'Welcome, <b>{current_user.get("username", "User")}</b>'
        f'</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "Logout",
        use_container_width=True
    ):

        for key in defaults:
            st.session_state.pop(key, None)

        st.rerun()


st.divider()


# --------------------------------------------------
# FEATURED MOVIE
# --------------------------------------------------

featured_movie = df.sort_values(
    "vote_count",
    ascending=False
).iloc[0]

with st.container(key="featured-hero"):

    st.markdown("### ✨ MOVIEFLIX FEATURED")

    banner_col1, banner_col2 = st.columns([2.2, 1])

    with banner_col1:

        st.markdown(
            f"# {featured_movie['title']}"
        )

        st.markdown(
            f"⭐ **Rating:** {featured_movie['vote_average']}/10"
        )

        st.markdown(
            f"**Genres:** {featured_movie['genres_text']}"
        )

        overview = str(featured_movie["overview"])

        st.write(
            overview[:350] + "..."
            if len(overview) > 350
            else overview
        )

        if st.button(
            "🎬 Discover Similar Movies",
            key="featured_recommend_button"
        ):

            st.session_state.recommendations = (
                recommend_movies(featured_movie["title"])
            )

            st.session_state.movie_details = None

            st.rerun()

    with banner_col2:

        featured_poster = get_poster(
            featured_movie["title"]
        )

        if featured_poster:

            st.image(
                featured_poster,
                width=190
            )

        else:

            st.markdown("## 🎥 Poster unavailable")


st.divider()


# --------------------------------------------------
# TRENDING MOVIES
# --------------------------------------------------

st.subheader("🔥 Trending Movies")

# Get trending movies, excluding KGF
trending_movies = df[
    ~df["title"].str.contains("KGF", case=False, na=False)
].sort_values(
    by="vote_count",
    ascending=False
).head(4)

# Find Salaar in the dataset
salaar = df[
    df["title"].str.contains("Salaar", case=False, na=False)
]

# Add Salaar instead of KGF
if not salaar.empty:
    trending_movies = pd.concat(
        [trending_movies, salaar.head(1)]
    )

trending_cols = st.columns(4)

for index, (_, movie) in enumerate(trending_movies.iterrows()):

    with trending_cols[index % 4]:

        poster = get_poster(movie["title"])

        if poster:
            st.image(poster, use_container_width=True)
        else:
            st.markdown("🎬 Poster unavailable")

        st.markdown(f"**{movie['title']}**")

        st.caption(f"⭐ {movie['vote_average']}/10")

        if st.button("Explore", key=f"trending_{index}"):
            st.session_state.selected_movie = movie["title"]
            st.rerun()


# --------------------------------------------------
# MOVIE SEARCH
# --------------------------------------------------

st.divider()

st.subheader("🔍 Search Movies")

search_query = st.text_input(
    "Search movie by name",
    placeholder="Enter movie name..."
)


# --------------------------------------------------
# GENRE FILTER
# --------------------------------------------------

all_genres = sorted({

    genre.strip()

    for genres in df["genres_text"].dropna()

    for genre in genres.split(",")

    if genre.strip()

})

selected_genre = st.selectbox(
    "🎭 Filter by Genre",
    ["All Genres"] + all_genres
)


# --------------------------------------------------
# INDUSTRY AND LANGUAGE FILTERS
# --------------------------------------------------

filter_col1, filter_col2 = st.columns(2)

available_industries = sorted(
    df["industry"].dropna().astype(str).unique().tolist()
)

available_languages = sorted(
    df["original_language"].dropna().astype(str).unique().tolist()
)

with filter_col1:

    selected_industry = st.selectbox(
        "🎞️ Filter by Industry",
        ["All Industries"] + available_industries
    )

with filter_col2:

    selected_language = st.selectbox(
        "🌐 Filter by Language",
        ["All Languages"] + available_languages
    )


# --------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------

filtered_df = df.copy()

if search_query.strip():

    filtered_df = filtered_df[
        filtered_df["title"].str.contains(
            search_query,
            case=False,
            na=False,
            regex=False
        )
    ]

if selected_genre != "All Genres":

    filtered_df = filtered_df[
        filtered_df["genres_text"].apply(
            lambda genres: selected_genre in [
                genre.strip()
                for genre in str(genres).split(",")
            ]
        )
    ]

if selected_industry != "All Industries":

    filtered_df = filtered_df[
        filtered_df["industry"].astype(str) == selected_industry
    ]

if selected_language != "All Languages":

    filtered_df = filtered_df[
        filtered_df["original_language"].astype(str) == selected_language
    ]


# --------------------------------------------------
# ADVANCED SEARCH AND SORTING
# --------------------------------------------------

st.divider()

st.subheader("⚙️ Advanced Search & Sorting")

col1, col2 = st.columns(2)

with col1:

    min_rating = st.slider(
        "⭐ Minimum Movie Rating",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.5
    )

with col2:

    sort_option = st.selectbox(
        "📊 Sort Movies By",
        [
            "Popularity",
            "Highest Rating",
            "Most Voted",
            "Movie Name (A-Z)"
        ]
    )

filtered_df = filtered_df[
    filtered_df["vote_average"] >= min_rating
]

if sort_option == "Popularity":

    filtered_df = filtered_df.sort_values(
        "popularity",
        ascending=False
    )

elif sort_option == "Highest Rating":

    filtered_df = filtered_df.sort_values(
        "vote_average",
        ascending=False
    )

elif sort_option == "Most Voted":

    filtered_df = filtered_df.sort_values(
        "vote_count",
        ascending=False
    )

elif sort_option == "Movie Name (A-Z)":

    filtered_df = filtered_df.sort_values(
        "title",
        ascending=True
    )


st.caption(
    f"🎬 {len(filtered_df)} movies found"
)


# --------------------------------------------------
# SELECT MOVIE
# --------------------------------------------------

matching_movies = filtered_df["title"].tolist()

selected_movie = None

if matching_movies:

    selected_movie = st.selectbox(
        "Select a movie",
        matching_movies
    )

else:

    st.warning(
        "No movies found. Try another search or genre."
    )


# --------------------------------------------------
# MOVIE ACTION BUTTONS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    if selected_movie and st.button(
        "🎥 Discover Recommended Movies",
        use_container_width=True
    ):

        st.session_state.recommendations = (
            recommend_movies(selected_movie)
        )

        st.session_state.message = ""
        st.session_state.movie_details = None

        st.rerun()

with col2:

    if selected_movie and st.button(
        "📖 View Movie Details",
        use_container_width=True
    ):

        st.session_state.movie_details = (
            get_movie_details(selected_movie)
        )

        st.session_state.details_title = selected_movie

        add_recently_viewed(
            user_id,
            selected_movie
        )

        st.rerun()


# --------------------------------------------------
# MOVIE DETAILS
# --------------------------------------------------

if st.session_state.movie_details:

    details = st.session_state.movie_details

    st.divider()

    if details.get("Error"):

        st.warning(details["Error"])

    else:

        st.markdown("## 🎬 MOVIE INFORMATION")

        poster_col, details_col = st.columns(
            [1, 2.5],
            gap="large"
        )

        with poster_col:

            poster = details.get("Poster")

            if poster and poster != "N/A":

                st.image(
                    poster,
                    use_container_width=True
                )

            else:

                st.info("Movie poster unavailable.")

            if st.button(
                "⭐ Add to Watchlist",
                key="details_watchlist",
                use_container_width=True
            ):

                movie_title = st.session_state.details_title

                if movie_title in st.session_state.watchlist:

                    st.info("Already in your Watchlist.")

                else:

                    add_to_watchlist(movie_title)
                    st.rerun()

        with details_col:

            st.markdown(
                f"### {details.get('Title', 'N/A')}"
            )

            st.caption(
                f"{details.get('Year', 'N/A')} | "
                f"{details.get('Rated', 'N/A')} | "
                f"{details.get('Runtime', 'N/A')}"
            )

            st.markdown(
                f"⭐ **{details.get('imdbRating', 'N/A')}/10**"
            )

            st.write(
                f"🎭 **{details.get('Genre', 'N/A')}**"
            )

            st.divider()

            st.write(
                f"**Director:** {details.get('Director', 'N/A')}"
            )

            st.write(
                f"**Actors:** {details.get('Actors', 'N/A')}"
            )

            st.write(
                f"**Language:** {details.get('Language', 'N/A')}"
            )

            st.write(
                f"**Awards:** {details.get('Awards', 'N/A')}"
            )

            st.write(
                f"**Box Office:** {details.get('BoxOffice', 'N/A')}"
            )

            st.divider()

            st.markdown("### 📝 STORYLINE")

            st.write(
                details.get("Plot", "Plot not available.")
            )


# --------------------------------------------------
# RECOMMENDED MOVIES
# --------------------------------------------------

if st.session_state.recommendations:

    st.divider()

    st.subheader("🍿 Recommended Movies")

    for start in range(
        0,
        len(st.session_state.recommendations),
        3
    ):

        cols = st.columns(3, gap="small")

        for i, movie in enumerate(
            st.session_state.recommendations[start:start + 3]
        ):

            with cols[i]:

                with st.container(border=True):

                    poster_col, details_col = st.columns(
                        [1, 1.6],
                        gap="small"
                    )

                    poster = get_poster(movie["title"])

                    with poster_col:

                        if poster:

                            st.image(
                                poster,
                                width=90
                            )

                        else:

                            st.write("🎬")

                    with details_col:

                        st.markdown(
                            f"**{movie['title']}**"
                        )

                        st.caption(
                            f"⭐ {movie['rating']}"
                        )

                        st.caption(
                            f"Match: {movie['similarity']}%"
                        )

                    st.caption(
                        f"Genre: {movie['genre']}"
                    )

                    if movie["title"] in st.session_state.watchlist:

                        st.button(
                            "✅ Added to Watchlist",
                            key=f"added_{start}_{i}",
                            disabled=True,
                            use_container_width=True
                        )

                    else:

                        st.button(
                            "⭐ Add to Watchlist",
                            key=f"watch_{start}_{i}",
                            on_click=add_to_watchlist,
                            args=(movie["title"],),
                            use_container_width=True
                        )

                    with st.expander("Movie Overview"):

                        st.write(movie["overview"])


# --------------------------------------------------
# MOVIE TRAILER
# --------------------------------------------------

st.divider()

st.subheader("🎞️ Watch Movie Trailer")

if selected_movie:

    st.write(
        f"Watch the trailer for **{selected_movie}**"
    )

    trailer_query = quote_plus(
        selected_movie + " official trailer"
    )

    youtube_url = (
        "https://www.youtube.com/results?search_query="
        + trailer_query
    )

    st.link_button(
        "▶️ Watch Trailer on YouTube",
        youtube_url,
        use_container_width=True
    )

else:

    st.info("Select a movie to find its trailer.")


# --------------------------------------------------
# SUCCESS MESSAGE
# --------------------------------------------------

if st.session_state.message:

    st.success(st.session_state.message)


# --------------------------------------------------
# RECENTLY VIEWED
# --------------------------------------------------

st.divider()

st.subheader("🕒 Recently Viewed Movies")

recent_movies = get_recently_viewed(user_id)

if recent_movies:

    recent_cols = st.columns(5)

    for index, movie_name in enumerate(recent_movies):

        with recent_cols[index]:

            poster = get_poster(movie_name)

            if poster:

                st.image(
                    poster,
                    use_container_width=True
                )

            else:

                st.markdown("🎬")

            st.markdown(f"**{movie_name}**")

            if st.button(
                "View Again",
                key=f"recent_{index}"
            ):

                st.session_state.movie_details = (
                    get_movie_details(movie_name)
                )

                st.session_state.details_title = movie_name

                st.rerun()

else:

    st.info("You haven't viewed any movies yet.")


# --------------------------------------------------
# PERSONALIZED RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.subheader("✨ Recommended For You")

personalized_movies = get_personalized_recommendations(
    st.session_state.watchlist,
    user_id
)

if personalized_movies:

    cols = st.columns(5)

    for index, movie in enumerate(personalized_movies):

        with cols[index]:

            title = movie["title"]
            poster = get_poster(title)

            if poster:

                st.image(
                    poster,
                    use_container_width=True
                )

            else:

                st.markdown("🎬")

            st.markdown(f"**{title}**")

            st.caption(
                f"⭐ {movie['vote_average']:.1f}/10"
            )

            st.caption(movie["genres_text"])

            if st.button(
                "Add to Watchlist",
                key=f"personalized_{index}",
                use_container_width=True
            ):

                if title not in st.session_state.watchlist:

                    add_to_watchlist(title)

                    st.success(f"{title} added!")

                    st.rerun()

else:

    st.info(
        "Add some movies to your watchlist "
        "to receive personalized recommendations!"
    )


# --------------------------------------------------
# MY WATCHLIST
# --------------------------------------------------

st.divider()

st.subheader("⭐ My Watchlist")

if st.session_state.watchlist:

    st.write(
        f"Total saved movies: {len(st.session_state.watchlist)}"
    )

    for movie_name in st.session_state.watchlist:

        col1, col2 = st.columns([4, 1])

        with col1:

            st.write("🎬", movie_name)

        with col2:

            st.button(
                "❌ Remove",
                key=f"remove_{movie_name}",
                on_click=remove_from_watchlist,
                args=(movie_name,)
            )

else:

    st.info(
        "Your watchlist is empty. Add some movies!"
    )


# --------------------------------------------------
# MOVIE RATINGS AND REVIEWS
# --------------------------------------------------

st.divider()

st.header("⭐ Movie Ratings & Reviews")

st.subheader("Write a Review")

review_movie = st.selectbox(
    "Select a movie",
    sorted(df["title"].dropna().unique()),
    key="review_movie"
)

rating = st.select_slider(
    "Your Rating",
    options=[1, 2, 3, 4, 5],
    value=5
)

review_text = st.text_area(
    "Write your review",
    placeholder="Share your thoughts about this movie..."
)

if st.button(
    "Submit Review",
    use_container_width=True
):

    if not review_text.strip():

        st.warning("Please write a review first.")

    else:

        add_movie_review(
            user_id,
            review_movie,
            rating,
            review_text.strip()
        )

        st.success("Your review has been saved!")
        st.rerun()


# --------------------------------------------------
# DISPLAY AND EDIT REVIEWS
# --------------------------------------------------

st.subheader("📝 Your Reviews")

reviews = get_movie_reviews(user_id)

if reviews:

    for review in reviews:

        review_id = review[0]
        movie_title = review[1]
        movie_rating = review[2]
        review_text = review[3]
        created_at = review[4]

        with st.container(border=True):

            st.markdown(f"### 🎬 {movie_title}")

            st.write(f"Rating: {'⭐' * movie_rating}")
            st.write(review_text)

            st.caption(f"Posted: {created_at}")

            with st.expander("✏️ Edit Review"):

                edited_rating = st.select_slider(
                    "Update Rating",
                    options=[1, 2, 3, 4, 5],
                    value=movie_rating,
                    key=f"edit_rating_{review_id}"
                )

                edited_review = st.text_area(
                    "Update Your Review",
                    value=review_text,
                    key=f"edit_text_{review_id}"
                )

                if st.button(
                    "Save Changes",
                    key=f"save_review_{review_id}",
                    use_container_width=True
                ):

                    if not edited_review.strip():

                        st.warning("Review cannot be empty.")

                    else:

                        update_movie_review(
                            review_id,
                            user_id,
                            edited_rating,
                            edited_review.strip()
                        )

                        st.success("Review updated!")
                        st.rerun()

            if st.button(
                "🗑️ Delete Review",
                key=f"delete_review_{review_id}"
            ):

                delete_movie_review(
                    review_id,
                    user_id
                )

                st.success("Review deleted!")
                st.rerun()

else:

    st.info("You haven't written any reviews yet.")


# --------------------------------------------------
# MOVIE RATING DASHBOARD
# --------------------------------------------------

st.divider()

st.header("📊 Movie Rating Dashboard")

rating_data = get_movie_rating_summary()

if rating_data:

    total_reviews = sum(
        row[2] for row in rating_data
    )

    average_rating = round(
        sum(
            row[1] * row[2]
            for row in rating_data
        ) / total_reviews,
        1
    )

    total_movies = len(rating_data)

    col1, col2, col3 = st.columns(3)

    col1.metric("🎬 Movies Rated", total_movies)
    col2.metric("⭐ Average Rating", f"{average_rating}/5")
    col3.metric("📝 Total Reviews", total_reviews)

    st.subheader("🏆 Highest Rated Movies")

    for index, movie in enumerate(
        rating_data[:5],
        start=1
    ):

        movie_title = movie[0]
        avg_rating = movie[1]
        review_count = movie[2]

        with st.container(border=True):

            col1, col2, col3 = st.columns([1, 4, 2])

            col1.markdown(f"### #{index}")

            col2.markdown(f"**{movie_title}**")
            col2.caption(f"{review_count} reviews")

            col3.markdown(
                f"### ⭐ {avg_rating}/5"
            )

    st.subheader("🔎 Search Movie Ratings")

    movie_names = [
        row[0] for row in rating_data
    ]

    selected_rating_movie = st.selectbox(
        "Choose a movie",
        movie_names,
        key="rating_dashboard_movie"
    )

    selected_data = next(
        row for row in rating_data
        if row[0] == selected_rating_movie
    )

    st.info(
        f"⭐ Average Rating: {selected_data[1]}/5 "
        f"| 📝 Reviews: {selected_data[2]}"
    )

else:

    st.info(
        "No movie ratings available yet. "
        "Be the first to review a movie!"
    )


# --------------------------------------------------
# USER PROFILE DASHBOARD
# --------------------------------------------------

st.divider()

st.header("👤 My MovieFlix Profile")

profile_watchlist = get_user_watchlist(user_id)
profile_recent = get_recently_viewed(user_id)
profile_reviews = get_movie_reviews(user_id)

if profile_reviews:

    average_given = sum(
        review[2] for review in profile_reviews
    ) / len(profile_reviews)

else:

    average_given = 0


# PROFILE METRICS

col1, col2, col3 = st.columns(3)

col1.metric(
    "❤️ Watchlist Movies",
    len(profile_watchlist)
)

col2.metric(
    "🕒 Recently Viewed",
    len(profile_recent)
)

col3.metric(
    "📝 Reviews Written",
    len(profile_reviews)
)


# AVERAGE RATING

st.divider()

st.subheader("⭐ Your Rating Activity")

st.metric(
    "Average Rating Given",
    f"{average_given:.1f}/5"
)


# FAVORITE GENRES

st.subheader("🎭 Your Favorite Genres")

genre_counts = Counter()

watched_df = df[
    df["title"].isin(profile_watchlist)
]

for genres in watched_df["genres_text"].fillna(""):

    for genre in genres.split(","):

        genre = genre.strip()

        if genre:
            genre_counts[genre] += 1

if genre_counts:

    favorite_genres = genre_counts.most_common(5)

    genre_cols = st.columns(
        min(len(favorite_genres), 5)
    )

    for index, (genre, count) in enumerate(favorite_genres):

        with genre_cols[index]:

            st.metric(genre, count)

else:

    st.info(
        "Add movies to your watchlist to discover "
        "your favorite genres."
    )


# RECENT ACTIVITY

st.divider()

st.subheader("🎬 Your Recent Movie Activity")

if profile_recent:

    recent_cols = st.columns(5)

    for index, movie_title in enumerate(profile_recent):

        with recent_cols[index]:

            poster = get_poster(movie_title)

            if poster:

                st.image(
                    poster,
                    use_container_width=True
                )

            else:

                st.write("🎬")

            st.caption(movie_title)

else:

    st.info("You haven't viewed any movies yet.")


# WATCHLIST PREVIEW

st.divider()

st.subheader("❤️ Your Watchlist")

if profile_watchlist:

    st.write(
        f"You have saved {len(profile_watchlist)} movies."
    )

    st.write(
        ", ".join(profile_watchlist[:10])
    )

else:

    st.info("Your watchlist is currently empty.")


# REVIEW PREVIEW

st.divider()

st.subheader("📝 Your Latest Reviews")

if profile_reviews:

    for review in profile_reviews[:5]:

        with st.container(border=True):

            st.markdown(f"**🎬 {review[1]}**")

            st.write(
                f"Rating: {'⭐' * review[2]}"
            )

            st.write(review[3])

else:

    st.info("You haven't written any reviews yet.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="footer">'
    'Made with ❤️ using Python and Streamlit'
    '</div>',
    unsafe_allow_html=True
)
