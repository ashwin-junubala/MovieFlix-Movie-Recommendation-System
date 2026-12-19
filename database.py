
import sqlite3
import hashlib
import secrets
import hmac

from pathlib import Path
from contextlib import contextmanager

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "movieflix.db"


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

@contextmanager
def get_connection():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# --------------------------------------------------
# CREATE DATABASE TABLES
# --------------------------------------------------

def init_db():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_title TEXT NOT NULL,
                UNIQUE(user_id, movie_title),
                FOREIGN KEY(user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS recently_viewed (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_title TEXT NOT NULL,
                viewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS movie_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                movie_title TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5),
                review TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_reviews_user
            ON movie_reviews(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_recent_user
            ON recently_viewed(user_id)
        """)


# --------------------------------------------------
# PASSWORD SECURITY
# --------------------------------------------------

def hash_password(password, salt=None):

    if salt is None:
        salt = secrets.token_bytes(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        600000
    )

    return salt.hex(), password_hash.hex()


# --------------------------------------------------
# USER SIGNUP
# --------------------------------------------------

def create_user(username, email, password):

    salt, password_hash = hash_password(password)

    try:

        with get_connection() as conn:

            conn.execute("""
                INSERT INTO users
                (username, email, password_hash, salt)
                VALUES (?, ?, ?, ?)
            """, (username, email, password_hash, salt))

        return True, "Account created successfully!"

    except sqlite3.IntegrityError:

        return False, "Username or email already exists."


# --------------------------------------------------
# USER LOGIN
# --------------------------------------------------

def verify_user(login_value, password):

    with get_connection() as conn:

        user = conn.execute("""
            SELECT *
            FROM users
            WHERE username = ? OR email = ?
        """, (login_value, login_value)).fetchone()

    if user is None:
        return None

    salt = bytes.fromhex(user["salt"])

    _, entered_hash = hash_password(password, salt)

    if hmac.compare_digest(
        entered_hash,
        user["password_hash"]
    ):

        return {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"]
        }

    return None


# --------------------------------------------------
# WATCHLIST
# --------------------------------------------------

def add_user_movie(user_id, movie_title):

    with get_connection() as conn:

        conn.execute("""
            INSERT OR IGNORE INTO watchlist
            (user_id, movie_title)
            VALUES (?, ?)
        """, (user_id, movie_title))


def remove_user_movie(user_id, movie_title):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM watchlist
            WHERE user_id = ? AND movie_title = ?
        """, (user_id, movie_title))


def get_user_watchlist(user_id):

    with get_connection() as conn:

        movies = conn.execute("""
            SELECT movie_title
            FROM watchlist
            WHERE user_id = ?
            ORDER BY id DESC
        """, (user_id,)).fetchall()

    return [movie["movie_title"] for movie in movies]


# --------------------------------------------------
# RECENTLY VIEWED MOVIES
# --------------------------------------------------

def add_recently_viewed(user_id, movie_title):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM recently_viewed
            WHERE user_id = ? AND movie_title = ?
        """, (user_id, movie_title))

        conn.execute("""
            INSERT INTO recently_viewed
            (user_id, movie_title)
            VALUES (?, ?)
        """, (user_id, movie_title))

        conn.execute("""
            DELETE FROM recently_viewed
            WHERE user_id = ?
            AND id NOT IN (
                SELECT id
                FROM recently_viewed
                WHERE user_id = ?
                ORDER BY viewed_at DESC, id DESC
                LIMIT 10
            )
        """, (user_id, user_id))


def get_recently_viewed(user_id):

    with get_connection() as conn:

        movies = conn.execute("""
            SELECT movie_title
            FROM recently_viewed
            WHERE user_id = ?
            ORDER BY viewed_at DESC, id DESC
            LIMIT 10
        """, (user_id,)).fetchall()

    return [movie["movie_title"] for movie in movies]


# --------------------------------------------------
# MOVIE REVIEWS AND RATINGS
# --------------------------------------------------

def add_movie_review(user_id, movie_title, rating, review):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO movie_reviews
            (user_id, movie_title, rating, review)
            VALUES (?, ?, ?, ?)
        """, (user_id, movie_title, rating, review))


def get_movie_reviews(user_id):

    with get_connection() as conn:

        reviews = conn.execute("""
            SELECT id, movie_title, rating, review, created_at
            FROM movie_reviews
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
        """, (user_id,)).fetchall()

    return reviews


def update_movie_review(review_id, user_id, rating, review):

    with get_connection() as conn:

        conn.execute("""
            UPDATE movie_reviews
            SET rating = ?,
                review = ?,
                created_at = CURRENT_TIMESTAMP
            WHERE id = ? AND user_id = ?
        """, (rating, review, review_id, user_id))


def delete_movie_review(review_id, user_id):

    with get_connection() as conn:

        conn.execute("""
            DELETE FROM movie_reviews
            WHERE id = ? AND user_id = ?
        """, (review_id, user_id))


# --------------------------------------------------
# NEW: GET USER MOVIE RATINGS
# --------------------------------------------------

def get_user_movie_ratings(user_id):

    with get_connection() as conn:

        ratings = conn.execute("""
            SELECT
                movie_title,
                ROUND(AVG(rating), 1) AS average_rating,
                COUNT(*) AS review_count
            FROM movie_reviews
            WHERE user_id = ?
            GROUP BY movie_title
            ORDER BY average_rating DESC, review_count DESC
        """, (user_id,)).fetchall()

    return ratings


# --------------------------------------------------
# MOVIE RATING DASHBOARD
# --------------------------------------------------

def get_movie_rating_summary():

    with get_connection() as conn:

        ratings = conn.execute("""
            SELECT
                movie_title,
                ROUND(AVG(rating), 1) AS average_rating,
                COUNT(*) AS total_reviews
            FROM movie_reviews
            GROUP BY movie_title
            ORDER BY average_rating DESC, total_reviews DESC
        """).fetchall()

    return ratings
