
import requests
import tomllib
from pathlib import Path

secrets_path = Path(".streamlit/secrets.toml")

if not secrets_path.exists():
    print("ERROR: secrets.toml file not found")
    raise SystemExit

with open(secrets_path, "rb") as file:
    secrets = tomllib.load(file)

api_key = secrets.get("OMDB_API_KEY", "")

if not api_key:
    print("ERROR: OMDB_API_KEY is missing")
    raise SystemExit

try:
    response = requests.get(
        "https://www.omdbapi.com/",
        params={
            "apikey": api_key,
            "t": "Inception"
        },
        timeout=15
    )

    data = response.json()

    print("API Response:", data.get("Response"))
    print("API Error:", data.get("Error", "None"))

    poster = data.get("Poster")

    if poster and poster != "N/A":
        print("SUCCESS: Movie poster found!")
    else:
        print("Poster not available")

except Exception as error:
    print("Connection error:", error)
