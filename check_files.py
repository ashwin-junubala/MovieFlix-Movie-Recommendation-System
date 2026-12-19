
import os

files = [
    "dataset/tmdb_5000_movies.csv",
    "dataset/tmdb_5000_credits.csv"
]

for file in files:
    print("\nFile:", file)

    if os.path.exists(file):
        size = os.path.getsize(file)

        print("File exists: Yes")
        print("File size:", size, "bytes")

        if size == 0:
            print("ERROR: This file is empty!")
    else:
        print("ERROR: File not found!")
