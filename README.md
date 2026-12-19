# 🎬 MovieFlix – Movie Recommendation System

A Python-based movie recommendation web application built using Streamlit. MovieFlix helps users discover movies, explore personalized recommendations, manage watchlists, and review movies.

## 🚀 Features

- User Signup and Login
- Secure Password Hashing
- Movie Search
- Genre and Language Filters
- Movie Recommendations
- Personalized Recommendations
- Trending and Featured Movies
- Movie Posters and Details
- Watchlist Management
- Recently Viewed Movies
- Movie Ratings and Reviews
- User Profile Dashboard
- YouTube Trailer Search
- SQLite Database Integration

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Streamlit | Web application |
| SQLite | Database |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Recommendation algorithm |
| TF-IDF | Text feature extraction |
| Cosine Similarity | Movie similarity |
| OMDb API | Movie information and posters |
| HTML/CSS | UI styling |

## 📂 Project Structure

```text
Movie-Recommendation-System/
│
├── app.py
├── auth.py
├── database.py
├── recommendation.py
├── preprocess_data.py
├── merge_datasets.py
├── requirements.txt
│
├── assets/
│   └── style.css
│
├── dataset/
│   ├── tmdb_5000_movies.csv
│   ├── indian_movie_dataset_500.csv
│   └── combined_movies.csv
│
├── archive/
├── .streamlit/
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ashwin-junubala/MovieFlix-Movie-Recommendation-System.git
```

### 2. Open the project folder

```bash
cd MovieFlix-Movie-Recommendation-System
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Configure the OMDb API

Create a file named `secrets.toml` inside the `.streamlit` folder.

Add your own API key:

```toml
OMDB_API_KEY = "YOUR_OMDB_API_KEY"
```

Keep your API key private. Never upload this file to GitHub.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧠 Recommendation Algorithm

MovieFlix uses a content-based recommendation approach.

1. Movie information is processed into text features.
2. TF-IDF converts text into numerical vectors.
3. Cosine similarity measures the similarity between movies.
4. Similar movies are recommended based on the selected movie and user preferences.

## 🗄️ Database

MovieFlix uses SQLite to store:

- User accounts
- Watchlists
- Recently viewed movies
- Movie ratings and reviews

## 📊 Datasets and APIs

- TMDB movie dataset
- Indian movie dataset
- OMDb API for movie information

## 🔮 Future Enhancements

- Improved recommendation algorithms
- More movie datasets
- Enhanced recommendation accuracy
- Cloud database integration
- Deployment for public access

## 👨‍💻 Author

**Ashwin Junubala**

MovieFlix – Movie Recommendation System

## 📜 License

This project is created for educational and academic purposes.