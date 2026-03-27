# Movie Recommendation Studio

Movie Recommendation Studio is a Streamlit-based movie recommendation app built on the MovieLens-style dataset included in this project. It transforms the original notebook prototype into a cleaner, more professional web interface with multiple recommendation strategies and a presentation-ready layout.

## Overview

The app helps users discover movies through three recommendation modes:

1. Popularity-based recommendations
2. Content-based recommendations
3. Collaborative filtering recommendations

It uses:

- `movies.csv` for movie titles and genres
- `ratings.csv` for user ratings
- `Streamlit` for the frontend
- `pandas` and `scikit-learn` for data processing and recommendation logic

## Features

- Professional Streamlit UI with a styled landing section
- Sidebar-driven recommendation controls
- Popularity-based recommendations filtered by genre and review count
- Content-based movie matching using TF-IDF similarity
- Collaborative filtering using user-to-user cosine similarity
- Quick dataset insights, charts, and top-title summaries
- Cached data/model loading for a smoother app experience

## Project Structure

```text
movie_recommendation_system/
├── app.py
├── movies.csv
├── ratings.csv
├── ratings_sample.csv
├── requirements.txt
├── README.md
└── movie_recommendation.ipynb
```

## Recommendation Methods

### 1. Popularity-Based

This mode recommends highly rated movies within a selected genre. Users can control:

- the genre
- the minimum number of reviews
- the number of recommendations returned

This is useful for surfacing broadly liked movies with stronger rating confidence.

### 2. Content-Based

This mode recommends movies similar to a selected title by comparing:

- movie title text
- genre metadata

It uses TF-IDF vectorization and cosine similarity to find related movies.

### 3. Collaborative Filtering

This mode recommends movies for a specific user by identifying similar users based on past ratings. It then estimates unseen movie scores using weighted ratings from the nearest neighbors.

## Installation

### 1. Open the project folder

```bash
cd /mnt/c/Users/HP/Desktop/Portfolio/movie_recommendation_system
```

### 2. Create or use a virtual environment

If you already have the included `venv`, you can keep using it. Otherwise:

```bash
python -m venv venv
```

### 3. Install dependencies

Windows:

```bash
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Git Bash / WSL-style path:

```bash
venv/Scripts/python.exe -m pip install -r requirements.txt
```

## Run the App

Windows:

```bash
venv\Scripts\python.exe -m streamlit run app.py
```

Git Bash / WSL-style path:

```bash
venv/Scripts/python.exe -m streamlit run app.py
```

After startup, Streamlit will show a local URL in the terminal, usually:

```text
http://127.0.0.1:8501
```

## Dataset Summary

- Movies: 10,329
- Ratings: 105,339
- Users: 668

These values are based on the CSV files currently included in the project.

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn

## Notes

- The original notebook, `movie_recommendation.ipynb`, is still included for reference.
- The production-style app entry point is `app.py`.
- Dependency versions were adjusted to ensure Streamlit compatibility with pandas.
- The app uses static CSV data, not live movie APIs or real-time ratings.
- For deployment, the app defaults to `ratings_sample.csv` so it can run on lightweight hosting.
- To force local usage of the larger dataset, set `USE_FULL_RATINGS_DATA=1`.

## Deployment

### Streamlit Community Cloud

This project is designed to deploy cleanly on Streamlit Community Cloud.

1. Push this repo to GitHub.
2. Go to Streamlit Community Cloud.
3. Create a new app and select this repository.
4. Set the main file path to:

```text
app.py
```

No Vercel configuration is needed.

### Local Full Dataset Override

If you want to run against the larger local `ratings.csv` file instead of the bundled deployment sample:

Git Bash / WSL:

```bash
USE_FULL_RATINGS_DATA=1 venv/Scripts/python.exe -m streamlit run app.py
```

Windows Command Prompt:

```cmd
set USE_FULL_RATINGS_DATA=1
venv\Scripts\python.exe -m streamlit run app.py
```

## Future Improvements

- Add poster images and movie metadata from an external API
- Add fuzzy title search for better matching
- Add hybrid recommendations combining multiple strategies
- Add model evaluation metrics and recommendation quality tracking
- Add a toggle for switching between deployment sample data and full local datasets

## Author

Prepared as a professional Streamlit movie recommendation project using the provided portfolio dataset and notebook foundation.
