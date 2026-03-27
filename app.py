from pathlib import Path
import re
import os

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent
MOVIES_PATH = BASE_DIR / "movies.csv"
DEFAULT_RATINGS_PATH = BASE_DIR / "ratings_sample.csv"
FULL_RATINGS_PATH = BASE_DIR / "ratings.csv"


st.set_page_config(
    page_title="Movie Recommendation Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            :root {
                --page-bg: #f4f7fb;
                --panel-bg: rgba(255, 255, 255, 0.94);
                --panel-border: rgba(191, 219, 254, 0.9);
                --text-main: #0f172a;
                --text-soft: #475569;
                --accent: #2563eb;
                --accent-soft: #dbeafe;
                --sidebar-top: #0f172a;
                --sidebar-bottom: #172554;
            }
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(147, 197, 253, 0.45), transparent 24%),
                    radial-gradient(circle at top right, rgba(125, 211, 252, 0.22), transparent 20%),
                    linear-gradient(180deg, #f8fbff 0%, #edf4ff 42%, #f7f9fc 100%);
                color: var(--text-main);
            }
            .block-container {
                padding-top: 2rem;
            }
            .hero {
                padding: 2rem 2.2rem;
                border-radius: 24px;
                background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 52%, #0ea5e9 100%);
                color: #eff6ff;
                box-shadow: 0 28px 60px rgba(30, 64, 175, 0.18);
                margin-bottom: 1.25rem;
            }
            .hero h1 {
                margin: 0 0 0.6rem 0;
                font-size: 2.4rem;
                line-height: 1.1;
                color: #f8fbff !important;
            }
            .hero p {
                margin: 0;
                font-size: 1rem;
                max-width: 760px;
                color: rgba(239, 246, 255, 0.92) !important;
            }
            .section-card {
                background: var(--panel-bg);
                border: 1px solid var(--panel-border);
                border-radius: 20px;
                padding: 1.2rem 1.2rem 0.6rem;
                box-shadow: 0 18px 44px rgba(15, 23, 42, 0.08);
            }
            .content-card {
                background: rgba(255, 255, 255, 0.96);
                border: 1px solid rgba(203, 213, 225, 0.82);
                border-radius: 22px;
                padding: 1.1rem 1.1rem 0.9rem;
                box-shadow: 0 18px 44px rgba(15, 23, 42, 0.08);
                height: 100%;
            }
            [data-testid="stMetric"] label {
                color: var(--text-soft) !important;
            }
            div[data-testid="stMetric"] {
                background: linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.98));
                border: 1px solid rgba(203, 213, 225, 0.9);
                border-top: 4px solid rgba(37, 99, 235, 0.22);
                padding: 0.8rem;
                border-radius: 16px;
                box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
            }
            div[data-testid="stMetricLabel"] p {
                color: var(--text-soft) !important;
                font-weight: 600;
            }
            div[data-testid="stMetricValue"] {
                color: var(--text-main) !important;
                font-weight: 700;
            }
            .stMarkdown,
            .stCaption,
            [data-testid="stHeadingWithActionElements"] {
                color: var(--text-main);
            }
            h2, h3 {
                color: #0f172a !important;
                letter-spacing: -0.02em;
            }
            [data-testid="stVerticalBlock"] > [style*="flex-direction: column;"] > [data-testid="stHorizontalBlock"] {
                gap: 1rem;
            }
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, var(--sidebar-top) 0%, var(--sidebar-bottom) 100%);
                border-right: 1px solid rgba(148, 163, 184, 0.16);
            }
            section[data-testid="stSidebar"] * {
                color: #e2e8f0;
            }
            section[data-testid="stSidebar"] .stRadio label,
            section[data-testid="stSidebar"] .stSelectbox label,
            section[data-testid="stSidebar"] .stSlider label,
            section[data-testid="stSidebar"] .stNumberInput label,
            section[data-testid="stSidebar"] .stTextInput label {
                color: #cbd5e1;
                font-weight: 600;
            }
            section[data-testid="stSidebar"] .stRadio > div {
                gap: 0.35rem;
            }
            section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
                gap: 0.35rem;
            }
            section[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] {
                align-items: center;
            }
            section[data-testid="stSidebar"] [data-baseweb="select"] > div,
            section[data-testid="stSidebar"] .stTextInput input,
            section[data-testid="stSidebar"] .stNumberInput input {
                background: rgba(15, 23, 42, 0.72);
                color: #f8fafc;
                border: 1px solid rgba(148, 163, 184, 0.26);
            }
            section[data-testid="stSidebar"] .stNumberInput [data-baseweb="input"] {
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.26);
                border-radius: 12px;
                overflow: hidden;
            }
            section[data-testid="stSidebar"] .stNumberInput button {
                background: rgba(255, 255, 255, 0.06);
                color: #e2e8f0;
                border: none;
            }
            section[data-testid="stSidebar"] .stNumberInput button:hover {
                background: rgba(255, 255, 255, 0.12);
            }
            .stSelectbox [data-baseweb="select"] > div {
                border-radius: 12px;
            }
            .stSlider [data-baseweb="slider"] [role="slider"] {
                background: var(--accent);
            }
            div[data-testid="stDataFrame"] {
                border-radius: 18px;
                overflow: hidden;
                border: 1px solid rgba(203, 213, 225, 0.7);
                background: rgba(255, 255, 255, 0.96);
            }
            div[data-testid="stDataFrame"] * {
                color: var(--text-main) !important;
            }
            .dataframe, .stTable table {
                background: white !important;
                border-radius: 16px;
                overflow: hidden;
            }
            .stTable th {
                background: #eff6ff !important;
                color: #1e3a8a !important;
                font-weight: 700 !important;
            }
            .stTable td {
                color: #0f172a !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def resolve_ratings_path() -> Path:
    env_path = os.getenv("MOVIE_RATINGS_PATH")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate

    use_full_data = os.getenv("USE_FULL_RATINGS_DATA", "").lower() in {"1", "true", "yes"}
    if use_full_data and FULL_RATINGS_PATH.exists():
        return FULL_RATINGS_PATH

    if DEFAULT_RATINGS_PATH.exists():
        return DEFAULT_RATINGS_PATH

    return FULL_RATINGS_PATH


@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    movies = pd.read_csv(MOVIES_PATH)
    ratings_path = resolve_ratings_path()
    ratings = pd.read_csv(ratings_path)

    movies["genres"] = movies["genres"].fillna("Unknown")
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)$")
    movies["clean_title"] = movies["title"].str.replace(r"\s+\(\d{4}\)$", "", regex=True)

    merged = ratings.merge(movies, on="movieId", how="inner")
    return movies, ratings, merged, ratings_path.name


@st.cache_resource(show_spinner=False)
def build_models() -> dict[str, object]:
    movies, ratings, merged, _ = load_data()

    corpus = (
        movies["clean_title"].fillna("")
        + " "
        + movies["genres"].str.replace("|", " ", regex=False)
    )
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(corpus)

    rating_summary = (
        merged.groupby(["movieId", "title", "genres", "year"], as_index=False)
        .agg(avg_rating=("rating", "mean"), review_count=("rating", "count"))
        .sort_values(["avg_rating", "review_count"], ascending=[False, False])
    )

    user_item = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    user_similarity = cosine_similarity(user_item.fillna(0))
    similarity_frame = pd.DataFrame(
        user_similarity, index=user_item.index, columns=user_item.index
    )

    return {
        "tfidf_matrix": tfidf_matrix,
        "rating_summary": rating_summary,
        "user_item": user_item,
        "user_similarity": similarity_frame,
    }


def available_genres(movies: pd.DataFrame) -> list[str]:
    genres = (
        movies["genres"]
        .str.split("|")
        .explode()
        .dropna()
        .loc[lambda s: s != "(no genres listed)"]
        .sort_values()
        .unique()
        .tolist()
    )
    return genres


def recommend_by_popularity(
    summary: pd.DataFrame, genre: str, min_reviews: int, top_n: int
) -> pd.DataFrame:
    filtered = summary[
        summary["genres"].str.contains(re.escape(genre), case=False, na=False)
        & (summary["review_count"] >= min_reviews)
    ].copy()
    return filtered.head(top_n)


def recommend_by_content(
    movies: pd.DataFrame, tfidf_matrix, title_query: str, top_n: int
) -> tuple[pd.Series | None, pd.DataFrame]:
    matches = movies[movies["title"].str.contains(title_query, case=False, na=False)].copy()
    if matches.empty:
        return None, pd.DataFrame()

    selected = matches.iloc[0]
    movie_idx = selected.name
    similarity_scores = cosine_similarity(tfidf_matrix[movie_idx], tfidf_matrix).flatten()
    candidate_idx = similarity_scores.argsort()[::-1]
    candidate_idx = [idx for idx in candidate_idx if idx != movie_idx][:top_n]

    recommendations = movies.iloc[candidate_idx][["title", "genres", "year"]].copy()
    recommendations["similarity"] = similarity_scores[candidate_idx]
    return selected, recommendations


def recommend_for_user(
    movies: pd.DataFrame,
    user_item: pd.DataFrame,
    similarity_frame: pd.DataFrame,
    user_id: int,
    top_n: int,
    neighbor_count: int,
) -> pd.DataFrame:
    if user_id not in user_item.index:
        return pd.DataFrame()

    seen = user_item.loc[user_id].dropna().index
    neighbors = (
        similarity_frame.loc[user_id]
        .drop(index=user_id)
        .sort_values(ascending=False)
        .head(neighbor_count)
    )
    neighbors = neighbors[neighbors > 0]
    if neighbors.empty:
        return pd.DataFrame()

    weighted_scores = user_item.loc[neighbors.index].mul(neighbors, axis=0)
    score_sum = weighted_scores.sum(axis=0)
    weight_sum = user_item.loc[neighbors.index].notna().mul(neighbors, axis=0).sum(axis=0)

    predictions = (score_sum / weight_sum).dropna()
    predictions = predictions.drop(labels=seen, errors="ignore").sort_values(ascending=False)

    recommendations = (
        movies[movies["movieId"].isin(predictions.head(top_n).index)]
        .copy()
        .assign(predicted_rating=lambda frame: frame["movieId"].map(predictions))
        .sort_values("predicted_rating", ascending=False)
    )
    return recommendations[["title", "genres", "year", "predicted_rating"]]


def render_overview(
    movies: pd.DataFrame, ratings: pd.DataFrame, merged: pd.DataFrame, ratings_source_name: str
) -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Movie Recommendation Studio</h1>
            <p>
                Explore curated movie suggestions through popularity trends, title similarity,
                and collaborative filtering. The experience is designed to feel like a polished
                product page rather than a notebook demo.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        f"This app uses a static historical CSV dataset bundled with the project "
        f"(`{ratings_source_name}`). Recommendations, ratings, and counts are not live movie data."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Movies", f"{movies['movieId'].nunique():,}")
    col2.metric("Ratings", f"{ratings.shape[0]:,}")
    col3.metric("Users", f"{ratings['userId'].nunique():,}")
    col4.metric("Genres", f"{len(available_genres(movies)):,}")

    with st.container():
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        left, right = st.columns([1.2, 1])

        genre_counts = (
            merged.assign(genre=merged["genres"].str.split("|"))
            .explode("genre")
            .query("genre != '(no genres listed)'")
            .groupby("genre")["movieId"]
            .nunique()
            .sort_values(ascending=False)
            .head(10)
        )

        top_titles = (
            merged.groupby("title", as_index=False)
            .agg(avg_rating=("rating", "mean"), review_count=("rating", "count"))
            .query("review_count >= 100")
            .sort_values(["avg_rating", "review_count"], ascending=[False, False])
            .head(10)
        )

        genre_chart = (
            alt.Chart(
                genre_counts.reset_index(name="movie_count"),
                height=320,
            )
            .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, color="#60a5fa")
            .encode(
                x=alt.X("genre:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-90, labelColor="#475569")),
                y=alt.Y("movie_count:Q", title=None, axis=alt.Axis(gridColor="#dbeafe", tickColor="#cbd5e1", labelColor="#475569")),
                tooltip=[
                    alt.Tooltip("genre:N", title="Genre"),
                    alt.Tooltip("movie_count:Q", title="Movies"),
                ],
            )
            .properties(
                background="white",
            )
            .configure_view(strokeOpacity=0)
        )

        with left:
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            st.subheader("Most represented genres")
            st.altair_chart(genre_chart, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with right:
            st.markdown('<div class="content-card">', unsafe_allow_html=True)
            st.subheader("Best-rated popular titles")
            display_titles = top_titles.rename(
                columns={
                    "title": "Title",
                    "avg_rating": "Average Rating",
                    "review_count": "Reviews",
                }
            ).copy()
            display_titles["Average Rating"] = display_titles["Average Rating"].map(lambda value: f"{value:.3f}")
            st.table(display_titles)
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_styles()
    movies, ratings, merged, ratings_source_name = load_data()
    models = build_models()

    render_overview(movies, ratings, merged, ratings_source_name)

    st.sidebar.title("Recommendation Controls")
    mode = st.sidebar.radio(
        "Choose a mode",
        [
            "Popularity Based",
            "Content Based",
            "Collaborative Filtering",
        ],
    )

    if mode == "Popularity Based":
        st.subheader("Popularity-Based Discovery")
        st.caption("Surface the highest-rated movies within a genre, filtered by review volume.")

        genre = st.sidebar.selectbox("Genre", available_genres(movies), index=4)
        min_reviews = st.sidebar.slider("Minimum reviews", min_value=10, max_value=250, value=75, step=5)
        top_n = st.sidebar.slider("Number of recommendations", min_value=5, max_value=20, value=10)

        results = recommend_by_popularity(models["rating_summary"], genre, min_reviews, top_n)
        if results.empty:
            st.warning("No movies matched that genre and review threshold. Try reducing the minimum reviews.")
        else:
            st.dataframe(
                results.rename(
                    columns={
                        "title": "Title",
                        "genres": "Genres",
                        "year": "Year",
                        "avg_rating": "Average Rating",
                        "review_count": "Reviews",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    elif mode == "Content Based":
        st.subheader("Content-Based Similarity")
        st.caption("Find films related to a title using TF-IDF similarity across names and genres.")

        default_title = "Toy Story"
        title_query = st.sidebar.text_input("Movie title", value=default_title)
        top_n = st.sidebar.slider("Number of recommendations", min_value=5, max_value=20, value=10)

        if title_query.strip():
            selected, results = recommend_by_content(
                movies, models["tfidf_matrix"], title_query.strip(), top_n
            )
            if selected is None:
                st.warning("No matching movie title was found. Try a broader search phrase.")
            else:
                st.info(f"Using closest title match: {selected['title']}")
                st.dataframe(
                    results.rename(
                        columns={
                            "title": "Title",
                            "genres": "Genres",
                            "year": "Year",
                            "similarity": "Similarity Score",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.warning("Enter a movie title to get recommendations.")

    else:
        st.subheader("Collaborative Filtering")
        st.caption("Recommend movies for a user based on behavior from similar users in the dataset.")

        max_user = int(ratings["userId"].max())
        user_id = st.sidebar.number_input("User ID", min_value=1, max_value=max_user, value=1, step=1)
        neighbor_count = st.sidebar.slider("Similar users", min_value=3, max_value=50, value=10)
        top_n = st.sidebar.slider("Number of recommendations", min_value=5, max_value=20, value=10)

        results = recommend_for_user(
            movies,
            models["user_item"],
            models["user_similarity"],
            int(user_id),
            top_n,
            neighbor_count,
        )
        if results.empty:
            st.warning("No collaborative recommendations were available for that user. Try another user ID.")
        else:
            st.dataframe(
                results.rename(
                    columns={
                        "title": "Title",
                        "genres": "Genres",
                        "year": "Year",
                        "predicted_rating": "Predicted Rating",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
