import streamlit as st
import pickle
import pandas as pd
import requests
import os
from pathlib import Path
from dotenv import load_dotenv
from difflib import get_close_matches

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Recommendations",
    page_icon="🎬",
    layout="wide"
)

# =========================
# LOAD ENV
# =========================
load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"

# =========================
# LOAD CSS
# =========================
css_path = Path(__file__).parent.parent / "styles.css"

if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# =========================
# LOAD MODELS
# =========================
@st.cache_resource
def load_models():

    with open("models/recommender.pkl", "rb") as f:
        model = pickle.load(f)

    with open("models/tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)

    movies = pd.read_pickle("models/movies.pkl")

    tfidf_matrix = tfidf.transform(
        movies["content"]
    )

    return model, movies, tfidf_matrix


model, movies, tfidf_matrix = load_models()

movie_titles = movies["title"].tolist()

indices = pd.Series(
    movies.index,
    index=movies["title"]
).drop_duplicates()

# =========================
# FIND CLOSE MATCH
# =========================
def find_movie(movie_name):

    matches = get_close_matches(
        movie_name,
        movie_titles,
        n=1,
        cutoff=0.4
    )

    return matches[0] if matches else None


# =========================
# FETCH POSTER
# =========================
@st.cache_data
def fetch_poster(movie_name):

    if not TMDB_API_KEY:
        return None

    try:
        clean_name = movie_name.split("(")[0].strip()

        url = "https://api.themoviedb.org/3/search/movie"

        params = {
            "api_key": TMDB_API_KEY,
            "query": clean_name
        }

        response = requests.get(
            url,
            params=params,
            timeout=10
        )

        data = response.json()

        if data.get("results"):
            poster = data["results"][0].get(
                "poster_path"
            )

            if poster:
                return (
                    POSTER_BASE_URL
                    + poster
                )

    except:
        pass

    return None

@st.cache_data
def fetch_trailer(movie_name):

    if not TMDB_API_KEY:
        return None

    try:
        clean_name = movie_name.split("(")[0].strip()

        # Search movie
        search_url = "https://api.themoviedb.org/3/search/movie"

        search_response = requests.get(
            search_url,
            params={
                "api_key": TMDB_API_KEY,
                "query": clean_name
            },
            timeout=10
        )

        search_data = search_response.json()

        if not search_data.get("results"):
            return None

        movie_id = search_data["results"][0]["id"]

        # Get trailer
        video_url = f"https://api.themoviedb.org/3/movie/{movie_id}/videos"

        video_response = requests.get(
            video_url,
            params={
                "api_key": TMDB_API_KEY
            },
            timeout=10
        )

        video_data = video_response.json()

        for video in video_data.get("results", []):

            if (
                video.get("site") == "YouTube"
                and video.get("type") == "Trailer"
            ):
                return (
                    "https://www.youtube.com/watch?v="
                    + video["key"]
                )

    except:
        return None

    return None

# =========================
# RECOMMEND
# =========================
def recommend(movie_name, top_n=10):

    matched_movie = find_movie(
        movie_name
    )

    if matched_movie is None:
        return None, []

    idx = indices[
        matched_movie
    ]

    distances, movie_indices = (
        model.kneighbors(
            tfidf_matrix[idx],
            n_neighbors=top_n + 1
        )
    )

    recommended_movies = (
        movies.iloc[
            movie_indices.flatten()[1:]
        ]["title"]
        .tolist()
    )

    return matched_movie, recommended_movies


# =========================
# HEADER
# =========================
st.title("AI Movie Recommendations")

st.markdown(
"""
Find movies similar to your favorites
using AI-powered recommendations.
"""
)

st.write("")

# =========================
# SEARCH
# =========================
movie_input = st.text_input(
    "Search Movie",
    placeholder="Inception, Interstellar, Iron Man..."
)

top_n = st.slider(
    "Number of Recommendations",
    5,
    20,
    10
)

if st.button(
    "🎯 Get Recommendations",
    use_container_width=True
):

    matched_movie, recommendations = recommend(
        movie_input,
        top_n
    )

    if matched_movie is None:

        st.error(
            "Movie not found."
        )

    else:

        st.success(
            f"Showing recommendations for {matched_movie}"
        )

        st.write("")
        st.subheader(
            "🔥 Recommended For You"
        )

        cols = st.columns(5)

        for i, movie in enumerate(
            recommendations
        ):

            with cols[i % 5]:

                poster = fetch_poster(
                    movie
                )

                if poster:
                    st.image(
                        poster,
                        use_container_width=True
                    )

                st.markdown(
                    f"""
                    <div style="
                        text-align:center;
                        color:white;
                        font-weight:bold;
                        margin-top:10px;
                        margin-bottom:20px;
                    ">
                    {movie}
                    </div>
                    """,
                    unsafe_allow_html=True
                )