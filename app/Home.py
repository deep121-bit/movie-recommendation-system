import streamlit as st
import pickle
import random
import requests
import os
from dotenv import load_dotenv

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================
# LOAD ENV
# ==========================
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
BACKDROP_BASE_URL = "https://image.tmdb.org/t/p/original"
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750/141414/E50914?text=No+Poster"

# ==========================
# LOAD CSS
# ==========================
def load_css(path: str):
    if os.path.exists(path):
        with open(path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render_html(html: str):
    """
    Render raw HTML via st.markdown safely.

    Streamlit's markdown parser treats 4+ leading spaces on a line as an
    indented code block, which turns nested/indented HTML (like Python
    triple-quoted f-strings) into literal visible text instead of real
    markup. Stripping per-line whitespace before rendering avoids that.
    """
    flat = "\n".join(line.strip() for line in html.strip().splitlines())
    st.markdown(flat, unsafe_allow_html=True)

load_css("style.css")

if not TMDB_API_KEY:
    st.warning("⚠️ TMDB_API_KEY not found in environment — posters and backdrops will not load.")

# ==========================
# LOAD MOVIES
# ==========================
MOVIES_PATH = "models/movies.pkl"

if not os.path.exists(MOVIES_PATH):
    st.error(f"Could not find `{MOVIES_PATH}`. Please make sure the model file exists.")
    st.stop()

with open(MOVIES_PATH, "rb") as f:
    movies = pickle.load(f)

if "title" not in movies.columns or movies.empty:
    st.error("The movies dataset is missing a 'title' column or is empty.")
    st.stop()

# ==========================
# FETCH POSTER + BACKDROP
# ==========================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_movie_media(movie_name: str):
    """Returns {'poster': url|None, 'backdrop': url|None} for a movie title."""
    if not TMDB_API_KEY:
        return {"poster": None, "backdrop": None}

    clean_name = movie_name.split("(")[0].strip()

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": TMDB_API_KEY, "query": clean_name},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results")

        if results:
            r = results[0]
            poster = POSTER_BASE_URL + r["poster_path"] if r.get("poster_path") else None
            backdrop = BACKDROP_BASE_URL + r["backdrop_path"] if r.get("backdrop_path") else None
            return {"poster": poster, "backdrop": backdrop}

    except requests.exceptions.RequestException:
        pass

    return {"poster": None, "backdrop": None}


# ==========================
# RENDER: TOP NAV
# ==========================
def render_navbar():
    render_html(
        """
        <div class="cm-navbar">
            <div class="cm-logo">CINE<span>MATCH</span></div>
            <div class="cm-nav-links">
                <span class="active">Home</span>
                <span>Trending</span>
                <span>Top Picks</span>
                <span>My List</span>
            </div>
        </div>
        """
    )


# ==========================
# RENDER: HERO BANNER
# ==========================
def render_hero(title: str, backdrop_url):
    if backdrop_url:
        bg_layer = (
            f"linear-gradient(180deg, rgba(0,0,0,0.15) 0%, rgba(0,0,0,0.55) 55%, #000000 100%), "
            f"url('{backdrop_url}')"
        )
    else:
        bg_layer = "linear-gradient(180deg, #1a1a1a 0%, #000000 100%)"

    render_html(
        f"""
        <div class="cm-hero" style="background-image: {bg_layer};">
            <div class="cm-hero-content">
                <div class="cm-hero-badge">🎬 Featured Pick</div>
                <h1 class="cm-hero-title">{title}</h1>
                <p class="cm-hero-sub">
                    Handpicked for you by our recommendation engine.
                </p>
                <div class="cm-hero-buttons">
                    <button class="cm-btn-primary">▶&nbsp; Play</button>
                    <button class="cm-btn-secondary">ⓘ&nbsp; More Info</button>
                </div>
            </div>
        </div>
        """
    )


# ==========================
# RENDER: MOVIE ROW (horizontal carousel)
# ==========================
def render_row(section_title: str, titles: list):
    if not titles:
        return

    cards_html = []
    for movie_name in titles:
        media = fetch_movie_media(movie_name)
        poster = media["poster"] or PLACEHOLDER_POSTER
        # Built flush-left and on one logical line per element on purpose —
        # avoids re-introducing the indentation that broke markdown parsing.
        cards_html.append(
            f'<div class="cm-card">'
            f'<img src="{poster}" loading="lazy" alt="{movie_name}" />'
            f'<div class="cm-card-overlay"><span>{movie_name}</span></div>'
            f'</div>'
        )

    render_html(
        f"""
        <div class="cm-row">
            <h2 class="cm-row-title">{section_title}</h2>
            <div class="cm-row-track">
                {''.join(cards_html)}
            </div>
        </div>
        """
    )


# ==========================
# PICK RANDOM MOVIES (safe against small datasets)
# ==========================
all_titles = movies["title"].tolist()
sample_size = min(25, len(all_titles))
random_movies = random.sample(all_titles, sample_size)

# ==========================
# PAGE LAYOUT
# ==========================
render_navbar()

if random_movies:
    hero_title = random_movies[0]
    hero_media = fetch_movie_media(hero_title)
    render_hero(hero_title, hero_media["backdrop"])
    remaining = random_movies[1:]
else:
    remaining = []

row_labels = ["🔥 Trending Now", "⭐ Top Picks For You", "🚀 Discover More"]
row_size = 8
chunks = [remaining[i:i + row_size] for i in range(0, len(remaining), row_size)][:len(row_labels)]

for label, chunk in zip(row_labels, chunks):
    render_row(label, chunk)

st.write("")
st.success(
    "Open the 🎬 Recommendations page from the sidebar to get AI recommendations."
)