import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches

# =========================
# LOAD DATA
# =========================
movies = pd.read_csv("data/raw/movies.csv")

print("\n=== DATA LOADED ===")
print("Shape:", movies.shape)

# =========================
# FEATURE ENGINEERING
# =========================
movies['genres'] = movies['genres'].fillna('')
movies['content'] = movies['title'] + " " + movies['genres']

# =========================
# TF-IDF
# =========================
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['content'])

print("\nTF-IDF Ready:", tfidf_matrix.shape)

# =========================
# MODEL
# =========================
model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(tfidf_matrix)

# index mapping
indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

movie_titles = movies['title'].tolist()

# =========================
# FUZZY MATCH FUNCTION
# =========================
def find_movie(title):
    matches = get_close_matches(title, movie_titles, n=1, cutoff=0.5)
    if matches:
        return matches[0]
    return None

# =========================
# RECOMMEND FUNCTION
# =========================
def recommend(movie_title, top_n=5):

    # fuzzy search first
    matched_title = find_movie(movie_title)

    if matched_title is None:
        return "Movie not found. Try another name."

    idx = indices[matched_title]

    distances, indices_found = model.kneighbors(
        tfidf_matrix[idx],
        n_neighbors=top_n + 1
    )

    movie_indices = indices_found.flatten()[1:]

    return movies['title'].iloc[movie_indices]

# =========================
# INTERACTIVE SYSTEM
# =========================
print("\n=== SMART MOVIE RECOMMENDER ===")

print("\nTip: You can type partial names like 'toy story', 'inception', etc.")

while True:
    user_input = input("\nEnter movie name (or type 'exit'): ")

    if user_input.lower() == "exit":
        print("Goodbye bro 👋")
        break

    results = recommend(user_input)

    print("\nTop Recommendations:")
    print(results)