import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from data_preprocessing import load_and_prepare_data


# ==========================
# LOAD DATA
# ==========================
movies = load_and_prepare_data()

print("Movies Loaded:", movies.shape)

# ==========================
# TF-IDF
# ==========================
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

tfidf_matrix = tfidf.fit_transform(
    movies["content"]
)

print("TF-IDF Shape:", tfidf_matrix.shape)

# ==========================
# TRAIN KNN MODEL
# ==========================
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=11
)

model.fit(tfidf_matrix)

print("Model Training Complete")

# ==========================
# SAVE FILES
# ==========================
with open("models/recommender.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("models/movies.pkl", "wb") as f:
    pickle.dump(movies, f)

print("All files saved successfully!")