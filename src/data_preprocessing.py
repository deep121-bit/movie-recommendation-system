import pandas as pd


def load_and_prepare_data():
    # Load datasets
    movies = pd.read_csv("data/raw/movies.csv")
    tags = pd.read_csv("data/raw/tags.csv")

    # Keep required columns only
    movies = movies[["movieId", "title", "genres"]]

    # Merge all tags of each movie into one string
    movie_tags = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.astype(str)))
        .reset_index()
    )

    # Merge tags with movies
    movies = movies.merge(
        movie_tags,
        on="movieId",
        how="left"
    )

    # Fill missing values
    movies["genres"] = movies["genres"].fillna("")
    movies["tag"] = movies["tag"].fillna("")

    # Create content column
    movies["content"] = (
        movies["genres"] + " " + movies["tag"]
    )

    # Lowercase for better matching
    movies["content"] = movies["content"].str.lower()

    return movies