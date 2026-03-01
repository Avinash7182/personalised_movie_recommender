import numpy as np
import pandas as pd
import joblib
import math
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from tmdb import get_movie_poster


# ===============================
# Load Model & Encoders
# ===============================

model = load_model("movie_recommender_model.h5", compile=False)
user_encoder = joblib.load("user_encoder.pkl")
movie_encoder = joblib.load("movie_encoder.pkl")

movies = pd.read_csv(
    "ml-1m/movies.dat",
    sep="::",
    engine="python",
    names=["movieId", "title", "genres"],
    encoding="latin-1"
)

movies["genre_list"] = movies["genres"].apply(lambda x: x.split("|"))


# ===============================
# Hybrid Recommendation
# ===============================

def hybrid_recommend(user_id, top_n=10):

    if user_id not in user_encoder.classes_:
        return []

    user_encoded = user_encoder.transform([user_id])[0]

    valid_movies = []
    valid_movie_encoded = []

    for mid in movies["movieId"]:
        if mid in movie_encoder.classes_:
            valid_movies.append(mid)
            valid_movie_encoded.append(movie_encoder.transform([mid])[0])

    if not valid_movies:
        return []

    user_array = np.array([user_encoded] * len(valid_movie_encoded))
    movie_array = np.array(valid_movie_encoded)

    predictions = model.predict([user_array, movie_array], verbose=0).flatten()

    top_indices = predictions.argsort()[-top_n:][::-1]

    recommendations = []

    for idx in top_indices:
        movie_id = valid_movies[idx]
        movie_row = movies[movies["movieId"] == movie_id].iloc[0]

        pred_score = float(predictions[idx])
        confidence = round((pred_score / 5.0) * 100, 1)

        recommendations.append({
            "movie_id": int(movie_id),
            "title": movie_row["title"],
            "genres": movie_row["genres"],
            "predicted_rating": round(pred_score, 2),
            "confidence": confidence,
            "poster": get_movie_poster(movie_row["title"])
        })

    return recommendations


# ===============================
# Explain Recommendation
# ===============================

def explain_recommendation(user_id, movie_id):

    if user_id not in user_encoder.classes_:
        return {}

    if movie_id not in movie_encoder.classes_:
        return {}

    user_encoded = user_encoder.transform([user_id])[0]
    movie_encoded = movie_encoder.transform([movie_id])[0]

    pred = model.predict(
        [np.array([user_encoded]), np.array([movie_encoded])],
        verbose=0
    )[0][0]

    confidence = round((float(pred) / 5.0) * 100, 1)

    return {
        "predicted_rating": round(float(pred), 2),
        "confidence": confidence,
        "explanation": "Recommended based on similar user preferences and rating patterns."
    }


# ===============================
# Evaluation Metrics
# ===============================

def evaluate_model(ratings_path="ml-1m/ratings.dat", k=10, max_users=100):

    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"]
    )

    precision_scores = []
    recall_scores = []
    y_true = []
    y_pred = []
    all_recommended_movies = []

    users = user_encoder.classes_[:max_users]

    for user in users:

        user_ratings = ratings[ratings["userId"] == user]

        if len(user_ratings) < 5:
            continue

        train, test = train_test_split(user_ratings, test_size=0.2, random_state=42)

        relevant_movies = test["movieId"].tolist()

        recommendations = hybrid_recommend(user, top_n=k)
        recommended_ids = [r["movie_id"] for r in recommendations]

        if not recommended_ids:
            continue

        all_recommended_movies.extend(recommended_ids)

        hits = len(set(recommended_ids) & set(relevant_movies))

        precision_scores.append(hits / k)
        recall_scores.append(hits / len(relevant_movies))

        # RMSE
        for _, row in test.iterrows():

            if row["movieId"] not in movie_encoder.classes_:
                continue

            user_encoded = user_encoder.transform([user])[0]
            movie_encoded = movie_encoder.transform([row["movieId"]])[0]

            pred = model.predict(
                [np.array([user_encoded]), np.array([movie_encoded])],
                verbose=0
            )[0][0]

            y_true.append(row["rating"])
            y_pred.append(pred)

    if not precision_scores:
        return {
            "precision_at_10": 0,
            "recall_at_10": 0,
            "rmse": 0,
            "coverage": 0,
            "diversity": 0
        }

    precision = np.mean(precision_scores)
    recall = np.mean(recall_scores)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))

    # Coverage
    coverage_score = len(set(all_recommended_movies)) / len(movies)

    # Diversity (rating spread)
    diversity_score = np.std(y_pred) if y_pred else 0

    return {
        "precision_at_10": round(float(precision), 3),
        "recall_at_10": round(float(recall), 3),
        "rmse": round(float(rmse), 3),
        "coverage": round(float(coverage_score), 3),
        "diversity": round(float(diversity_score), 3)
    }


# ===============================
# Trending Engine
# ===============================

def get_trending_movies(top_n=10):

    ratings = pd.read_csv(
        "ml-1m/ratings.dat",
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"]
    )

    current_time = ratings["timestamp"].max()

    ratings["score"] = ratings["rating"] * np.exp(
        -(current_time - ratings["timestamp"]) / (60 * 60 * 24 * 30)
    )

    trending = (
        ratings.groupby("movieId")["score"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .index
        .tolist()
    )

    return trending


# ===============================
# Cold Start
# ===============================

def cold_start_recommend(preferred_genres, top_n=10):

    filtered = movies[
        movies["genre_list"].apply(
            lambda genres: any(g in genres for g in preferred_genres)
        )
    ]

    popular = filtered.head(top_n)

    results = []

    for _, row in popular.iterrows():
        results.append({
            "movie_id": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "poster": get_movie_poster(row["title"])
        })

    return results