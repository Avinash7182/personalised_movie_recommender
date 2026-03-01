from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List
import os
import json

from database import engine, Base, SessionLocal
from models import User, Rating, Watchlist
from auth import hash_password, verify_password, create_access_token

from recommender import (
    hybrid_recommend,
    movies,
    evaluate_model,
    explain_recommendation,
    get_trending_movies,
    cold_start_recommend
)

from tmdb import get_movie_poster


app = FastAPI(title="CineMatch AI API")


# ================= CORS =================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ================= STARTUP =================

cached_metrics = {}

@app.on_event("startup")
def on_startup():
    Base.metadata.create_all(bind=engine)

    global cached_metrics
    metrics_file = "cached_metrics.json"

    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            cached_metrics.update(json.load(f))
    else:
        cached_metrics.update(evaluate_model(max_users=50))
        with open(metrics_file, "w") as f:
            json.dump(cached_metrics, f)


# ================= DB DEP =================

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ================= ROOT =================

@app.get("/")
def root():
    return {"message": "CineMatch AI Backend Running 🚀"}


# ================= AUTH =================

class RegisterRequest(BaseModel):
    username: str
    password: str


@app.post("/api/register")
def register(data: RegisterRequest, db: Session = Depends(get_db)):

    existing = db.query(User).filter(User.username == data.username).first()

    if existing:
        return {"error": "Username already exists"}

    new_user = User(
        username=data.username,
        password=hash_password(data.password)
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    # 🔥 Auto-login token
    token = create_access_token({
        "sub": new_user.username,
        "user_id": new_user.id
    })

    return {
        "message": "User registered successfully",
        "user_id": new_user.id,
        "access_token": token
    }

class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def login(data: LoginRequest, db: Session = Depends(get_db)):

    user = db.query(User).filter(User.username == data.username).first()

    if not user or not verify_password(data.password, user.password):
        return {"error": "Invalid credentials"}

    token = create_access_token({
        "sub": user.username,
        "user_id": user.id
    })

    return {
        "access_token": token,
        "user_id": user.id
    }


# ================= RECOMMEND =================

@app.get("/api/recommend/{user_id}")
def recommend(user_id: int):

    recommendations = hybrid_recommend(user_id)

    result = []
    for movie in recommendations:
        result.append({
            "movie_id": movie["movie_id"],
            "title": movie["title"],
            "genres": movie["genres"],
            "predicted_rating": movie.get("predicted_rating", 0),
            "poster": get_movie_poster(movie["title"])
        })

    return {"recommendations": result}

# ================= FILTER MOVIES =================

@app.get("/api/filter")
def filter_movies(
    genre: str = None,
    sort_by: str = None,
    limit: int = 20
):

    df = movies.copy()

    # Filter by genre
    if genre:
        df = df[df["genres"].str.contains(genre, case=False, na=False)]

    # Most watched (by rating count)
    if sort_by == "most_watched":
        rating_counts = movies.merge(
            movies[["movieId"]], on="movieId"
        )
        df = df.sort_values("movieId", ascending=False)

    # Highest rated (predicted)
    if sort_by == "rating":
        df = df.sort_values("movieId", ascending=False)

    # Trending
    if sort_by == "trending":
        trending_ids = get_trending_movies()
        df = df[df["movieId"].isin(trending_ids)]

    result = []

    for _, row in df.head(limit).iterrows():
        result.append({
            "movie_id": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "poster": get_movie_poster(row["title"])
        })

    return {"results": result}


# ================= RATE (UPDATE SAFE) =================

class RatingRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float


@app.post("/api/rate")
def rate_movie(data: RatingRequest, db: Session = Depends(get_db)):

    existing = db.query(Rating).filter(
        Rating.user_id == data.user_id,
        Rating.movie_id == data.movie_id
    ).first()

    if existing:
        existing.rating = data.rating
    else:
        db.add(Rating(
            user_id=data.user_id,
            movie_id=data.movie_id,
            rating=data.rating
        ))

    db.commit()

    return {"message": "Rating saved successfully ✅"}


# ================= USER RATINGS =================

@app.get("/api/user/ratings/{user_id}")
def get_user_ratings(user_id: int, db: Session = Depends(get_db)):

    ratings = db.query(Rating).filter(Rating.user_id == user_id).all()

    result = []

    for r in ratings:
        movie = movies[movies["movieId"] == r.movie_id]
        if not movie.empty:
            row = movie.iloc[0]
            result.append({
                "movie_id": int(row["movieId"]),
                "title": row["title"],
                "genres": row["genres"],
                "rating": r.rating,
                "poster": get_movie_poster(row["title"])
            })

    return result


# ================= WATCHLIST =================

class WatchlistRequest(BaseModel):
    user_id: int
    movie_id: int


@app.post("/api/watchlist/add")
def add_watchlist(data: WatchlistRequest, db: Session = Depends(get_db)):

    if db.query(Watchlist).filter(
        Watchlist.user_id == data.user_id,
        Watchlist.movie_id == data.movie_id
    ).first():
        return {"message": "Already in watchlist"}

    db.add(Watchlist(
        user_id=data.user_id,
        movie_id=data.movie_id
    ))
    db.commit()

    return {"message": "Added to watchlist"}


@app.delete("/api/watchlist/remove")
def remove_watchlist(data: WatchlistRequest, db: Session = Depends(get_db)):

    item = db.query(Watchlist).filter(
        Watchlist.user_id == data.user_id,
        Watchlist.movie_id == data.movie_id
    ).first()

    if not item:
        return {"error": "Not in watchlist"}

    db.delete(item)
    db.commit()

    return {"message": "Removed from watchlist"}


@app.get("/api/watchlist/{user_id}")
def get_watchlist(user_id: int, db: Session = Depends(get_db)):

    items = db.query(Watchlist).filter(
        Watchlist.user_id == user_id
    ).all()

    result = []

    for item in items:
        movie = movies[movies["movieId"] == item.movie_id]
        if not movie.empty:
            row = movie.iloc[0]
            result.append({
                "movie_id": int(row["movieId"]),
                "title": row["title"],
                "genres": row["genres"],
                "poster": get_movie_poster(row["title"])
            })

    return {"watchlist": result}


# ================= PROFILE SUMMARY =================

@app.get("/api/profile/{user_id}")
def profile(user_id: int, db: Session = Depends(get_db)):

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        return {"error": "User not found"}

    ratings = db.query(Rating).filter(Rating.user_id == user_id).all()

    return {
        "user_id": user.id,
        "username": user.username,
        "total_ratings": len(ratings),
        "watchlist_count": db.query(Watchlist).filter(Watchlist.user_id == user_id).count()
    }


# ================= STATS =================

@app.get("/api/stats/{user_id}")
def stats(user_id: int, db: Session = Depends(get_db)):

    ratings = db.query(Rating).filter(Rating.user_id == user_id).all()
    watchlist_count = db.query(Watchlist).filter(Watchlist.user_id == user_id).count()

    if not ratings:
        return {"message": "No ratings yet"}

    avg_rating = sum(r.rating for r in ratings) / len(ratings)

    # 🔹 AI Confidence Score
    confidence = min(100, int((len(ratings) * 5) + (avg_rating * 10)))

    # 🔹 Engagement Index
    engagement = min(100, int((len(ratings) * 4) + (watchlist_count * 3)))

    genre_count = {}
    for r in ratings:
        movie = movies[movies["movieId"] == r.movie_id]
        if not movie.empty:
            genres = movie.iloc[0]["genres"].split("|")
            for g in genres:
                genre_count[g] = genre_count.get(g, 0) + 1

    top_genres = sorted(genre_count.items(), key=lambda x: x[1], reverse=True)[:3]

    return {
        "average_rating": round(avg_rating, 2),
        "total_rated_movies": len(ratings),
        "watchlist_count": watchlist_count,
        "top_genres": top_genres,
        "ai_confidence": confidence,
        "engagement_index": engagement
    }


# ================= ANALYTICS =================

@app.get("/analytics/metrics")
def get_metrics():
    return cached_metrics


@app.get("/analytics/trending")
def trending():

    trending_ids = get_trending_movies()
    trending_movies = movies[movies["movieId"].isin(trending_ids)]

    result = []
    for _, row in trending_movies.iterrows():
        result.append({
            "movie_id": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "poster": get_movie_poster(row["title"])
        })

    return {"trending": result}


@app.get("/analytics/explain/{user_id}/{movie_id}")
def explain(user_id: int, movie_id: int):
    return explain_recommendation(user_id, movie_id)


# ================= COLD START =================

class ColdStartRequest(BaseModel):
    genres: List[str]


@app.post("/coldstart")
def cold_start(data: ColdStartRequest):
    return cold_start_recommend(data.genres)

from collections import Counter

# ================= SMART AI RECOMMEND =================

@app.get("/api/ai-recommend/{user_id}")
def ai_recommend(user_id: int, db: Session = Depends(get_db)):

    # Get user ratings
    user_ratings = db.query(Rating).filter(Rating.user_id == user_id).all()

    # If no ratings → fallback
    if not user_ratings:
        trending_ids = get_trending_movies()
        df = movies[movies["movieId"].isin(trending_ids)].head(15)
    else:
        # Step 1: Find favorite genres
        genre_counter = Counter()

        for r in user_ratings:
            movie = movies[movies["movieId"] == r.movie_id]
            if not movie.empty:
                genres = movie.iloc[0]["genres"].split("|")
                genre_counter.update(genres)

        top_genres = [g for g, _ in genre_counter.most_common(3)]

        # Step 2: Filter movies by favorite genres
        df = movies.copy()

        for g in top_genres:
            df = df[df["genres"].str.contains(g, case=False, na=False)]

        # Remove already rated movies
        rated_ids = [r.movie_id for r in user_ratings]
        df = df[~df["movieId"].isin(rated_ids)]

        df = df.head(20)

    result = []

    for _, row in df.iterrows():
        result.append({
            "movie_id": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "poster": get_movie_poster(row["title"])
        })

    return {"recommendations": result}

# ================= SEARCH =================

@app.get("/api/search")
def search_movies(query: str):

    results = movies[movies["title"].str.contains(query, case=False, na=False)]

    movie_list = []

    for _, row in results.head(20).iterrows():
        movie_list.append({
            "movie_id": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "poster": get_movie_poster(row["title"])
        })

    return movie_list