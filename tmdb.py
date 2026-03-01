import requests
import re

OMDB_API_KEY = "977a6549"

poster_cache = {}

def clean_title(title):
    # Remove year
    title = re.sub(r"\(\d{4}\)", "", title).strip()

    # Fix MovieLens format
    if ", The" in title:
        title = "The " + title.replace(", The", "")
    if ", A" in title:
        title = "A " + title.replace(", A", "")
    if ", An" in title:
        title = "An " + title.replace(", An", "")

    return title.strip()


def get_movie_poster(title):

    if title in poster_cache:
        return poster_cache[title]

    try:
        clean = clean_title(title)

        url = f"http://www.omdbapi.com/?apikey={OMDB_API_KEY}&t={clean}"
        response = requests.get(url, timeout=5)
        data = response.json()

        if data.get("Response") == "True" and data.get("Poster") != "N/A":
            poster_cache[title] = data["Poster"]
            return data["Poster"]

    except Exception as e:
        print("OMDB ERROR:", e)

    fallback = "https://via.placeholder.com/300x450?text=No+Image"
    poster_cache[title] = fallback
    return fallback