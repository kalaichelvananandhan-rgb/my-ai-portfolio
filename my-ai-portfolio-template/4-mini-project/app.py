import html
import json
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


load_dotenv()

REQUIRED_COLUMNS = {"movie_id", "title", "language", "genres", "year", "rating", "plot"}
MOOD_GENRES = {
    "feel-good": ["Comedy", "Romance", "Animation", "Family", "Musical"],
    "thrilling": ["Thriller", "Action", "Crime", "Horror", "Mystery"],
}
DEFAULT_MODEL = "llama-3.3-70b-versatile"


st.set_page_config(page_title="Movie Mood Matcher", page_icon="🎬", layout="wide")

st.title("🎬 Movie Mood Matcher")
st.caption("Find your next movie using your favourites, preferred language, and current mood.")

uploaded_file = st.file_uploader("Upload your movie CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV to get started. Required columns: " + ", ".join(sorted(REQUIRED_COLUMNS)))
    st.stop()

try:
    movies = pd.read_csv(uploaded_file)
except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not read this CSV. Please upload a valid, non-empty CSV file. Details: {error}")
    st.stop()

if movies.empty:
    st.error("The uploaded CSV has no movie rows. Please upload a non-empty movie dataset.")
    st.stop()

missing_columns = REQUIRED_COLUMNS.difference(movies.columns)
if missing_columns:
    st.error("This CSV is missing required columns: " + ", ".join(sorted(missing_columns)))
    st.stop()

movies = movies.dropna(subset=["movie_id", "title", "language", "genres"]).copy()
if movies.empty:
    st.error("The CSV has no usable movie rows. Check that movie_id, title, language, and genres are populated.")
    st.stop()

for column in ("title", "language", "genres", "plot"):
    movies[column] = movies[column].fillna("").astype(str).str.strip()
movies["movie_id"] = movies["movie_id"].astype(str)
movies["genres_list"] = movies["genres"].str.split("|")
movies["year"] = pd.to_numeric(movies["year"], errors="coerce")
movies["rating"] = pd.to_numeric(movies["rating"], errors="coerce")
movies = movies[(movies["title"] != "") & (movies["language"] != "") & (movies["genres"] != "")]

if movies.empty:
    st.error("The CSV has no usable movie rows after checking its required fields.")
    st.stop()

st.subheader("Movie dataset preview")
st.dataframe(movies.drop(columns=["genres_list"]), use_container_width=True, hide_index=True)

st.subheader("Your preferences")
titles = sorted(movies["title"].unique().tolist())
favourite_titles = st.multiselect(
    "Choose a few favourite movies",
    options=titles,
    help="We use these movies to find overlaps and explain why each recommendation may suit you.",
)

mood = st.selectbox("What are you in the mood for?", options=list(MOOD_GENRES))
with st.expander("Mood-to-genre mapping (JSON)"):
    st.json(MOOD_GENRES)

all_genres = sorted({genre for genres in movies["genres_list"] for genre in genres if genre})
favourite_rows = movies[movies["title"].isin(favourite_titles)]
default_genres = sorted(
    set(MOOD_GENRES[mood]).union(
        genre for genres in favourite_rows["genres_list"] for genre in genres if genre
    )
)
selected_genres = st.multiselect(
    "Genres to match",
    options=all_genres,
    default=[genre for genre in default_genres if genre in all_genres],
)

all_languages = sorted(movies["language"].unique().tolist())
favourite_languages = sorted(favourite_rows["language"].unique().tolist())
selected_languages = st.multiselect(
    "Preferred languages",
    options=all_languages,
    default=favourite_languages,
    help="Languages from your favourites are selected automatically; you can change them.",
)

exclude_watched = st.checkbox("Exclude movies I've already watched", value=False)
watched_titles = []
if exclude_watched:
    watched_titles = st.multiselect("Already-watched movies", options=titles)

if not favourite_titles:
    st.warning("Choose at least one favourite movie so recommendations can be connected to your taste.")
    st.stop()

if not selected_genres:
    st.warning("Choose at least one genre to build a useful shortlist.")
    st.stop()

if not selected_languages:
    st.warning("Choose at least one preferred language.")
    st.stop()

favourite_ids = set(favourite_rows["movie_id"])
watched_ids = set(movies.loc[movies["title"].isin(watched_titles), "movie_id"])
shortlist = movies[
    movies["genres_list"].apply(lambda genres: bool(set(genres).intersection(selected_genres)))
    & movies["language"].isin(selected_languages)
    & ~movies["movie_id"].isin(favourite_ids | watched_ids)
].copy()

if shortlist.empty:
    st.warning("No movies match both your selected genres and languages. Try broadening either preference.")
    st.stop()

shortlist["overlap_count"] = shortlist["genres_list"].apply(
    lambda genres: len(set(genres).intersection(selected_genres))
)
shortlist = shortlist.sort_values(
    ["overlap_count", "rating", "year"],
    ascending=[False, False, False],
    na_position="last",
).head(40)

st.caption(f"{len(shortlist)} matching movies ready for AI ranking.")

if st.button("✨ Get my top 5 recommendations", type="primary"):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        st.error("Set GROQ_API_KEY in your .env file before requesting recommendations.")
        st.stop()

    favourite_details = favourite_rows[["title", "language", "genres"]].to_dict("records")
    candidate_details = shortlist[
        ["movie_id", "title", "language", "genres", "year", "rating", "plot"]
    ].fillna("").to_dict("records")
    prompt = f"""
Recommend up to 5 distinct movies from the candidate list. Rank them for this viewer using their favourites,
selected genres, preferred languages, and mood. Return only valid JSON with this shape:
{{"recommendations":[{{"movie_id":"candidate id","reason":"One concise recommendation reason.","why_you_may_like_it":"One sentence connecting this pick to a named favourite and shared taste."}}]}}
Use only candidate movie_id values. Never invent facts or titles. Each reason must be one line.

Mood: {mood}
Mood genre mapping: {json.dumps(MOOD_GENRES, ensure_ascii=False)}
Selected genres: {json.dumps(selected_genres, ensure_ascii=False)}
Preferred languages: {json.dumps(selected_languages, ensure_ascii=False)}
Viewer favourites: {json.dumps(favourite_details, ensure_ascii=False)}
Candidates: {json.dumps(candidate_details, ensure_ascii=False)}
""".strip()

    client = Groq(api_key=api_key)
    try:
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", DEFAULT_MODEL),
            messages=[
                {"role": "system", "content": "You are a careful movie recommendation assistant. Follow the requested JSON schema."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
    except APIError as error:
        st.error(f"Groq could not generate recommendations: {error}")
        st.stop()

    response_text = completion.choices[0].message.content
    if not response_text:
        st.error("Groq returned an empty recommendation response. Please try again.")
        st.stop()

    try:
        response_data = json.loads(response_text)
    except json.JSONDecodeError as error:
        st.error(f"Groq returned invalid JSON: {error}")
        st.stop()

    if not isinstance(response_data, dict):
        st.error("Groq returned an unexpected response. Please try again.")
        st.stop()

    recommendations = response_data.get("recommendations")
    if not isinstance(recommendations, list):
        st.error("Groq's response did not contain a recommendations list.")
        st.stop()

    candidates_by_id = shortlist.set_index("movie_id").to_dict("index")
    valid_recommendations = []
    seen_ids = set()
    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            continue
        movie_id = str(recommendation.get("movie_id", ""))
        if movie_id not in candidates_by_id or movie_id in seen_ids:
            continue
        reason = recommendation.get("reason")
        why_you_may_like_it = recommendation.get("why_you_may_like_it")
        if not isinstance(reason, str) or not isinstance(why_you_may_like_it, str):
            continue
        reason = " ".join(reason.split())
        why_you_may_like_it = " ".join(why_you_may_like_it.split())
        if not reason or not why_you_may_like_it:
            continue
        valid_recommendations.append(
            (
                candidates_by_id[movie_id],
                {"reason": reason, "why_you_may_like_it": why_you_may_like_it},
            )
        )
        seen_ids.add(movie_id)
        if len(valid_recommendations) == 5:
            break

    if not valid_recommendations:
        st.error("Groq did not return any usable recommendations from the matching shortlist. Please try again.")
        st.stop()

    st.subheader("Your top movie picks")
    cards = st.columns(min(2, len(valid_recommendations)))
    for index, (movie, recommendation) in enumerate(valid_recommendations):
        with cards[index % len(cards)]:
            year = str(int(movie["year"])) if pd.notna(movie["year"]) else "Year unknown"
            rating = f"{movie['rating']:.1f}/10" if pd.notna(movie["rating"]) else "Not rated"
            title = html.escape(str(movie["title"]))
            reason = html.escape(recommendation["reason"])
            why_you_may_like_it = html.escape(recommendation["why_you_may_like_it"])
            st.markdown(
                f"""
                <div style="border:1px solid #394150;border-radius:14px;padding:18px;margin:0 0 16px;
                            background:linear-gradient(145deg,#202735,#121722);min-height:180px">
                    <div style="font-size:12px;letter-spacing:2px;color:#aab4c5">🎞️ MOVIE PICK</div>
                    <h3 style="margin:10px 0 4px">{title}</h3>
                    <div style="color:#c3ccda">{year} &nbsp;·&nbsp; ⭐ {rating}</div>
                    <p style="margin:14px 0 4px"><b>Why this pick:</b> {reason}</p>
                    <p style="margin:8px 0 0"><b>Why you may like it:</b> {why_you_may_like_it}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
