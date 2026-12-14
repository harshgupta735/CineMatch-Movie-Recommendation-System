from pathlib import Path

import pandas as pd
import streamlit as st
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {background: #101014; color: #f7f7f7;}
    .block-container {padding-top: 1.5rem;}
    h1, h2, h3 {color: #f8f8f8;}
    div.stButton > button {
        background: #e50914;
        color: white;
        border: 0;
        border-radius: 8px;
        font-weight: 700;
    }
    .movie-item {
        padding: 12px 16px;
        margin: 8px 0;
        background: #1d1d24;
        border-left: 4px solid #e50914;
        border-radius: 8px;
    }
    .movie-title {font-size: 1.05rem; font-weight: 700; color: #ffffff;}
    .movie-meta {color: #b8b8c0; font-size: 0.88rem;}
    .score {color: #55df98; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    df = pd.read_pickle(ROOT / "data" / "movies.pkl")
    matrix = load_npz(ROOT / "models" / "tfidf_matrix.npz")

    if len(df) != matrix.shape[0]:
        raise ValueError(
            "Movie metadata and TF-IDF matrix rows do not match. "
            "Please re-export both files from Kaggle."
        )

    return df.reset_index(drop=True), matrix


def recommendations(df, matrix, movie_idx, n=5):
    scores = linear_kernel(matrix[movie_idx], matrix).ravel()
    order = scores.argsort()[::-1]

    selected_id = df.iloc[movie_idx]["id"]
    order = [
        i for i in order
        if i != movie_idx and df.iloc[i]["id"] != selected_id
    ][:n]

    return [(df.iloc[i], float(scores[i])) for i in order]


st.title("🎬 CineMatch")
st.caption("Discover your next favorite movie · Content-based AI recommendations")

try:
    df, matrix = load_model()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Model files missing or invalid: {exc}")
    st.info(
        "Add movies.pkl to the data folder and tfidf_matrix.npz "
        "to the models folder. See the README for instructions."
    )
    st.stop()

names = df["title"].fillna("").astype(str)
query = st.text_input(
    "Search for a movie",
    placeholder="Start typing: Iron Man, Avatar, Interstellar…",
)

if query.strip():
    matched = df[names.str.contains(query.strip(), case=False, regex=False, na=False)]
else:
    matched = df.head(50)

if matched.empty:
    st.warning("No matching titles found. Try another search.")
    st.stop()

choices = matched.head(30)
selection = st.selectbox(
    "Choose a movie",
    choices.index.tolist(),
    format_func=lambda idx: (
        f"{df.loc[idx, 'title']} "
        f"({int(df.loc[idx, 'release_year']) if pd.notna(df.loc[idx, 'release_year']) else 'Unknown'})"
    ),
)

if st.button("✨ Get Recommendations", use_container_width=True):
    st.session_state["chosen_movie"] = int(selection)

if "chosen_movie" in st.session_state:
    chosen = st.session_state["chosen_movie"]
    chosen_title = df.iloc[chosen]["title"]
    st.subheader(f"Because you liked {chosen_title}")

    results = recommendations(df, matrix, chosen, n=5)

    if not results:
        st.info("No similar movies were found.")
    else:
        st.markdown("### 🎥 Movies you may enjoy")

        for movie, score in results:
            year = (
                str(int(movie["release_year"]))
                if pd.notna(movie.get("release_year"))
                else "Unknown"
            )
            genres = movie.get("genre_names", "Unknown")
            if pd.isna(genres):
                genres = "Unknown"

            st.markdown(
                f"""
                <div class="movie-item">
                    <div class="movie-title">• {movie['title']}</div>
                    <div class="movie-meta">{year} · {genres}</div>
                    <div class="score">{score * 100:.1f}% text similarity</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            overview = movie.get("overview", "")
            if isinstance(overview, str) and overview.strip():
                with st.expander(f"Synopsis: {movie['title']}"):
                    st.write(overview)

st.divider()
st.caption(
    "Recommendations are generated locally using TF-IDF and cosine similarity. "
    "Similarity is a text-feature score, not a predicted user rating. "
    "No external movie API key is required."
)
