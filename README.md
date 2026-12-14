# CineMatch — Movie Recommendation System

A Netflix-inspired movie discovery app built with Streamlit and a content-based recommendation model using TF-IDF and cosine similarity.

## How it works

1. Search for a movie in the app.
2. Select a title from the results.
3. CineMatch compares the selected movie's TF-IDF feature vector with the other movies.
4. It displays five similar movie titles as a simple bullet-style list, along with release year, genres, similarity score, and an optional synopsis.

**No API key is needed.** Movie recommendations are calculated locally from the dataset and model files. The app does not fetch posters or call TMDB.

## Required project structure

Place the exported files in these folders:

```text
CineMatch/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── movies.pkl
└── models/
    └── tfidf_matrix.npz
```

The `movies.pkl` file must contain these columns:

- `id`
- `title`
- `release_year`
- `genre_names`
- `overview`

The row order in `movies.pkl` must match the row order in `tfidf_matrix.npz`.

## Export the model from Kaggle

Run this after creating `df` and `tfidf_matrix`, and after adding the `release_year` and `genre_names` columns. Ideally, generate the TF-IDF matrix from the final dataframe so the rows stay aligned.

```python
from scipy.sparse import save_npz
import os

assert len(df) == tfidf_matrix.shape[0]
assert {'id', 'title', 'release_year', 'genre_names', 'overview'}.issubset(df.columns)

os.makedirs('/kaggle/working/data', exist_ok=True)
os.makedirs('/kaggle/working/models', exist_ok=True)

df.reset_index(drop=True).to_pickle('/kaggle/working/data/movies.pkl')
save_npz('/kaggle/working/models/tfidf_matrix.npz', tfidf_matrix)

print("Export complete")
```

Download both files from Kaggle's `/kaggle/working/` output and put them in this project's `data/` and `models/` folders.

## Run locally

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Similarity score

The displayed score is cosine similarity multiplied by 100. It measures how similar the movie text features are; it is **not** a probability that you will like the movie or a predicted user rating.

## Future improvements

- Add filters for genre and release year.
- Let users choose how many recommendations to display.
- Add a watchlist saved locally in a CSV or SQLite database.
- Add an optional poster dataset with locally stored image files if you want posters without using an external API.
