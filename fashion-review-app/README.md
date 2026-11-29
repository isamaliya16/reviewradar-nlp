# 🛍️ Fashion Review Predictor

A Streamlit app that reads a customer review and predicts whether the customer **would recommend the product**.
Model: TF-IDF (1–2 grams) + Logistic Regression, trained on 22,000+ women's clothing reviews (NLP practical exam, Set C).

## Features
| Page | What it does |
|---|---|
| 🔮 **Predict** | Type a review → animated verdict, probability bar, review stats, "why this prediction?" word chart, adjective+noun phrases (POS tagging), 3 |
| 📦 **Batch** | Paste reviews, upload a CSV, or use a dataset sample → scored table, flagged count, CSV download |
| 📊 **Insights** | Filter by department → live charts on ratings, recommendation rate and clothing types |
| 🧪 **Model Lab** | Model comparison, threshold table, ROC / confusion matrix and other notebook charts |

## Design
Colour palette: `#F7EBEC` `#DDBDD5` `#AC9FBB` `#59656F`. Top navigation bar, animated gradient background and hero, fade-in sections, hover cards and an animated result bar. All styling lives in `assets/style.css` and `.streamlit/config.toml`.

The sidebar **threshold slider** controls how strict the "not recommended" flag is (all pages update live).

## Project structure
```
fashion-review-app/
├── app.py                 # entry point: page config, sidebar, navigation
├── requirements.txt       # pinned, tested versions
├── .streamlit/config.toml # theme + server settings
├── .gitattributes         # keeps WordNet files byte-exact (no CRLF changes)
├── assets/style.css       # animations and styling
├── src/
│   ├── config.py          # all paths and constants
│   ├── nlp.py             # clean_text, POS phrases
│   ├── model.py           # load model, predict, explain
│   ├── data.py            # dataset loader
│   └── ui.py              # small HTML helpers (hero, result card, chips)
├── views/                 # one file per page
│   ├── predict.py  batch.py  insights.py  model_info.py
├── models/recommend_pipeline.pkl
├── data/reviews.csv
├── images/                # charts from the notebook
└── nltk_data/             # NLTK data as plain files (English only, NO zip files)
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push to GitHub. Two layouts work:
   - **App folder is the repo root** (simplest): `app.py` is at the top of the repo.
   - **App in a sub-folder** (e.g. `reviewradar-nlp/fashion-review-app/`): set *Main file path* to `fashion-review-app/app.py`
     and keep a copy of `.streamlit/config.toml` in the **repo root** — Streamlit only reads the theme from the folder it is started in.
2. Go to <https://share.streamlit.io> → **Create app** → pick the repo and branch.
3. Under **Advanced settings** choose **Python 3.12**, then **Deploy**.

## Important notes
- **Keep `scikit-learn==1.5.2`.** The saved model was trained with that version; newer versions cannot load it.
- `clean_text()` in `src/nlp.py` must stay identical to the training code, or predictions will drift.
- Batch scoring is capped at 3,000 reviews (`MAX_BATCH_ROWS` in `src/config.py`) to stay fast on free hosting.
- If the app shows `LookupError ... stopwords`, the `nltk_data` folder was not pushed to GitHub (often a `.gitignore` rule). Check with `git check-ignore -v fashion-review-app/nltk_data/corpora/stopwords/english` and `git ls-files | grep nltk_data`. The app also downloads missing NLTK data automatically as a fallback.
- NLTK data is committed as plain files (no `.zip`), so git and Streamlit scan everything normally. Do not let git convert line endings in `nltk_data/` (`.gitattributes` handles this).
- All paths are built from `BASE_DIR` in `src/config.py`, so the app works from any working directory.
