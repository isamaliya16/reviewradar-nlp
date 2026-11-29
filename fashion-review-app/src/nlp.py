"""Text cleaning + POS helpers. clean_text() must match the training code.

NLTK data is bundled (unzipped) in /nltk_data. If any of it is missing on the server
(e.g. not committed to git), it is downloaded once into a temp folder.
"""
import re
import tempfile
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.config import NLTK_DIR

FALLBACK_DIR = Path(tempfile.gettempdir()) / "nltk_data"
nltk.data.path[:0] = [str(NLTK_DIR), str(FALLBACK_DIR)]

NLTK_DATA = {  # package -> folder NLTK looks for
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


def ensure_data():
    for package, path in NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, download_dir=str(FALLBACK_DIR), quiet=True)
            try:
                nltk.data.find(path)
            except LookupError:
                raise RuntimeError(
                    f"NLTK '{package}' not found in {NLTK_DIR} (folder exists: {NLTK_DIR.exists()}) "
                    "and the download failed. Commit the nltk_data folder to git."
                ) from None


ensure_data()
STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}  # keep negations
LEMMATIZER = WordNetLemmatizer()
LEMMATIZER.lemmatize("test")  # load WordNet once, now, instead of on the first request


def expand_not(text):
    text = text.replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    return re.sub(r"n't\b", " not", text)


def clean_text(text):
    text = expand_not(str(text).lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in word_tokenize(text) if w not in STOP_WORDS]
    return " ".join(LEMMATIZER.lemmatize(w) for w in words)


def get_phrases(text):
    """Find 'adjective + noun' pairs, like 'soft fabric'."""
    tagged = nltk.pos_tag(nltk.word_tokenize(text.lower()))
    return [a[0] + " " + b[0] for a, b in zip(tagged, tagged[1:])
            if a[1] == "JJ" and b[1] in ("NN", "NNS")]


def count_caps(text):
    return len(re.findall(r"\b[A-Z]{3,}\b(?!['’]\w)", text))
