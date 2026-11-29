"""Text cleaning + NLTK helpers. clean_text() must match the training code."""
import re
import zipfile
from pathlib import Path

import nltk
import streamlit as st
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from src.config import NLTK_DIR

# Use a private directory owned by the Streamlit process.
PRIVATE_NLTK_DIR = Path.home() / ".cache" / "reviewradar_nltk_data"
PRIVATE_NLTK_DIR.mkdir(parents=True, exist_ok=True)
PRIVATE_NLTK_DIR.chmod(0o700)

# NLTK must only search this private directory.
nltk.data.path = [str(PRIVATE_NLTK_DIR)]

NLTK_DATA = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


def _installed(path):
    try:
        nltk.data.find(path)
        return True
    except LookupError:
        return False


def get_missing_data():
    """Copy bundled NLTK datasets into a private directory."""

    missing = []

    for name, path in NLTK_DATA.items():
        archive = NLTK_DIR / (path + ".zip")
        resource = PRIVATE_NLTK_DIR / path
        destination = resource.parent

        try:
            if not resource.is_dir():
                if not archive.is_file():
                    missing.append(name)
                    continue

                destination.mkdir(parents=True, exist_ok=True)

                with zipfile.ZipFile(archive, "r") as zf:
                    zf.extractall(destination)

            if not _installed(path):
                missing.append(name)

        except (OSError, zipfile.BadZipFile) as error:
            print(f"NLTK error for {name}: {error}")
            missing.append(name)

    return missing



@st.cache_resource
def get_cleaners():
    from nltk.corpus import stopwords

    words = set(stopwords.words("english")) - {"not", "no", "nor"}  # keep negations
    return words, WordNetLemmatizer()


def expand_not(text):
    text = text.replace("’", "'")
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    return re.sub(r"n't\b", " not", text)


def clean_text(text):
    stop_words, lemmatizer = get_cleaners()
    text = expand_not(str(text).lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in word_tokenize(text) if w not in stop_words]
    return " ".join(lemmatizer.lemmatize(w) for w in words)


def get_phrases(text):
    """Find 'adjective + noun' pairs, like 'soft fabric'."""
    tagged = nltk.pos_tag(nltk.word_tokenize(text.lower()))
    return [a[0] + " " + b[0] for a, b in zip(tagged, tagged[1:])
            if a[1] == "JJ" and b[1] in ("NN", "NNS")]


def count_caps(text):
    return len(re.findall(r"\b[A-Z]{3,}\b(?!['’]\w)", text))
