"""Central place for paths and constants."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models" / "recommend_pipeline.pkl"
DATA_FILE = BASE_DIR / "data" / "reviews.csv"
IMAGES_DIR = BASE_DIR / "images"
CSS_FILE = BASE_DIR / "assets" / "style.css"
NLTK_DIR = BASE_DIR / "nltk_data"

MAX_BATCH_ROWS = 3000  # keeps batch scoring fast on free hosting

# Palette: F7EBEC  DDBDD5  AC9FBB  59656F  (+ two deeper shades for charts / alerts)
GOOD = "#8F7FAE"     # deeper AC9FBB
BAD = "#C0728F"      # deeper DDBDD5
NEUTRAL = "#59656F"
