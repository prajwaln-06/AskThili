"""Educational Content Expander: a next-word predictor built from scratch."""
import re
from pathlib import Path

DEFAULT_CORPUS = Path(__file__).resolve().parent.parent / "corpus" / "science.txt"


# --- Milestone 1: gather and preprocess the corpus ---
def tokenize(text: str) -> list[str]:
    """Lowercase the text and keep only words and numbers."""
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower())


def preprocess(text: str) -> list[list[str]]:
    """Turn raw text into a list of sentences, each a list of words."""
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    pieces = re.split(r"[.!?]+", " ".join(lines))
    return [words for words in (tokenize(piece) for piece in pieces) if words]


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> list[list[str]]:
    return preprocess(Path(path).read_text(encoding="utf-8"))
