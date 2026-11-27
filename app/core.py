"""Educational Content Expander: a next-word predictor built from scratch."""
import re
from collections import Counter, defaultdict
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


# --- Milestone 2: n-gram model with add-k smoothing ---
START, END = "<s>", "</s>"


class NGramModel:
    """Counts which word follows each context. n=4 means: look at the last 3 words."""

    def __init__(self, n: int = 4, k: float = 0.1):
        if n < 2:
            raise ValueError("n must be at least 2")
        if k <= 0:
            raise ValueError("k must be greater than 0")
        self.n = n
        self.k = k
        self.counts: defaultdict[tuple, Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def train(self, sentences: list[list[str]]) -> "NGramModel":
        for sentence in sentences:
            words = [START] * (self.n - 1) + sentence + [END]
            for i in range(self.n - 1, len(words)):
                self.vocab.add(words[i])
                # Count every context length so that we can back off later.
                for size in range(self.n):
                    self.counts[tuple(words[i - size:i])][words[i]] += 1
        return self

    def probability(self, word: str, context: tuple = ()) -> float:
        """Add-k: (count(context, word) + k) / (count(context) + k * vocabulary size)."""
        context = tuple(context)[-(self.n - 1):]
        followers = self.counts.get(context, Counter())
        return (followers[word] + self.k) / (sum(followers.values()) + self.k * len(self.vocab))
