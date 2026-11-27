"""Educational Content Expander: a next-word predictor built from scratch."""
import random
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


# --- Milestone 3: expand a short input ---
def repeats(words: list[str], next_word: str) -> bool:
    """True if adding next_word would repeat a 3-word phrase. This stops loops."""
    longer = words + [next_word]
    phrases = [tuple(longer[i:i + 3]) for i in range(len(longer) - 2)]
    return bool(phrases) and phrases[-1] in phrases[:-1]


def next_words(model: NGramModel, history: list[str], allow_end: bool = True) -> list[str]:
    """Words seen after the longest matching context. Backs off to a shorter context if needed.

    We only pick words that were really seen. Add-k gives every unseen word a small
    probability, and together those would often produce nonsense sentences.
    """
    for size in range(model.n - 1, 0, -1):
        context = tuple(history[-size:])
        words = [w for w in model.counts.get(context, {}) if allow_end or w != END]
        if words:
            # Most likely first; alphabetical order breaks ties, so a seed gives the same result.
            return sorted(words, key=lambda w: (-model.probability(w, context), w))
    return []


def expand(model: NGramModel, text: str, max_words: int = 20, top_k: int = 3,
           rng: random.Random | None = None) -> str:
    """Continue `text` one word at a time until the sentence ends or max_words is reached."""
    if max_words < 1 or top_k < 1:
        raise ValueError("max_words and top_k must be at least 1")
    rng = rng or random.Random()
    words = tokenize(text)
    if not words:
        raise ValueError("Please type at least one word.")
    if words[-1] not in model.vocab:
        raise ValueError(f"I don't know the word '{words[-1]}'. Try a phrase that uses words from the corpus.")

    history = [START] * (model.n - 1) + words
    added = 0
    finished = False
    while added < max_words:
        candidates = next_words(model, history, allow_end=added > 0)
        choices = [w for w in candidates if not repeats(history[model.n - 1:], w)][:top_k]
        if not choices:
            break
        # The context that produced these choices decides how likely each one is.
        context = next(
            tuple(history[-size:]) for size in range(model.n - 1, 0, -1)
            if choices[0] in model.counts.get(tuple(history[-size:]), {})
        )
        weights = [model.probability(w, context) for w in choices]
        word = rng.choices(choices, weights=weights)[0]
        if word == END:
            finished = True
            break
        history.append(word)
        added += 1

    if added == 0:
        raise ValueError("I can't continue that phrase. Try removing the last word.")
    # The word limit may land exactly on the natural end of a sentence.
    if not finished and added == max_words:
        finished = next_words(model, history)[:1] == [END]
    sentence = " ".join(history[model.n - 1:])
    return sentence[0].upper() + sentence[1:] + ("." if finished else "...")
