"""One or more tests for each milestone."""
from app import core


# Milestone 1
def test_preprocess_splits_sentences_and_cleans_words():
    text = "# a heading\nPlants need WATER. The sun, a star!"
    assert core.preprocess(text) == [["plants", "need", "water"], ["the", "sun", "a", "star"]]


def test_corpus_loads():
    assert len(core.load_corpus()) >= 50
