"""One or more tests for each milestone."""
from app import core


# Milestone 1
def test_preprocess_splits_sentences_and_cleans_words():
    text = "# a heading\nPlants need WATER. The sun, a star!"
    assert core.preprocess(text) == [["plants", "need", "water"], ["the", "sun", "a", "star"]]


def test_corpus_loads():
    assert len(core.load_corpus()) >= 50


# Milestone 2
def tiny_model():
    return core.NGramModel(n=2, k=1).train([["a", "b"], ["a", "c"]])


def test_add_k_matches_a_hand_calculation():
    # "b" follows "a" once, "a" appears as context twice, vocabulary is a, b, c, </s>.
    assert tiny_model().probability("b", ("a",)) == (1 + 1) / (2 + 1 * 4)


def test_unseen_words_are_not_zero_and_probabilities_add_to_one():
    model = tiny_model()
    assert model.probability("a", ("a",)) > 0
    assert abs(sum(model.probability(w, ("a",)) for w in model.vocab) - 1) < 1e-9
