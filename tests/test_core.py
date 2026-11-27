"""One or more tests for each milestone."""
import random

import pytest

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


# Milestone 3
@pytest.fixture
def science_model():
    return core.NGramModel().train(core.load_corpus())


def test_expand_makes_a_longer_sentence(science_model):
    result = core.expand(science_model, "- The water cycle", rng=random.Random(1))
    assert result.startswith("The water cycle ")
    assert result.endswith((".", "..."))


def test_same_seed_gives_same_result(science_model):
    first = core.expand(science_model, "plants need", rng=random.Random(7))
    assert first == core.expand(science_model, "plants need", rng=random.Random(7))


@pytest.mark.parametrize("bad", ["", "---", "quantum blockchain"])
def test_bad_input_gives_a_clear_error(science_model, bad):
    with pytest.raises(ValueError):
        core.expand(science_model, bad)


def test_word_limit_is_respected(science_model):
    result = core.expand(science_model, "plants", max_words=2, rng=random.Random(1))
    assert len(result.rstrip(".").split()) <= 3


# Milestone 4
def test_cli_prints_and_saves_an_expansion(capsys, tmp_path):
    from app.cli import main
    target = tmp_path / "lesson.txt"
    main(["expand", "plants need", "--seed", "1", "--save", str(target)])
    assert "1. Plants need " in capsys.readouterr().out
    assert target.read_text(encoding="utf-8").startswith("1. Plants need ")


def test_cli_explains_unknown_words(capsys):
    from app.cli import main
    with pytest.raises(SystemExit):
        main(["expand", "blockchain"])
    assert "I don't know the word" in capsys.readouterr().err
