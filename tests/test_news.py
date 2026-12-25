import sys
from pathlib import Path

import pytest
import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import LAYERS, NewsClassifier, load, load_classifiers  # noqa: E402
from text import LENGTH, PADDING, TOPICS, UNKNOWN, Vocabulary, load_articles, split  # noqa: E402


def test_encoding_pads_short_text_and_cuts_long_text():
    vocabulary = Vocabulary.from_texts(["the match the team"])
    encoded = vocabulary.encode("the unseen team")
    assert encoded[:-3] == [PADDING] * (LENGTH - 3)
    assert encoded[-3:] == [vocabulary.numbers["the"], UNKNOWN, vocabulary.numbers["team"]]
    assert len(vocabulary.encode("the " * 500)) == LENGTH


def test_no_article_is_in_two_splits():
    parts = [set(part["text"]) for part in split(load_articles())]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


@pytest.mark.parametrize("kind", LAYERS)
def test_output_has_one_score_per_topic(kind):
    assert NewsClassifier(50, kind)(torch.randint(0, 50, (3, LENGTH))).shape == (3, len(TOPICS))


def test_saved_model_is_accurate_on_test_articles():
    model, vocabulary = load()
    articles, topics = vocabulary.tensors(split(load_articles())[2])
    with torch.no_grad():
        assert (model(articles).argmax(dim=1) == topics).float().mean() > 0.85


def test_word_counts_are_very_accurate_on_test_articles():
    classify = load_classifiers()["Word counts"]
    test = split(load_articles())[2]
    predicted = [max(scores, key=scores.get) for scores in map(classify, test["text"])]
    assert (test["category"] == predicted).mean() > 0.95


def test_dashboard_names_the_topic():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for example, topic in {"Technology": "Tech", "Sport": "Sport", "Business": "Business"}.items():
        app.selectbox[0].set_value(example).run()
        assert not app.exception
        assert app.metric[0].value == topic
    app.radio[0].set_value("LSTM").run()
    assert not app.exception
