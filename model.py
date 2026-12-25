import joblib
import torch
from torch import nn

from text import PADDING, ROOT, TOPICS, Vocabulary

MODEL_PATH = ROOT / "models" / "lstm.pt"
BASELINE_PATH = ROOT / "models" / "word_counts.joblib"
RESULTS_PATH = ROOT / "docs" / "results.json"
LAYERS = {"RNN": nn.RNN, "LSTM": nn.LSTM}


class NewsClassifier(nn.Module):
    """Reads an article word by word and names its topic."""

    def __init__(self, vocabulary_size, kind="LSTM", embedding=64, hidden=64, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding, padding_idx=PADDING)
        self.reader = LAYERS[kind](embedding, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, len(TOPICS))

    def forward(self, articles):
        states, _ = self.reader(self.dropout(self.embedding(articles)))
        return self.output(self.dropout(states[:, -1]))


def save(model, vocabulary):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save({"weights": model.state_dict(), "words": vocabulary.known}, MODEL_PATH)


def load():
    saved = torch.load(MODEL_PATH, weights_only=True)
    vocabulary = Vocabulary(saved["words"])
    model = NewsClassifier(len(vocabulary))
    model.load_state_dict(saved["weights"])
    return model.eval(), vocabulary


@torch.no_grad()
def classify(model, vocabulary, text):
    """Return the probability of each topic."""
    scores = model(torch.tensor([vocabulary.encode(text)])).softmax(dim=1)[0]
    return dict(zip(TOPICS, scores.tolist()))


def load_classifiers():
    """Return the two saved models as functions that turn an article into topic probabilities."""
    baseline = joblib.load(BASELINE_PATH)
    lstm, vocabulary = load()
    return {
        "Word counts": lambda text: dict(zip(baseline.classes_, baseline.predict_proba([text])[0].tolist())),
        "LSTM": lambda text: classify(lstm, vocabulary, text),
    }
