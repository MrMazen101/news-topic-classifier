"""Compare an RNN, an LSTM and a simple baseline: python train.py"""
import copy
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from torch import nn

from model import BASELINE_PATH, LAYERS, RESULTS_PATH, NewsClassifier, save
from text import Vocabulary, load_articles, split

EPOCHS = 60


@torch.no_grad()
def accuracy(model, articles, topics):
    model.eval()
    return (model(articles).argmax(dim=1) == topics).float().mean().item()


def train(kind, vocabulary, training, validation):
    """Train a network and keep the version that did best on the validation articles."""
    torch.manual_seed(0)
    model = NewsClassifier(len(vocabulary), kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_function = nn.CrossEntropyLoss()
    articles, topics = training
    history, best, best_weights = [], 0.0, None
    for _ in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(articles)).split(32):
            optimizer.zero_grad()
            loss_function(model(articles[batch]), topics[batch]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        history.append({"training": accuracy(model, *training), "validation": accuracy(model, *validation)})
        if history[-1]["validation"] > best:
            best, best_weights = history[-1]["validation"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return model, history


def plot(histories, path):
    figure, axes = plt.subplots(1, len(histories), figsize=(10, 3.8), sharey=True)
    for axis, (kind, history) in zip(axes, histories.items()):
        epochs = range(1, len(history) + 1)
        axis.plot(epochs, [row["training"] for row in history], color="#94a3b8", label="Training articles")
        axis.plot(epochs, [row["validation"] for row in history], color="#2563eb", label="New articles")
        axis.set(title=kind, xlabel="Epoch", ylim=(0, 1.02))
        axis.grid(alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def main():
    training, validation, test = split(load_articles())
    print(f"Articles: {len(training)} training, {len(validation)} validation, {len(test)} test", flush=True)
    vocabulary = Vocabulary.from_texts(training["text"])
    tensors = [vocabulary.tensors(part) for part in (training, validation, test)]

    results, histories = {}, {}
    for kind in LAYERS:
        model, histories[kind] = train(kind, vocabulary, *tensors[:2])
        results[kind] = accuracy(model, *tensors[2])
        print(f"{kind}: {results[kind]:.1%} on the test articles", flush=True)
        if kind == "LSTM":
            save(model, vocabulary)

    baseline = make_pipeline(TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=1000))
    baseline.fit(training["text"], training["category"])
    results["Word counts"] = baseline.score(test["text"], test["category"])
    print(f"Word counts: {results['Word counts']:.1%}")
    joblib.dump(baseline, BASELINE_PATH, compress=3)

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({name: round(value, 4) for name, value in results.items()}, indent=2) + "\n")
    plot(histories, RESULTS_PATH.with_name("learning_curves.png"))


if __name__ == "__main__":
    main()
