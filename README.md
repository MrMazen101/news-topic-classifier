# News Topic Classifier

![tests](https://github.com/MrMazen101/news-topic-classifier/actions/workflows/tests.yml/badge.svg)

Reads an English news article and says whether it is about business, entertainment, politics, sport or technology.

![Switching to the LSTM and classifying three articles](docs/demo.gif)

## Results

Tested on 426 BBC articles the models did not train on:

| Model | Accuracy |
|---|---|
| Simple recurrent network (RNN) | 55.4% |
| LSTM | 93.9% |
| **Word counts and logistic regression** | **97.2%** |

Two things to take from this:

- **The LSTM remembers, the RNN forgets.** Both read the article one word at a time. The RNN learns some of its
  training articles but struggles to carry their topic to new ones.
- **The simplest model still wins.** With only 1,487 training articles, counting words beats both networks and trains
  in seconds.

![Accuracy during training](docs/learning_curves.png)

The dashboard uses the word count model by default, and you can switch to the LSTM to compare them.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py     # dashboard, uses the saved models
python train.py          # train and compare the models again
```

## How it works

1. Remove repeated articles. The dataset has 99 of them, and a copy in both training and test data would inflate the
   scores.
2. Give a number to each of the 5,000 most common words and keep the first 200 words of each article.
3. Turn each word into 64 learned values, feed them to the network in order, and predict the topic from what it
   remembers at the end.

## Tests

```bash
pip install pytest
pytest
```

## Data

2,225 [BBC News articles](http://mlg.ucd.ie/datasets/bbc.html) from 2004 and 2005, collected by D. Greene and
P. Cunningham (2006) for research.
