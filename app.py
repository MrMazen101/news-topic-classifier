import json

import pandas as pd
import streamlit as st

from model import RESULTS_PATH, load_classifiers
from text import words

EXAMPLES = {
    "Technology": "The company unveiled a new phone with a faster processor and a camera that uses software to sharpen "
                  "pictures. Users will be able to download games and music over the mobile network, and developers can "
                  "write their own programs for the device.",
    "Sport": "The striker scored twice in the second half as the home side came from behind to win the cup final. The "
             "coach praised his players after the match and said the team would now focus on the league title.",
    "Business": "Shares fell sharply after the bank reported a drop in quarterly profit. Analysts said rising interest "
                "rates and higher oil prices had hurt economic growth, and the firm warned that sales could slow.",
}

st.set_page_config(page_title="News Topic Classifier", page_icon="📰")
st.title("📰 News Topic Classifier")
st.write("Paste an English news article to find out what it is about.")

classifiers = st.cache_resource(load_classifiers)()
accuracy = json.loads(RESULTS_PATH.read_text())
choice = st.radio("Model", list(classifiers), horizontal=True,
                  format_func=lambda name: f"{name} ({accuracy[name]:.0%} accurate)")
example = st.selectbox("Start from an example", EXAMPLES)
article = st.text_area("Article", EXAMPLES[example], height=180)

if len(words(article)) < 5:
    st.info("Write at least five words.")
else:
    scores = classifiers[choice](article)
    topic = max(scores, key=scores.get)
    cells = st.columns(2)
    cells[0].metric("Topic", topic.capitalize())
    cells[1].metric("Confidence", f"{scores[topic]:.0%}")
    chart = pd.DataFrame({"Topic": [name.capitalize() for name in scores], "Confidence": scores.values()})
    st.bar_chart(chart, x="Topic", y="Confidence", color="#2563eb", horizontal=True)
