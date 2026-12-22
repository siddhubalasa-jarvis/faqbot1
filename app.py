import json
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎓 Raghu Engineering College FAQ Bot")

@st.cache_resource
def load():
    with open("faqs.json", encoding="utf-8") as f:
        faqs = json.load(f)
    questions, answers = [], []
    for item in faqs:
        for q in item["q"]:
            questions.append(q)
            answers.append(item["a"])
    # character n-grams tolerate small spelling mistakes
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return vec, vec.fit_transform(questions), answers

vec, matrix, answers = load()

def reply(text):
    scores = cosine_similarity(vec.transform([text]), matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.35:
        return "Sorry, I don't know that yet. Please contact the college office."
    return answers[best]

if "chat" not in st.session_state:
    st.session_state.chat = [("assistant", "Hi! Ask me about admissions, courses, fees or location.")]

if text := st.chat_input("Type your question"):
    st.session_state.chat += [("user", text), ("assistant", reply(text))]

for role, msg in st.session_state.chat:
    st.chat_message(role).write(msg)
