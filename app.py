import streamlit as st
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

# ================= LOAD EMBEDDING MODEL =================
model_embed = SentenceTransformer("all-MiniLM-L6-v2")

# ================= VECTOR MEMORY =================
class VectorMemory:
    def __init__(self):
        self.texts = []
        self.vectors = []

    def add(self, text):
        vec = model_embed.encode(text)
        self.texts.append(text)
        self.vectors.append(vec)

    def search(self, query, top_k=2):
        q_vec = model_embed.encode(query)
        sims = [
            np.dot(q_vec, v) / (np.linalg.norm(q_vec) * np.linalg.norm(v))
            for v in self.vectors
        ]
        top_idx = np.argsort(sims)[-top_k:][::-1]
        return [(self.texts[i], round(float(sims[i]), 2)) for i in top_idx]

# ================= INITIALIZE MEMORY =================
vector_memory = VectorMemory()
vector_memory.add("Studied maths at night and felt exhausted")
vector_memory.add("Morning revision was productive and calm")
vector_memory.add("Late-night study caused burnout before exam")

# ================= TRAIN DECISION MODEL =================
train_data = pd.DataFrame({
    "emotion_score": [-1, 1, -2],
    "confidence": [0.6, 0.9, 0.5],
    "success": [0, 1, 0]
})

X = train_data[["emotion_score", "confidence"]]
y = train_data["success"]

model = LogisticRegression()
model.fit(X, y)

# ================= CORE FUNCTIONS =================
def predict_decision(emotion, confidence):
    emotion_map = {"fresh": 1, "tired": -1, "stressed": -2}
    emotion_score = emotion_map.get(emotion, 0)

    X_new = pd.DataFrame(
        [[emotion_score, confidence]],
        columns=["emotion_score", "confidence"]
    )

    prob = model.predict_proba(X_new)[0][1]
    return round(float(prob), 2)

def explain_prediction(emotion, confidence):
    explanation = []
    if emotion in ["tired", "stressed"]:
        explanation.append("Low energy based on past behavior")
    if confidence < 0.7:
        explanation.append("Low confidence reduced success earlier")
    return explanation

# ================= STREAMLIT UI =================
st.set_page_config(page_title="SelfSim – Digital Twin", layout="centered")

st.title("🧠 SelfSim – Personal AI Digital Twin")
st.write("This system simulates *your* decisions using memory and behavior modeling.")

context = st.text_area("Describe your situation:")
emotion = st.selectbox("Current emotion:", ["fresh", "tired", "stressed"])
confidence = st.slider("Confidence level", 0.0, 1.0, 0.6)

if st.button("Ask My Digital Twin"):
    memories = vector_memory.search(context)
    prob = predict_decision(emotion, confidence)
    explanation = explain_prediction(emotion, confidence)

    st.subheader("🔁 Similar Past Experiences")
    for m in memories:
        st.write(f"- {m[0]} (similarity: {m[1]})")

    st.subheader("📊 Prediction")
    st.write(f"Probability of success: **{prob}**")

    st.subheader("🧠 Reasoning")
    for e in explanation:
        st.write(f"- {e}")

    st.subheader("🧭 Advice")
    if prob < 0.6:
        st.warning("Take a short break first, then decide.")
    else:
        st.success("Good time to proceed.")