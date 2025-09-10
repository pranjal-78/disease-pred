# disease_app.py

import streamlit as st
import pandas as pd
import spacy
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="AI Disease Chatbot",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 AI-driven Disease Prediction Chatbot")
st.markdown("""
Welcome! Enter your symptoms or select them from the checklist.
The system predicts possible diseases including **COVID-19**, **Malaria**, **Dengue**, **Flu**, and **Common Cold**.
⚠️ This is for awareness only, not a medical diagnosis.
""")

# ----------------------------
# Load Dataset
# ----------------------------
@st.cache_data
def load_data():
    # Just file name (file must be in same folder as this script)
    df = pd.read_csv("balanced_disease_dataset.csv")
    return df

df = load_data()
X = df.drop("Disease", axis=1)
y = df["Disease"]
symptoms_list = list(X.columns)

# ----------------------------
# Train Model
# ----------------------------
@st.cache_data
def train_model():
    model = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced",
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2
    )
    model.fit(X, y)
    return model

model = train_model()

# ----------------------------
# Load spaCy Model
# ----------------------------
@st.cache_resource
def load_spacy_model():
    return spacy.load("en_core_web_sm")

nlp = load_spacy_model()

# ----------------------------
# Symptom Extraction Function
# ----------------------------
def extract_symptoms(text: str):
    text_l = text.lower()
    found = {s: 0 for s in symptoms_list}

    # direct match
    for s in symptoms_list:
        if s.replace("_", " ") in text_l:
            found[s] = 1

    # expanded keywords
    synonyms = {
        "fever": ["temperature", "hot body"],
        "dry_cough": ["coughing", "persistent cough"],
        "fatigue": ["tired", "exhausted"],
        "loss_of_taste": ["taste loss", "can't taste food"],
        "loss_of_smell": ["smell loss", "can't smell anything"],
        "shortness_of_breath": ["breathless", "difficulty breathing"],
        "sore_throat": ["throat pain", "throat hurts"],
        "headache": ["head pain", "migraine"],
        "muscle_pain": ["myalgia", "body ache"],
        "joint_pain": ["arthralgia"],
        "chills": ["shivering"],
        "sweating": ["perspiration"],
        "rash": ["skin spots", "skin rash"],
        "diarrhea": ["loose stool", "nausea"],
        "runny_nose": ["nasal congestion", "stuffy nose"]
    }

    for s, words in synonyms.items():
        for w in words:
            if w in text_l:
                found[s] = 1
    return found

# ----------------------------
# Prediction Function
# ----------------------------
def predict_disease(input_features):
    features = [list(input_features.values())]
    probs = model.predict_proba(features)[0]
    classes = model.classes_

    # Top 3 predictions
    top_indices = np.argsort(probs)[::-1][:3]
    top_diseases = [(classes[i], probs[i]) for i in top_indices]
    return top_diseases

# ----------------------------
# Sidebar: Symptom Checklist
# ----------------------------
st.sidebar.header("Select Symptoms (Optional)")
selected_symptoms_sidebar = st.sidebar.multiselect(
    "Pick symptoms from the list:",
    options=[s.replace("_", " ").title() for s in symptoms_list]
)

# Map sidebar selections to binary input
sidebar_input = {s: 0 for s in symptoms_list}
for s in selected_symptoms_sidebar:
    key = s.lower().replace(" ", "_")
    if key in sidebar_input:
        sidebar_input[key] = 1

# ----------------------------
# Main Input
# ----------------------------
st.subheader("Enter Symptoms")
user_text_input = st.text_input(
    "Describe your symptoms here (e.g., 'I have fever, dry cough, and lost my sense of smell'):"
)

# Combine sidebar + text input
combined_input = sidebar_input.copy()
if user_text_input:
    text_features = extract_symptoms(user_text_input)
    for k in combined_input.keys():
        combined_input[k] = max(combined_input[k], text_features[k])

# Predict button
if st.button("🔬 Predict Disease"):
    if sum(combined_input.values()) == 0:
        st.warning("⚠️ Please provide at least one symptom via checklist or text input.")
    else:
        top_predictions = predict_disease(combined_input)

        st.subheader("🎯 Top Predictions")
        for i, (disease, prob) in enumerate(top_predictions, start=1):
            if prob > 0.7:
                confidence = "🔴 High"
            elif prob > 0.4:
                confidence = "🟡 Medium"
            else:
                confidence = "🟢 Low"

            st.markdown(
                f"**{i}. {disease}** — Probability: {prob:.2%} — Confidence: {confidence}"
            )
            st.progress(prob)

# ----------------------------
# Detected Symptoms
# ----------------------------
st.subheader("🧾 Detected Symptoms")
detected = [s.replace("_", " ").title() for s, val in combined_input.items() if val == 1]
if detected:
    st.write(detected)
else:
    st.write("No symptoms detected yet.")

# ----------------------------
# Dataset Insights
# ----------------------------
with st.expander("🔍 Dataset Insights"):
    st.write(f"- Total Records: {len(df)}")
    st.write(f"- Number of Diseases: {len(df['Disease'].unique())}")
    st.write(f"- Number of Symptoms: {len(symptoms_list)}")
    st.write("*Sample Diseases Distribution:*")
    st.bar_chart(df['Disease'].value_counts())

