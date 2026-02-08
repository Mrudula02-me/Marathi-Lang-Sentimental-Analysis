import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load('sentiment_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# UI
st.title("Marathi Tweet Sentiment Classifier 🇮🇳")
user_input = st.text_area("Enter a Marathi sentence:")

if st.button("Predict"):
    clean_text = user_input  # You can apply same cleaning steps here
    X_input = vectorizer.transform([clean_text])
    pred = model.predict(X_input)[0]

    label_map = {1: "Positive 😊", 0: "Neutral 😐", -1: "Negative 😠"}
    st.write("Predicted Sentiment:", label_map[pred])