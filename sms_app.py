import streamlit as st
import joblib
import re
import string

model = joblib.load("sms_spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

st.title("Intelligent SMS Spam Detection System")
st.write("Enter an SMS message below to check whether it is legitimate (Ham) or Spam.")

user_sms = st.text_area("SMS Message", placeholder="Type or paste an SMS message here...")

if st.button("Analyze Message"):
    if user_sms.strip() == "":
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(user_sms)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("SPAM DETECTED: This message looks like spam or a scam.")
        else:
            st.success("LEGITIMATE (HAM): This appears to be a safe message.")
