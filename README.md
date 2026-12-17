# Intelligent SMS Spam Detection System

A Natural Language Processing (NLP) and machine learning text classification system built for the **Tech4Youth Advanced ICT Skills Training Programme (ML/AI Engineering Track)** at **Roar Hub, University of Nigeria, Nsukka (UNN)**.

## Overview
This system preprocesses raw SMS messages, converts text into numerical TF-IDF representations, and classifies incoming messages as either legitimate (`Ham`) or unsolicited (`Spam`) through an interactive Streamlit interface.

## Dataset
- **Source:** UCI SMS Spam Collection Dataset (`sms_spam.csv`)
- **Size:** 5,572 labelled SMS messages (`ham` vs. `spam`).

## Methodology
1. **Text Cleaning & Preprocessing:** Removed duplicate messages, converted text to lowercase, stripped digits, punctuation, and extra whitespace, and mapped `ham` to `0` and `spam` to `1`.
2. **Feature Extraction:** Split data 80/20 and transformed text into numerical vectors using **TF-IDF Vectorization** (removing English stop words and capping at 3,000 top features).
3. **Modeling & Evaluation:** Trained and compared **Multinomial Naive Bayes**, **Logistic Regression**, and **Support Vector Machine (LinearSVC)** using Precision, Recall, F1-Score, and Confusion Matrix, alongside error analysis of misclassified messages.
4. **Deployment:** Saved the best model (`sms_spam_model.pkl`) and vectorizer (`tfidf_vectorizer.pkl`) for real-time inference in **Streamlit** (`sms_app.py`).

## Installation and Usage
1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd "SMS Spam Detection"
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run sms_app.py
   ```
