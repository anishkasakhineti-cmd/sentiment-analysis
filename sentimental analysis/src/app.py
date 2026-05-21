import streamlit as st
import pandas as pd
import nltk
from preprocessing import clean_text
from modeling import SentimentModel

nltk.download('stopwords')
nltk.download('punkt')

st.set_page_config(page_title="Sentiment Analysis Live App", layout="centered")
st.title("Customer Feedback Sentiment Analysis")
st.write("Enter a review below to predict its sentiment using Logistic Regression and SVM models.")

# Load and train model on startup (for demo, retrain each time)
data = {
    'review': [
        "This product is absolutely amazing and works perfectly",
        "Great quality, highly recommend to everyone",
        "Best purchase I have made this year",
        "Very happy with this product, excellent service",
        "Outstanding performance, exceeded my expectations",
        "Terrible product, completely waste of money",
        "Very disappointed, stopped working after one day",
        "Worst experience ever, do not buy this",
        "Poor quality, broke after first use",
        "Awful product, customer service was horrible",
        "Product is okay, nothing special about it",
        "Average quality, works fine but not great",
        "Decent product for the price, meets expectations",
        "Not bad but could be much better",
        "Mediocre performance, expected more for this price"
    ],
    'sentiment': [
        'Positive', 'Positive', 'Positive', 'Positive', 'Positive',
        'Negative', 'Negative', 'Negative', 'Negative', 'Negative',
        'Neutral',  'Neutral',  'Neutral',  'Neutral',  'Neutral'
    ]
}
df = pd.DataFrame(data)
df['cleaned'] = df['review'].apply(clean_text)
model = SentimentModel(max_features=500)
X, y = model.prepare_features(df['cleaned'], df['sentiment'])
model.train(X, y)

user_review = st.text_area("Enter your review:", "")
if st.button("Predict Sentiment"):
    cleaned = clean_text(user_review)
    lr_label, lr_conf = model.predict(cleaned, "lr")
    svm_label, svm_conf = model.predict(cleaned, "svm")
    st.write(f"**Logistic Regression:** {lr_label} ({lr_conf:.1f}%)")
    st.write(f"**SVM:** {svm_label} ({svm_conf:.1f}%)")
    st.success("Prediction complete!")
