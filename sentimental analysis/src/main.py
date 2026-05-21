import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from preprocessing import clean_text
from modeling import SentimentModel

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')

# Sample dataset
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

# Preprocessing
print("✅ Dataset loaded!")
df['cleaned'] = df['review'].apply(clean_text)

# Modeling
model = SentimentModel(max_features=500)
X, y = model.prepare_features(df['cleaned'], df['sentiment'])
X_train, X_test, y_train, y_test = model.train(X, y)
results = model.evaluate(X_test, y_test)

print("\nModel Accuracies:")
print(f"Logistic Regression: {results['lr_acc']:.1f}%")
print(f"SVM: {results['svm_acc']:.1f}%")

# Classification reports
from sklearn.metrics import classification_report, confusion_matrix
print("\nLogistic Regression Report:")
print(classification_report(y_test, results['lr_preds'], target_names=model.get_class_names()))
print("\nSVM Report:")
print(classification_report(y_test, results['svm_preds'], target_names=model.get_class_names()))

# Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, preds, title in zip(axes, [results['lr_preds'], results['svm_preds']], ["Logistic Regression", "SVM"]):
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.get_class_names(),
                yticklabels=model.get_class_names(), ax=ax)
    ax.set_title(f"{title} — Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png")
plt.close()

# Business insights visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# 1. Sentiment Distribution
sentiment_counts = df['sentiment'].value_counts()
colors = ['#2ecc71', '#e74c3c', '#3498db']
axes[0,0].pie(sentiment_counts, labels=sentiment_counts.index,
              autopct='%1.1f%%', colors=colors, startangle=90)
axes[0,0].set_title("Customer Sentiment Distribution")
# 2. Model Accuracy Comparison
models = ['Logistic Regression', 'SVM']
accuracies = [results['lr_acc'], results['svm_acc']]
sns.barplot(x=models, y=accuracies, palette='coolwarm', ax=axes[0,1])
axes[0,1].set_title("Model Accuracy Comparison")
axes[0,1].set_ylabel("Accuracy (%)")
axes[0,1].set_ylim(0, 100)
for i, v in enumerate(accuracies):
    axes[0,1].text(i, v+1, f"{v:.1f}%", ha='center', fontweight='bold')
# 3. Review Length by Sentiment
df['review_length'] = df['review'].apply(lambda x: len(x.split()))
sns.boxplot(x='sentiment', y='review_length', data=df,
            palette='Set2', ax=axes[1,0])
axes[1,0].set_title("Review Length by Sentiment")
axes[1,0].set_ylabel("Word Count")
# 4. Top TF-IDF Keywords
feature_names = model.tfidf.get_feature_names_out()
tfidf_scores = X.mean(axis=0)
top_indices = tfidf_scores.argsort()[-10:][::-1]
top_words = [feature_names[i] for i in top_indices]
top_scores = [tfidf_scores[i] for i in top_indices]
sns.barplot(x=top_scores, y=top_words, palette='viridis', ax=axes[1,1])
axes[1,1].set_title("Top 10 TF-IDF Keywords")
axes[1,1].set_xlabel("TF-IDF Score")
plt.suptitle("Customer Feedback — Business Insights Dashboard",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("outputs/business_insights.png")
plt.close()

# Live sentiment prediction
def predict_sentiment(text, model, model_name):
    cleaned = clean_text(text)
    label, conf = model.predict(cleaned, model_name)
    return label, conf

test_reviews = [
    "This product changed my life, absolutely love it!",
    "Terrible quality, broke after two days",
    "It is okay, does the job nothing special"
]
print("\nLive Sentiment Predictions:")
for review in test_reviews:
    lr_label, lr_conf = predict_sentiment(review, model, "lr")
    svm_label, svm_conf = predict_sentiment(review, model, "svm")
    print(f"\n📝 Review : {review}")
    print(f"   LR  → {lr_label}  ({lr_conf:.1f}%)")
    print(f"   SVM → {svm_label} ({svm_conf:.1f}%)")

print("\n🎉 Sentiment Analysis Project Complete!\n")
