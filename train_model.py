import nltk
import pandas as pd
import numpy as np
import string
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

df1 = pd.read_csv("Customer_Sentiment.csv")

df2 = pd.read_csv("Customer_Sentiment_Supplement.csv")

df = pd.concat([df1, df2], ignore_index=True)
df = df[df["sentiment"].isin(["positive","negative"])]

X = df["review_text"]

y = df["sentiment"]

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z]\s',' ',text)
    text = re.sub(r'\s+',' ',text).strip()
    return text
X=X.apply(preprocess)

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)
vectorizer = CountVectorizer(ngram_range=(1,2))
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

model = LogisticRegression(max_iter = 1000)
model.fit(X_train_vector,y_train)

y_pred = model.predict(X_test_vector)
accuracy = accuracy_score(y_test,y_pred)
print("Actual Values: ",y_test)
print("Predicted Values: ",y_pred)
print("Accuracy: ",accuracy*100)
print("Classification Report: \n",classification_report(y_test,y_pred))
print("Confusion Matrix: \n",confusion_matrix(y_test,y_pred))

new_data = ["The product is amazing"]
cleaned_review = [preprocess(new_data[0])]
new_test = vectorizer.transform(cleaned_review)
new_pred = model.predict(new_test)
print("Predicted Sentiment: ",new_pred[0])

# bad_reviews = df[
#     df["review_text"].str.contains(
#         r"\bbad\b", case=False, na=False
#     )
# ]

# print(bad_reviews[["review_text", "sentiment"]].head(20))
# for word in ["bad", "product", "bad product", "poor quality"]:
#     print(word, word in vectorizer.vocabulary_)

# import joblib

# joblib.dump(model, "sentiment_model.pkl")
# joblib.dump(vectorizer, "sentiment_vectorizer.pkl")

# import os

# print("Model saved:", os.path.exists("sentiment_model.pkl"))
# print("Vectorizer saved:", os.path.exists("sentiment_vectorizer.pkl"))

# print("N-gram range:", vectorizer.ngram_range)
# print("Model file size:", os.path.getsize("sentiment_model.pkl"))
# print("Vectorizer file size:", os.path.getsize("sentiment_vectorizer.pkl"))