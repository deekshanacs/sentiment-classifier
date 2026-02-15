import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
data = pd.read_csv("reviews.csv")
X = data["text"]
y = data["label"]
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)
model = MultinomialNB()
model.fit(X_vectorized, y)
while True:
    review = input("Enter a movie review: ")
    review_vec = vectorizer.transform([review])
    prediction = model.predict(review_vec)
    print("Sentiment:", prediction[0])
