import pandas as pd
import pickle
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

import nltk
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("dataset.csv")

# Preprocessing
stop_words = set(stopwords.words('english')) - {"not", "no"}

def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data['comment'] = data['comment'].apply(preprocess)

# Features
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(data['comment'])
y = data['sentiment']

# Train model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=300)
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved!")