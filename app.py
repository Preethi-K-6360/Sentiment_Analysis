from flask import Flask, render_template, request, jsonify
import pickle
import string
from nltk.corpus import stopwords

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        comment = request.form.get("comment")

        if comment:
            processed = preprocess(comment)
            vector = vectorizer.transform([processed])

            prediction = model.predict(vector)[0]
            probs = model.predict_proba(vector)[0]

            # Map labels to probabilities
            result = dict(zip(model.classes_, probs))

            return jsonify({
                "prediction": prediction,
                "confidence": max(probs),
                "probabilities": result
            })

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)