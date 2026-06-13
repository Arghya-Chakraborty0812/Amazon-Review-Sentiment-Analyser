from flask import Flask, request, render_template
import pickle
import re
from bs4 import BeautifulSoup
from nltk.corpus import stopwords


app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'(http|https)://\S+', '', text)
    text = BeautifulSoup(text, 'html.parser').get_text()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    if request.method == "POST":
        review = request.form["review"]
        cleaned = clean_text(review)
        vector = tfidf.transform([cleaned])
        pred = model.predict(vector)[0]
        result = "Positive 😊" if pred == 1 else "Negative 😞"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)