from flask import Flask, render_template, request
import pickle

# Load model and vectorizer
with open("models/sentiment_model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = None
    review = ""

    if request.method == "POST":
        review = request.form["review"]
        review_vec = vectorizer.transform([review])
        prediction = model.predict(review_vec)[0]

        if prediction == "positive":
            sentiment = "Positive 😊"
        elif prediction == "negative":
            sentiment = "Negative 😡"
        else:
            sentiment = "Neutral 😐"

    return render_template("index.html", sentiment=sentiment, review=review)

if __name__ == "__main__":
    app.run(debug=True)
