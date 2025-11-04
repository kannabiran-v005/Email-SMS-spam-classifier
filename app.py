from flask import Flask, render_template, request
import joblib
app = Flask(__name__)
model = joblib.load("spam_nb_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    user_input = ""
    
    if request.method == "POST":
        user_input = request.form["message"]
        if user_input.strip():
            vectorized = tfidf.transform([user_input])
            result = model.predict(vectorized)[0]
            prediction = "❌ Spam" if result == 1 else "✅ Not Spam"
        else:
            prediction = "⚠️ Please enter a message."

    return render_template("index.html", prediction=prediction, user_input=user_input)

if __name__ == "__main__":
    app.run(debug=True)
