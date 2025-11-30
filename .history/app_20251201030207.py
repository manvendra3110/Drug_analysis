from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load your trained model
with open("random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Collect all 49 numeric protein inputs
    features = []
    for i in range(1, 50):
        value = float(request.form[f"protein{i}"])
        features.append(value)

    # Convert to numpy array
    X = np.array([features])

    # Predict treatment
    prediction = model.predict(X)[0]

    # Format output
    result_text = f"Predicted Treatment: {prediction}"

    return render_template("index.html", result=result_text)

if __name__ == "__main__":
    app.run(debug=True)
