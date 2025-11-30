# pip install flask numpy pickle-mixin
from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)


# ---------------------------
# Load your trained model here
# ---------------------------
# Example:
model = pickle.load(open("random_forest_model.pkl", "rb"))




@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get numeric inputs
    protein1 = float(request.form["protein1"])
    protein2 = float(request.form["protein2"])
    protein3 = float(request.form["protein3"])

    # Get categorical input
    treatment = request.form["treatment"]

    # Convert categorical input to numeric (example)
    treatment_map = {"vehicle": 0, "drug_1": 1, "drug_2": 2}
    treatment_val = treatment_map[treatment]

    # Build feature vector
    X = np.array([[protein1, protein2, protein3, treatment_val]])

    # Predict using model
    prediction = model.predict(X)[0]

    return render_template(
        "index.html",
        result=f"Prediction: {prediction}"
    )


if __name__ == "__main__":
    app.run(debug=True)
