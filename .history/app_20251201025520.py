from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# ---------------------------
# Load your trained model
# ---------------------------
# Make sure your model file exists in the same folder
with open("random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Read 49 protein inputs
    features = []
    for i in range(1, 50):
        value = float(request.form[f"protein{i}"])
        features.append(value)

    # Treatment input
    treatment = request.form["treatment"]
    treatment_map = {"vehicle": 0, "drug_1": 1, "drug_2": 2}
    treatment_value = treatment_map[treatment]

    features.append(treatment_value)

    # Convert to numpy array
    X = np.array([features])

    # Predict
    prediction = model.predict(X)[0]

    return render_template("index.html", result=f"Prediction: {prediction}")


if __name__ == "__main__":
    app.run(debug=True)
