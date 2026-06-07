from flask import Flask, request, render_template
import joblib
import numpy as np

# Load trained model
model = joblib.load("Student_Performance.pkl")

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:
        hours_studied = float(request.form['hours_studied'])
        previous_scores = float(request.form['previous_scores'])

        extracurricular = request.form['extracurricular']
        extracurricular = 1 if extracurricular == "Yes" else 0

        sleep_hours = float(request.form['sleep_hours'])
        sample_papers = float(request.form['sample_papers'])

        features = np.array([
            [
                hours_studied,
                previous_scores,
                extracurricular,
                sleep_hours,
                sample_papers
            ]
        ])

        prediction = model.predict(features)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Performance Index: {prediction[0]:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)